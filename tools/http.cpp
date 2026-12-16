#include "http.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <map>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <system_error>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#include "error.h"
#include "json.h"

namespace irodori::http {
namespace {

// A body holds a continuation's original_audio, a WAVE file as base64: 16 MiB takes a minute of 48 kHz 16-bit stereo,
// the most of the preceding speech the model keeps.
constexpr size_t kHeaders = 16384, kBody = 16 << 20;
constexpr int kSeconds = 30, kConnections = 64;
// The bodies held at once, each from its headers until it is answered: 64 connections could otherwise hold 1 GiB.
constexpr size_t kBodies = 64 << 20;

struct Closed {};

std::atomic<size_t> g_bodies{0};

// A body's bytes, counted against kBodies while its request is read and answered.
class Held {
public:
    Held() = default;
    Held(const Held &) = delete;
    Held & operator=(const Held &) = delete;
    ~Held() { g_bodies -= n_; }

    void take(size_t n) {
        size_t held = g_bodies.load();
        do {
            if (n > kBodies - held) throw Error{503, "The server holds too many request bodies; retry later", "", "server_busy"};
        } while (!g_bodies.compare_exchange_weak(held, held + n));
        n_ = n;
    }

private:
    size_t n_ = 0;
};

void output(int fd, const std::string & bytes) {
    for (size_t i = 0; i < bytes.size();) {
        const ssize_t n = ::send(fd, bytes.data() + i, bytes.size() - i, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Closed{};
        i += (size_t) n;
    }
}

std::string lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    }
    return s;
}

std::string trim(const std::string & s) {
    const size_t i = s.find_first_not_of(" \t");
    return i == s.npos ? "" : s.substr(i, s.find_last_not_of(" \t") + 1 - i);
}

bool token(const std::string & s) {
    return !s.empty() && s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'*+-.^_" "\x60" "|~") == s.npos;
}

bool authorized(const std::string & header, const std::string & key) {
    if (lower(header.substr(0, 7)) != "bearer ") return false;
    std::string given = header.substr(7);
    volatile size_t difference = given.size() ^ key.size();
    given.resize(key.size());
    for (size_t i = 0; i < key.size(); i++) difference |= (unsigned char) (given[i] ^ key[i]);
    return difference == 0;
}

using Fields = std::map<std::string, std::string>;

Request parse(const std::string & head, Fields & fields) {
    const size_t line = head.find("\r\n");
    const std::string first = head.substr(0, line);
    const size_t space = first.find(' '), last = first.rfind(' ');
    if (space == first.npos || last == space || !token(first.substr(0, space)) || first.substr(last) != " HTTP/1.1") {
        throw Error{400, "Expected an HTTP/1.1 request line"};
    }
    const std::string target = first.substr(space + 1, last - space - 1);
    if (target.empty() || target[0] != '/' || std::any_of(target.begin(), target.end(), [](unsigned char c) {
            return c <= ' ' || c >= 127 || c == '#';
        })) throw Error{400, "Invalid request target"};
    Request request{first.substr(0, space), target.substr(0, target.find('?')), ""};
    for (size_t i = line + 2; i < head.size();) {
        const size_t end = head.find("\r\n", i);
        const std::string field = head.substr(i, end - i);
        i = end + 2;
        const size_t colon = field.find(':');
        const std::string name = lower(field.substr(0, colon));
        if (colon == field.npos || !token(name) || std::any_of(field.begin(), field.end(), [](unsigned char c) {
                return (c < ' ' && c != '\t') || c == 127;
            })) throw Error{400, "Invalid HTTP header"};
        const std::string value = trim(field.substr(colon + 1));
        if (!fields.emplace(name, value).second) {
            if (name == "host" || name == "content-length" || name == "authorization" || name == "origin") {
                throw Error{400, "Duplicate " + name};
            }
            fields[name] += "," + value;
        }
    }
    if (fields["host"].empty() || fields["host"].find_first_of(" \t,") != std::string::npos) throw Error{400, "Expected a Host header"};
    return request;
}

size_t admit(const Config & config, const Request & r, Fields & fields, Reply & reply) {
    const std::string connection = lower(fields["connection"]);
    for (size_t at = 0; at < connection.size();) {
        const size_t end = connection.find(',', at);
        if (trim(connection.substr(at, end - at)) == "close") reply.close = true;
        if (end == connection.npos) break;
        at = end + 1;
    }
    if (fields.count("origin")) {
        const std::string & origin = fields.at("origin");
        const auto allows = [&](const std::string & s) {
            return std::find(config.origins.begin(), config.origins.end(), s) != config.origins.end();
        };
        if (!allows("*") && !allows(origin) && origin != "http://" + fields["host"]) throw Error{403, "Origin is not allowed"};
        reply.headers += "Access-Control-Allow-Origin: " + (allows("*") ? "*" : origin) + "\r\nVary: Origin\r\n"
                         "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
                         "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                         "Access-Control-Expose-Headers: X-Sample-Rate, X-Speech-Seed\r\n";
    }
    if (!config.key.empty() && r.method != "OPTIONS" && !authorized(fields["authorization"], config.key)) {
        reply.headers += "WWW-Authenticate: Bearer\r\n";
        throw Error{401, "A valid Bearer key is required", "", "invalid_api_key"};
    }
    if (fields.count("transfer-encoding")) {
        if (fields.count("content-length")) throw Error{400, "Conflicting body lengths"};
        throw Error{400, "Use Content-Length for the request body", "", "unsupported"};
    }
    if (!fields.count("content-length")) {
        if (r.method == "POST") throw Error{411, "Content-Length is required"};
        return 0;
    }
    const std::string & length = fields.at("content-length");
    if (length.empty() || length.find_first_not_of("0123456789") != length.npos) throw Error{400, "Invalid Content-Length"};
    size_t n = 0;
    for (char c : length) {
        n = n * 10 + c - '0';
        if (n > kBody) throw Error{413, "The body exceeds 16 MiB", "", "out_of_range"};
    }
    return n;
}

Request read_request(int fd, std::string & buffer, const Config & config, Reply & reply, Held & held) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + seconds(kSeconds);
    const auto more = [&] {
        pollfd p{fd, POLLIN, 0};
        char bytes[8192];
        for (;;) {
            const auto ms = duration_cast<milliseconds>(deadline - steady_clock::now()).count();
            if (ms <= 0) throw Closed{};
            const int events = poll(&p, 1, (int) ms);
            if (events < 0 && errno == EINTR) continue;
            if (events <= 0) throw Closed{};
            const ssize_t n = recv(fd, bytes, sizeof bytes, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw Closed{};
            buffer.append(bytes, (size_t) n);
            return;
        }
    };
    size_t end, checked = 0;
    while ((end = buffer.find("\r\n\r\n", checked > 3 ? checked - 3 : 0)) == buffer.npos) {
        if (buffer.size() >= kHeaders) throw Error{431, "Headers exceed 16 KiB", "", "out_of_range"};
        for (; checked < buffer.size(); checked++) {
            if (buffer[checked] == '\n' && (!checked || buffer[checked - 1] != '\r')) throw Error{400, "Expected CRLF after the line"};
        }
        more();
    }
    if (end + 4 > kHeaders) throw Error{431, "Headers exceed 16 KiB", "", "out_of_range"};
    Fields fields;
    Request request = parse(buffer.substr(0, end + 2), fields);
    const size_t n = admit(config, request, fields, reply);
    held.take(n);
    if (fields.count("expect")) {
        if (lower(fields["expect"]) != "100-continue") throw Error{417, "Unsupported expectation", "", "unsupported"};
        output(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }
    while (buffer.size() < end + 4 + n) more();
    request.body = buffer.substr(end + 4, n);
    buffer.erase(0, end + 4 + n);
    return request;
}

void connection(int fd, const Config & config, const Handler & handle) {
    const timeval timeout{kSeconds, 0};
    const int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout)) throw Closed{};
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    std::string buffer;
    for (;;) {
        Held held;
        Reply reply(fd);
        bool read = false;
        try {
            const auto r = read_request(fd, buffer, config, reply, held);
            read = true;
            if (r.method == "OPTIONS") reply.send(204, "");
            else handle(r, reply);
        } catch (const Error & e) {
            if (!read) reply.close = true;
            reply.fail(e);
        } catch (const RequestError & e) {
            reply.fail({400, e.what(), e.option, e.code});
        } catch (const std::exception & e) {
            std::fprintf(stderr, "serve: %s\n", e.what());
            reply.fail({500, "The request failed", "", "internal"});
        }
        if (reply.close) return;
    }
}

const char * reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 411: return "Length Required";
        case 413: return "Content Too Large";
        case 417: return "Expectation Failed";
        case 431: return "Request Header Fields Too Large";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

}  // namespace

bool Reply::disconnected() const {
    char b;
    const ssize_t n = recv(fd_, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

void Reply::begin(int status, const std::string & type, const std::string & framing) {
    started_ = true;
    output(fd_, "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\n" + headers +
                (close ? "Connection: close\r\n" : "") + "Content-Type: " + type + "\r\n" + framing + "\r\n");
}

void Reply::send(int status, const std::string & body, const std::string & type) {
    begin(status, type, status == 204 ? "" : "Content-Length: " + std::to_string(body.size()) + "\r\n");
    output(fd_, body);
}

void Reply::file(const std::string & type, const std::string & prefix, FILE * f, size_t n) {
    if (std::fseek(f, 0, SEEK_SET)) throw std::runtime_error("cannot rewind audio");
    begin(200, type, "Content-Length: " + std::to_string(prefix.size() + n) + "\r\n");
    output(fd_, prefix);
    char buf[65536];
    while (n > 0) {
        const size_t got = std::fread(buf, 1, std::min(n, sizeof buf), f);
        if (!got) throw Closed{};
        output(fd_, std::string(buf, got));
        n -= got;
    }
}

void Reply::stream(const std::string & type, bool sse) {
    sse_ = sse;
    if (sse) headers += "Cache-Control: no-cache\r\n";
    begin(200, sse ? "text/event-stream" : type, "Transfer-Encoding: chunked\r\n");
}

void Reply::chunk(const std::string & bytes) {
    if (bytes.empty()) return;
    char size[32];
    std::snprintf(size, sizeof size, "%zx\r\n", bytes.size());
    output(fd_, size + bytes + "\r\n");
}

void Reply::finish() { output(fd_, "0\r\n\r\n"); }

void Reply::fail(const Error & e) {
    const std::string type = e.status >= 500 ? "server_error" : "invalid_request_error";
    const std::string error = "\"error\":{\"message\":" + json_string(e.message) + ",\"type\":" + json_string(type) +
                              ",\"param\":" + (e.param.empty() ? "null" : json_string(e.param)) + ",\"code\":" + json_string(e.code) + "}";
    if (!started_) send(e.status, "{" + error + "}");
    else if (sse_) {
        chunk("data: {\"type\":\"error\"," + error + "}\n\n");
        finish();
    } else {
        // A missing final chunk signals an incomplete audio transfer.
        close = true;
    }
}

void listen(const Config & config, const Handler & handle) {
    addrinfo hints{}, * addresses = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    const int error = getaddrinfo(config.host.c_str(), std::to_string(config.port).c_str(), &hints, &addresses);
    if (error) throw std::runtime_error("cannot resolve --host: " + std::string(gai_strerror(error)));
    int server = -1;
    for (auto * addr = addresses; addr; addr = addr->ai_next) {
        server = socket(addr->ai_family, addr->ai_socktype, addr->ai_protocol);
        if (server < 0) continue;
        const int one = 1;
        setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (!bind(server, addr->ai_addr, addr->ai_addrlen) && !::listen(server, kConnections)) break;
        ::close(server);
        server = -1;
    }
    freeaddrinfo(addresses);
    if (server < 0) throw std::runtime_error("cannot listen on " + config.host + ":" + std::to_string(config.port));
    sockaddr_storage bound{};
    auto * address = reinterpret_cast<sockaddr *>(&bound);
    socklen_t size = sizeof bound;
    char port[32];
    if (getsockname(server, address, &size) || getnameinfo(address, size, nullptr, 0, port, sizeof port, NI_NUMERICSERV)) {
        ::close(server);
        throw std::runtime_error("cannot read the bound port");
    }
    std::signal(SIGPIPE, SIG_IGN);
    std::fprintf(stderr, "listening on %s:%s\n", config.host.c_str(), port);
    std::atomic<int> active{0};
    for (;;) {
        const int fd = accept(server, nullptr, nullptr);
        if (fd < 0) {
            if (errno != EINTR) {
                std::fprintf(stderr, "accept: %s\n", std::strerror(errno));
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            continue;
        }
        if (active < kConnections) {
            active++;
            try {
                std::thread([&, fd] {
                    try {
                        connection(fd, config, handle);
                    } catch (const Closed &) {
                    } catch (const std::exception & e) {
                        std::fprintf(stderr, "connection: %s\n", e.what());
                    }
                    ::close(fd);
                    active--;
                }).detach();
                continue;
            } catch (const std::system_error &) {
                active--;
            }
        }
        try {
            Reply busy(fd);
            busy.close = true;
            busy.fail({503, "Too many connections", "", "server_busy"});
        } catch (const Closed &) {}
        ::close(fd);
    }
}

}  // namespace irodori::http
