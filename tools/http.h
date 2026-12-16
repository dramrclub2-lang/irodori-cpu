#pragma once

#include <functional>
#include <cstdio>
#include <string>
#include <vector>

namespace irodori::http {

struct Config {
    std::string host = "127.0.0.1", key;
    int port = 8080;
    std::vector<std::string> origins;
};

struct Request {
    std::string method, path, body;
};

struct Error {
    int status;
    std::string message, param = "", code = "invalid_argument";
};

class Reply {
public:
    explicit Reply(int fd) : fd_(fd) {}
    bool disconnected() const;
    void send(int status, const std::string & body, const std::string & type = "application/json");
    void file(const std::string & type, const std::string & prefix, FILE * f, size_t n);
    void stream(const std::string & type, bool sse);
    void chunk(const std::string & bytes);
    void finish();
    void fail(const Error & e);
    std::string headers;
    bool close = false;

private:
    void begin(int status, const std::string & type, const std::string & framing);
    int fd_;
    bool started_ = false, sse_ = false;
};

using Handler = std::function<void(const Request &, Reply &)>;
void listen(const Config & config, const Handler & handle);

}  // namespace irodori::http
