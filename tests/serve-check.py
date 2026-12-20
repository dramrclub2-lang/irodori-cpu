"""Run with python3 tests/serve-check.py build/irodori-cpu [MF.gguf RF.gguf [PDD.gguf [PDD.gguf]]]. Needs ffmpeg."""

import base64
import contextlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave


MF, RF = "irodori-tts-v5-mf", "irodori-tts-v5"
SPEECH = "/v1/audio/speech"
ORIGIN = "https://example.org"
KEY = secrets.token_urlsafe()
AUTH = {"Authorization": "Bearer " + KEY}
BASE = {"input": "はい", "voice": "none", "seed": 3}
# The speech a continuation follows, and its words: 1.5 s of a tone, a WAVE file of 144 KB, whose base64 is over 64 KiB.
PRECEDING = "こんにちは。"


def tone_wave():
    import math
    import struct
    samples = [int(8000 * math.sin(2 * math.pi * 220 * i / 48000)) for i in range(72000)]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buffer.getvalue()


WAVE = base64.b64encode(tone_wave()).decode()


@contextlib.contextmanager
def server(command, env):
    with subprocess.Popen(command, stderr=subprocess.PIPE, env=env, text=True) as proc:
        try:
            for line in proc.stderr:
                match = re.search(r"127\.0\.0\.1:(\d+)", line)
                if match:
                    yield int(match.group(1))
                    assert proc.poll() is None
                    return
                print(line.rstrip())
            raise RuntimeError("serve exited during startup")
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def connect(port):
    return http.client.HTTPConnection("127.0.0.1", port, timeout=90)


def request(conn, path=SPEECH, body=None, headers=AUTH, method=None):
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    conn.request(method or ("GET" if body is None else "POST"), path, body,
                 {**headers, "Content-Type": "application/json"})
    return conn.getresponse()


def success(response, media="application/json"):
    body = response.read()
    assert response.status == 200, (response.status, body[:500])
    assert response.headers.get_content_type() == media
    return json.loads(body) if media == "application/json" else body


def error(response, status=400, code="invalid_argument", param=None):
    body = json.loads(response.read())
    assert response.status == status, (response.status, status, body)
    err = body["error"]
    assert err["type"] == "invalid_request_error" and isinstance(err["message"], str)
    assert (err["code"], err["param"]) == (code, param), err


def protocol(port):
    with socket.create_connection(("127.0.0.1", port), 10) as sock:
        sock.sendall(b"GET /health HTTP/1.1\nHost: localhost\n\n")
        response = http.client.HTTPResponse(sock)
        response.begin()
        error(response)
    for line, headers, status, code in [
        ("GET", "", 400, "invalid_argument"),
        ("GET /hea lth HTTP/1.1", "", 400, "invalid_argument"),
        ("GET /health HTTP/1.1", "Broken\r\n", 400, "invalid_argument"),
        ("GET /health HTTP/1.1", "X-Pad: " + "a" * 90000 + "\r\n", 431, "out_of_range"),
        ("POST /v1/audio/speech HTTP/1.1", "Content-Length: 999999999999999999999\r\n", 413, "out_of_range"),
        ("POST /v1/audio/speech HTTP/1.1", "Content-Length: -1\r\n", 400, "invalid_argument"),
        ("POST /v1/audio/speech HTTP/1.1", "Content-Length: 1\r\nContent-Length: 2\r\n", 400, "invalid_argument"),
        ("POST /v1/audio/speech HTTP/1.1", "Transfer-Encoding: chunked\r\n", 400, "unsupported"),
        ("POST /v1/audio/speech HTTP/1.1", "Transfer-Encoding: chunked\r\nContent-Length: 0\r\n", 400, "invalid_argument"),
        ("POST /v1/audio/speech HTTP/1.1", "", 411, "invalid_argument"),
    ]:
        with socket.create_connection(("127.0.0.1", port), 10) as sock:
            payload = f"{line}\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\n{headers}\r\n"
            if "chunked" in headers:
                payload += "2\r\n{}\r\n0\r\n\r\n"
            sock.sendall(payload.encode())
            response = http.client.HTTPResponse(sock)
            response.begin()
            error(response, status, code)
            assert response.will_close
    with socket.create_connection(("127.0.0.1", port), 10) as sock:
        # A body and the next request can arrive in the same read.
        common = f" HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\n"
        payload = f"POST {SPEECH}{common}Content-Length: 2\r\n\r\n{{}}GET /health{common}Connection: close\r\n\r\n"
        sock.sendall(payload.encode())
        with sock.makefile("rb") as stream:
            for expected in (400, 200):
                assert int(stream.readline().split()[1]) == expected
                headers = http.client.parse_headers(stream)
                obj = json.loads(stream.read(int(headers["Content-Length"])))
                if expected == 200:
                    assert obj == {"status": "ok"}
            assert not stream.read(1)
    # Four bodies of 16 MiB whose bytes have not come fill the bodies held at once: a fifth is refused until one closes.
    held = []
    try:
        for _ in range(4):
            sock = socket.create_connection(("127.0.0.1", port), 10)
            held.append(sock)
            sock.sendall(f"POST {SPEECH} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\n"
                         f"Content-Length: {16 << 20}\r\nExpect: 100-continue\r\n\r\n".encode())
            assert sock.recv(64).startswith(b"HTTP/1.1 100 ")
        with contextlib.closing(connect(port)) as conn:
            response = request(conn, body=BASE)
            body = response.read()
            assert response.status == 503, (response.status, "a body past the bodies held at once was taken")
            assert json.loads(body)["error"]["code"] == "server_busy" and response.will_close
        with contextlib.closing(connect(port)) as conn:
            success(request(conn, "/health"))
    finally:
        for sock in held:
            sock.close()
    deadline = time.monotonic() + 10
    while True:
        with contextlib.closing(connect(port)) as conn:
            response = request(conn, body={})
            if response.status != 503:
                error(response, param="input")
                break
            response.read()
        assert time.monotonic() < deadline, "the bodies of closed connections stayed held"
        time.sleep(0.05)
    print("HTTP framing, limits, chunked request refusal and pipelining passed")


def controls(port):
    with contextlib.closing(connect(port)) as conn:
        for key in ("", KEY[:-1], KEY + "x", ("a" if KEY[0] != "a" else "b") + KEY[1:]):
            headers = {"Authorization": "Bearer " + key} if key else {}
            error(request(conn, "/health", headers=headers), 401, "invalid_api_key")
        preflight = request(conn, method="OPTIONS", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
        assert preflight.status == 204 and preflight.getheader("Access-Control-Allow-Origin") == ORIGIN
        assert "authorization" in preflight.getheader("Access-Control-Allow-Headers").lower()
        preflight.read()
        error(request(conn, body=BASE, headers={**AUTH, "Origin": "https://elsewhere.invalid"}), 403)
        response = request(conn, "/v1/models", headers={**AUTH, "Origin": ORIGIN})
        assert response.getheader("Access-Control-Allow-Origin") == ORIGIN
        listing = success(response)
        ids = {m["id"]: m for m in listing["data"]}
        for name in (MF, RF, "tts-1"):
            assert ids[name] == success(request(conn, "/v1/models/" + name))
            assert ids[name]["object"] == "model" and isinstance(ids[name]["created"], int)
        error(request(conn, "/v1/models/no-such-model"), 404, "model_not_found", "model")
        error(request(conn, body={**BASE, "model": "no-such-model"}), 404, "model_not_found", "model")
        live = conn.sock
        for bad, param in [(b"{", None), (b'{"input":"\xff"}', None), (b'{"input":"\\ud800"}', "input"),
                           (b'{"voice":"none","voice":"me"}', "voice"), (b'{"input":"\\uXXXX"}', "input"),
                           (b'{"speed":NaN}', "speed"), (b'{"input":"a\nb"}', "input")]:
            error(request(conn, body=bad), param=param)
        for name, value, code in [
            ("input", "", "invalid_argument"), ("input", "　", "invalid_argument"),
            ("input", "🌸" * 4097, "out_of_range"), ("input", False, "invalid_argument"),
            ("voice", "alloy", "invalid_argument"), ("voice", {"id": 1}, "invalid_argument"),
            ("voice", {"id": "none", "other": 1}, "invalid_argument"), ("voice", None, "invalid_argument"),
            ("model", 42, "invalid_argument"), ("speed", 0, "out_of_range"), ("speed", "2", "invalid_argument"),
            ("steps", 1.1, "invalid_argument"), ("instructions", [], "invalid_argument"),
            ("voice_caption", "a", "unsupported"), ("original_audio", "x", "invalid_argument"),
            ("original_audio", 42, "invalid_argument"), ("typo", None, "unsupported"),
            ("another", True, "unsupported"), ("text", "a", "unsupported"), ("stream_format", "json", "invalid_argument"),
            ("sample_rate", 48000, "invalid_argument"), ("response_format", "bad", "unsupported"),
        ]:
            error(request(conn, body={**BASE, name: value}), code=code, param=name)
        # A continuation takes the speech it follows and its words together, the speech as a WAVE file in base64.
        error(request(conn, body={**BASE, "original_text": "はい"}), param="original_audio")
        error(request(conn, body={**BASE, "original_audio": WAVE}), param="original_text")
        for broken in (base64.b64encode(b"RIFF\0\0\0\0WAVEjunk").decode(), base64.b64encode(b"not a wave file").decode(), "", WAVE[:-1]):
            error(request(conn, body={**BASE, "original_audio": broken, "original_text": "はい"}), param="original_audio")
        error(request(conn, body={"input": "はい"}), param="voice")
        error(request(conn, body={**BASE, "input": "はい。次。"}), param="voice")
        error(request(conn, body={**BASE, "model": RF, "voice": "me", "voice_caption": "明るい"}), param="voice_caption")
        error(request(conn, body={**BASE, "input": "🌸" * 4096, "speed": -1}), code="out_of_range", param="speed")
        assert success(request(conn, "/health")) == {"status": "ok"} and conn.sock is live
    print("Authentication, CORS, models, bad JSON, named option errors and keep-alive passed")


def pcm(wav):
    with wave.open(io.BytesIO(wav), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 1, 2)
        return w.readframes(w.getnframes())


def lossy_snr(data, raw, delay):
    """The SNR in dB of a lossy format decoded by ffmpeg against the 16-bit samples raw, its decoder's delay removed."""
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", "-", "-f", "s16le", "-ar", "48000", "-"], input=data)
    a = memoryview(raw).cast("h")
    b = memoryview(decoded).cast("h")[delay:]
    assert len(b) >= len(a), "the decoded audio is shorter than the speech"
    signal = sum(x * x for x in a)
    noise = sum((x - y) * (x - y) for x, y in zip(a, b))
    return 10 * math.log10(signal / max(noise, 1))


def event(response):
    line = response.readline()
    assert line.startswith(b"data: ") and response.readline() == b"\n"
    return json.loads(line[6:])


def stream(response):
    assert response.status == 200 and response.headers.get_content_type() == "text/event-stream"
    audio = bytearray()
    while True:
        obj = event(response)
        if obj["type"] == "speech.audio.done":
            assert obj["stop"] == "complete" and obj["seed"] == BASE["seed"]
            assert not response.read()
            return obj["samples"], bytes(audio)
        assert obj["type"] == "speech.audio.delta"
        audio.extend(base64.b64decode(obj["audio"], validate=True))


def audio(port, reference, continuation):
    with contextlib.closing(connect(port)) as conn:
        def get(**values):
            return request(conn, body={**BASE, **values})

        wav = success(get(model="tts-1", response_format="wav"), "audio/wav")
        assert wav == reference
        raw = pcm(wav)
        assert raw == success(get(response_format="pcm", sample_rate=48000), "audio/pcm")
        flac = success(get(response_format="flac"), "audio/flac")
        decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", "-", "-f", "s16le", "-"], input=flac)
        assert decoded == raw
        # OpenAI's default is mp3. The delays are ffmpeg's decoders' (Layer III 1057, AAC-LC 1024; Ogg Opus skips its own).
        for values, kind, delay in (({}, "audio/mpeg", 1057), ({"response_format": "aac"}, "audio/aac", 1024),
                                    ({"response_format": "opus"}, "audio/ogg", 0)):
            snr = lossy_snr(success(get(**values), kind), raw, delay)
            assert snr >= 20, f"{kind} decodes at {snr:.1f} dB from the speech"
            print(f"{kind} {snr:.1f} dB")
        response = get(response_format="pcm")
        assert response.getheader("Transfer-Encoding") == "chunked"
        down = success(response, "audio/pcm")
        assert len(down) == len(raw) // 2
        count, data = stream(get(response_format="pcm", stream_format="sse"))
        assert data == down and len(down) == 2 * count
        count, data = stream(get(stream_format="sse", response_format="wav"))
        assert pcm(data) == raw and len(raw) == count * 2
        one = success(get(input="はい。", voice="me", response_format="pcm", sample_rate=48000), "audio/pcm")
        two = success(get(input="はい。はい。", voice={"id": "test.voice.gguf"}, response_format="pcm", sample_rate=48000), "audio/pcm")
        # Sentences are joined with 0.3 s of silence, paragraphs with 0.7 s (src/speaking.h).
        assert one + bytes(2 * 14400) + one == two
        lines = success(get(input="はい。\nはい。", voice="me", response_format="pcm", sample_rate=48000), "audio/pcm")
        assert one + bytes(2 * 33600) + one == lines
        guided = success(get(model=RF, voice_caption="低い声", instructions="明るく", response_format="wav"), "audio/wav")
        assert len(pcm(guided)) == len(raw) and pcm(guided) != raw
        # The second sentence is empty after normalization, when the first has already gone out.
        broken = get(input="はい。▼", voice="me", response_format="pcm", stream_format="sse")
        msg = event(broken)
        assert msg["type"] == "speech.audio.delta"
        while msg["type"] == "speech.audio.delta":
            msg = event(broken)
        assert msg["type"] == "error" and msg["error"]["param"] == "input" and not broken.read()
        # A continuation's body holds its speech, over 64 KiB, and say speaks it as serve does.
        continued = success(get(original_audio=WAVE, original_text=PRECEDING, response_format="wav"), "audio/wav")
        assert continued == continuation and len(pcm(continued)) == len(raw) and pcm(continued) != raw
        # The distilled decoders of the codec, where the model's file holds them, speak as long as the codec's own.
        options = success(request(conn, "/v1/models/" + MF))["options"]
        decoders = next((o["choices"] for o in options if o["name"] == "codec_decoder"), [])
        for name in decoders[1:]:
            other = pcm(success(get(codec_decoder=name, response_format="wav"), "audio/wav"))
            assert len(other) == len(raw) and other != raw, name
            if name == "fast-24k":
                native = success(get(codec_decoder=name, response_format="pcm"), "audio/pcm")
                assert native == memoryview(other).cast("h")[::2].tobytes()
                count, data = stream(get(codec_decoder=name, response_format="pcm", stream_format="sse"))
                assert data == native and 2 * count == len(native)
                sentence = {"voice": "me", "codec_decoder": name, "response_format": "pcm"}
                one = success(get(input="はい。", **sentence), "audio/pcm")
                two = success(get(input="はい。はい。", **sentence), "audio/pcm")
                assert two == one + bytes(2 * round(0.3 * 24000)) + one
        error(get(codec_decoder="w1536-48k"), code="out_of_range" if decoders else "unsupported", param="codec_decoder")
        assert success(request(conn, "/health")) == {"status": "ok"}
    print(f"Audio passed: say == WAV == PCM48 == decoded FLAC ({len(raw) // 2} samples), PCM24, SSE, both models, repeated sentences, "
          f"a continuation and {len(decoders[1:])} distilled decoders")


def disconnect(port):
    with contextlib.closing(connect(port)) as other:
        def responsive():
            other.timeout = 15
            assert success(request(other, "/health")) == {"status": "ok"}
            assert success(request(other, "/v1/models"))["object"] == "list"

        # A request with many steps must not hold the queue after its socket closes, even before the first sample.
        client = connect(port)
        client.request("POST", SPEECH, json.dumps({**BASE, "steps": 10000}), AUTH)
        time.sleep(0.3)
        responsive()
        with contextlib.closing(connect(port)) as first, contextlib.closing(connect(port)) as second:
            first.request("POST", SPEECH, json.dumps({**BASE, "response_format": "pcm"}), AUTH)
            time.sleep(0.1)
            second.request("POST", SPEECH, json.dumps({**BASE, "response_format": "pcm"}), AUTH)
            assert not select.select([first.sock, second.sock], [], [], 0.1)[0]
            client.close()
            ready = select.select([first.sock, second.sock], [], [], 30)[0]
            assert first.sock in ready
            assert success(first.getresponse(), "audio/pcm") == success(second.getresponse(), "audio/pcm")
        with contextlib.closing(connect(port)) as client:
            response = request(client, body={**BASE, "input": "はい。" * 100, "voice": "me",
                                             "stream_format": "sse", "response_format": "pcm"})
            assert event(response)["type"] == "speech.audio.delta"
            responsive()
            response.close()
        assert success(request(other, body={**BASE, "response_format": "pcm"}), "audio/pcm")
        assert success(request(other, "/health")) == {"status": "ok"}
    print("Health and models during synthesis, FIFO, cancellation while sampling and mid-stream passed")


def parallel(port):
    """With --parallel 2 a short request sent after a long one ends first, and each gives the audio it gives alone."""
    long = {**BASE, "input": "今日は朝から雨が降っていましたが、昼過ぎには晴れて、夕方には空がきれいな赤に染まりました。",
            "response_format": "pcm", "seed": 5}
    short = {**BASE, "input": "はい。", "response_format": "pcm", "seed": 6}
    alone = {}
    for name, body in (("long", long), ("short", short)):
        with contextlib.closing(connect(port)) as conn:
            alone[name] = success(request(conn, body=body), "audio/pcm")
    together, ended = {}, []

    def speak(name, body):
        with contextlib.closing(connect(port)) as conn:
            together[name] = success(request(conn, body=body), "audio/pcm")
        ended.append(name)

    first = threading.Thread(target=speak, args=("long", long))
    first.start()
    time.sleep(0.2)
    second = threading.Thread(target=speak, args=("short", short))
    second.start()
    first.join()
    second.join()
    assert together == alone, "a request gave other audio beside another"
    assert ended == ["short", "long"], f"the short request did not end first: {ended}"
    # Two continuations at once, one on each lane, which builds the weights a continuation needs for itself.
    continuation = {**BASE, "response_format": "pcm", "original_audio": WAVE, "original_text": PRECEDING}
    with contextlib.closing(connect(port)) as conn:
        alone["continued"] = success(request(conn, body=continuation), "audio/pcm")
    threads = [threading.Thread(target=speak, args=(f"continued {i}", continuation)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert together["continued 0"] == together["continued 1"] == alone["continued"], "a continuation beside another differed"
    print("--parallel 2: a short request ended before a long one sent first, each with the audio it gives alone, and two "
          "continuations at once gave the audio of one")


def pdd_models(binary, models, env):
    descriptions = [json.loads(subprocess.check_output([binary, "options", m, "--json"])) for m in models]
    with server([binary, "serve", *models, "--port", "0", "--threads", "4"], env) as port, contextlib.closing(connect(port)) as conn:
        listed = {m["id"]: m for m in success(request(conn, "/v1/models"))["data"]}
        for description in descriptions:
            name = description["model"]
            assert listed[name]["options"] == description["options"]
            body = {**BASE, "model": name, "response_format": "wav", "seconds": 0.51, "keep_tail": True}
            for option in ("steps", "cfg_scale_text"):
                assert all(o["name"] != option for o in listed[name]["options"]), f"{name} advertises {option} but cannot apply it"
                error(request(conn, body={**body, option: 2}), code="unsupported", param=option)
            plain = pcm(success(request(conn, body=body), "audio/wav"))
            captioned = pcm(success(request(conn, body={**body, "voice_caption": "低い声", "instructions": "明るく"}), "audio/wav"))
            assert len(plain) == len(captioned) and plain != captioned
    print("PDD models accepted captions and refused steps and guidance")


def main():
    binary = sys.argv[1]
    mf, rf, *pdd = sys.argv[2:] or (MF, RF)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        key, ref, voice = root / "key", root / "ref.wav", root / "test.voice.gguf"
        preceding, continued = root / "preceding.wav", root / "continued.wav"
        key.write_text(KEY + "\n")
        preceding.write_bytes(base64.b64decode(WAVE))
        env = {**os.environ, "IRODORI_CPU_API_KEY": secrets.token_urlsafe()}
        flags = ["--threads", "4", "--steps", "1", "--seconds", "0.51", "--keep-tail"]
        subprocess.run([binary, "say", mf, *flags, "--text", BASE["input"], "--seed", str(BASE["seed"]), "-o", ref], check=True)
        subprocess.run([binary, "say", mf, *flags, "--text", BASE["input"], "--seed", str(BASE["seed"]), "--original-audio", preceding,
                        "--original-text", PRECEDING, "-o", continued], check=True)
        subprocess.run([binary, "voice", "--threads", "4", "--model", mf, "--keep-loudness", ref, voice], check=True)
        command = [binary, "serve", mf, rf, *flags, "--port", "0", "--model-alias", "tts-1=" + MF,
                   "--voices-dir", root, "--add-voice", "me=" + str(voice), "--api-key-file", key, "--cors-origin", ORIGIN]
        with server(command, env) as port:
            protocol(port)
            controls(port)
            audio(port, ref.read_bytes(), continued.read_bytes())
            disconnect(port)
        with server([binary, "serve", mf, "--threads", "4", "--steps", "1", "--parallel", "2", "--port", "0",
                     "--api-key-file", key], env) as port:
            parallel(port)
        env["IRODORI_CPU_API_KEY"] = KEY
        with server([binary, "serve", mf, "--port", "0", "--low-memory", "--voices-dir", root], env) as port:
            with contextlib.closing(connect(port)) as conn:
                error(request(conn, "/health", headers={}), 401, "invalid_api_key")
                assert success(request(conn, "/health")) == {"status": "ok"}
        print("API key from the environment passed")
        if pdd:
            pdd_models(binary, pdd, env)


if __name__ == "__main__":
    main()
