"""Run with python3 tests/worker-check.py build/irodori-cpu MODEL.gguf.

Checks the worker's protocol beyond one request at a time. The chunks of the speech a synthesize continues, interleaved
with other requests and broken in each way speech.cpp's worker refuses: every answer, and the audio say gives. Then
--parallel: each request is answered once, with the same audio as the worker without it, and a short request sent
after a long one ends first, since they are spoken at once. Then codec_decoder: each distilled decoder the file lists, or
its refusal where the file holds none."""

import base64
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave


TEXT, SEED = "はい", 3
# A short request every model takes; a PDD model refuses --steps.
FLAGS = ["--threads", "4", "--seconds", "0.51", "--keep-tail"]
# The speech a continuation follows, and its words: 0.6 s of a tone at 24 kHz.
PRECEDING, RATE = "こんにちは。", 24000


def tone():
    samples = [int(8000 * math.sin(2 * math.pi * 220 * i / RATE)) for i in range(RATE * 6 // 10)]
    return struct.pack(f"<{len(samples)}h", *samples)


def write_wave(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def frames(path):
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes())


def b64(data):
    return base64.b64encode(data).decode()


def chunks(binary, model):
    description = json.loads(subprocess.check_output([binary, "options", model, "--json"]))
    fixed = not any(o["name"] == "steps" for o in description["options"])
    flags = ["--threads", "4", "--seconds", "0.51", "--keep-tail"]
    if not fixed:
        flags.extend(["--steps", "1"])
    pcm = tone()
    half = len(pcm) // 4 * 2
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_wave(root / "preceding.wav", pcm)
        say = [binary, "say", model, *flags, "--text", TEXT, "--seed", str(SEED)]
        subprocess.run([*say, "-o", root / "raw.wav"], check=True)
        subprocess.run([*say, "--original-audio", root / "preceding.wav", "--original-text", PRECEDING, "-o", root / "continued.wav"], check=True)
        raw, continued = frames(root / "raw.wav"), frames(root / "continued.wav")
        assert raw != continued

        def chunk(id, seq, data, **extra):
            return {"type": "chunk", "id": id, "seq": seq, "pcm": b64(data), **extra}

        def synthesize(id, **extra):
            return {"type": "synthesize", "id": id, "text": TEXT, "voice": "none", "seed": SEED, **extra}

        continuation = {"sample_rate": RATE, "original_text": PRECEDING}
        lines = [
            # A request's chunks interleave with other requests, which run in turn while it collects.
            chunk("a", 0, pcm[:half]),
            {"type": "info", "id": "i"},
            synthesize("p"),
            {"type": "info", "id": "a"},
            chunk("a", 1, pcm[half:]),
            synthesize("a", **continuation),
            # The words without the speech, the speech without its words or its rate, and a rate without speech.
            synthesize("b", original_text=PRECEDING),
            chunk("c", 0, pcm),
            synthesize("c", sample_rate=RATE),
            chunk("d", 0, pcm),
            synthesize("d", original_text=PRECEDING),
            synthesize("e", sample_rate=RATE),
            # A refused request's later chunks and its synthesize go unanswered; a chunk 0 starts another under its id.
            chunk("f", 1, pcm),
            chunk("f", 2, pcm),
            synthesize("f", **continuation),
            chunk("f", 0, pcm),
            synthesize("f", **continuation),
            {"type": "chunk", "id": "g", "seq": 0, "pcm": "not base64!"},
            {"type": "chunk", "id": "g", "seq": 0, "pcm": "AA=="},
            synthesize("g", **continuation),
            chunk("h", 0, pcm, rate=RATE),
            synthesize("h", **continuation),
            # A cancelled request answers at once, and its later lines go unanswered.
            chunk("k", 0, pcm),
            {"type": "cancel", "id": "k"},
            chunk("k", 1, pcm),
            synthesize("k", **continuation),
            # A request whose synthesize never comes is answered when stdin closes.
            chunk("z", 0, pcm),
        ]
        if fixed:
            lines.extend([synthesize("steps", steps=2), synthesize("guide", cfg_scale_text=1)])
        stdin = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)

        def answer(*extra):
            result = subprocess.run([binary, "worker", model, *flags, *extra], input=stdin, capture_output=True, text=True, check=True)
            answers = [json.loads(line) for line in result.stdout.splitlines()]
            ready = answers.pop(0)
            assert ready["type"] == "ready"
            info = next(a for a in answers if a.get("id") == "i")
            assert info["model"] == ready["model"]
            assert info["model"]["name"] == description["model"] and info["model"]["options"] == description["options"]
            audio, terminal = {}, []
            for a in answers:
                if a["type"] == "chunk":
                    assert a["seq"] == len(audio.setdefault(a["id"], []))
                    audio[a["id"]].append(base64.b64decode(a["pcm"]))
                    continue
                error = a.get("error", {})
                terminal.append((a["type"], a.get("id"), error.get("code"), error.get("option")))
            return terminal, {k: b"".join(v) for k, v in audio.items()}

        expected = [
            ("end", "i", None, None),
            ("end", "p", None, None),
            ("error", None, "invalid_argument", "id"),
            ("end", "a", None, None),
            ("error", "b", "invalid_argument", "audio"),
            ("error", "c", "invalid_argument", "original_text"),
            ("error", "d", "invalid_argument", "sample_rate"),
            ("error", "e", "invalid_argument", "sample_rate"),
            ("error", "f", "invalid_argument", "seq"),
            ("end", "f", None, None),
            ("error", "g", "invalid_argument", "pcm"),
            ("error", "g", "invalid_argument", "pcm"),
            ("error", "h", "invalid_argument", "rate"),
            ("cancelled", "k", None, None),
        ]
        if fixed:
            expected.extend([("error", "steps", "unsupported", "steps"), ("error", "guide", "unsupported", "cfg_scale_text")])
        expected.append(("error", "z", "invalid_argument", None))
        terminal, audio = answer()
        assert terminal == expected, terminal
        assert audio["p"] == raw and audio["a"] == continued and audio["f"] == continued
        # With --parallel the syntheses answer as they end, each lane continuing with prefix weights of its own.
        terminal, audio = answer("--parallel", "2")
        assert sorted(terminal, key=str) == sorted(expected, key=str), terminal
        assert audio["p"] == raw and audio["a"] == continued and audio["f"] == continued, "--parallel 2 continued otherwise"
    print(f"Worker chunks passed: a continuation in two chunks == say --original-audio ({len(continued) // 2} samples), "
          "interleaved requests, refusals, dropped lines, cancel and stdin closing, with --parallel 2 too")


LONG = "今日は朝から雨が降っていましたが、昼過ぎには晴れて、夕方には空がきれいな赤に染まりました。"
REQUESTS = [
    {"type": "synthesize", "id": "long", "text": LONG, "voice": "none", "seed": 5},
    {"type": "synthesize", "id": "short", "text": "はい。", "voice": "none", "seed": 6},
    {"type": "info", "id": "info"},
    {"type": "synthesize", "id": "broken", "text": "はい。", "voice": "nobody"},
    {"type": "synthesize", "id": "third", "text": "明日の東京は晴れです。", "voice": "none", "seed": 7},
]


def run(exe, model, parallel, *flags):
    command = [exe, "worker", model, "--threads", "4", "--parallel", str(parallel), *flags]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
        ready = json.loads(p.stdout.readline())
        assert ready["type"] == "ready" and ready["model"]["parallel"] == parallel, ready
        p.stdin.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in REQUESTS).encode())
        p.stdin.close()
        audio, finished = {}, []
        for line in p.stdout:
            message = json.loads(line)
            if message["type"] == "chunk":
                audio.setdefault(message["id"], bytearray()).extend(base64.b64decode(message["pcm"]))
            else:
                finished.append((message["id"], message["type"]))
        assert p.wait() == 0
    return audio, finished


def parallel(exe, model):
    alone, alone_order = run(exe, model, 1)
    together, order = run(exe, model, 2)
    answers = sorted(order)
    assert answers == sorted(alone_order) == sorted(
        [("long", "end"), ("short", "end"), ("info", "end"), ("broken", "error"), ("third", "end")]), answers
    for name in ("long", "short", "third"):
        assert together[name] == alone[name], f"{name}'s audio differs with --parallel 2"
    ends = [i for i, _ in order]
    assert ends.index("short") < ends.index("long"), f"the short request did not end first: {order}"
    print(f"--parallel 2 answered {len(order)} requests once each, in the order {ends}, with the audio of --parallel 1")
    # With low memory each lane builds its stages as it runs them, beside the other lane's.
    low, low_order = run(exe, model, 2, "--low-memory")
    assert sorted(low_order) == answers
    for name in ("long", "short", "third"):
        assert low[name] == alone[name], f"{name}'s audio differs with --parallel 2 --low-memory"
    print("--parallel 2 --low-memory gave the same audio")


def decoders(binary, model):
    listed = json.loads(subprocess.run([binary, "options", model, "--json"], capture_output=True, check=True).stdout)["options"]
    names = next((o["choices"] for o in listed if o["name"] == "codec_decoder"), [])

    def answer(requests, *flags):
        lines = "".join(json.dumps({"type": "synthesize", "text": TEXT, "voice": "none", "seed": SEED, **r}) + "\n" for r in requests)
        result = subprocess.run([binary, "worker", model, *FLAGS, *flags], input=lines, capture_output=True, text=True, check=True)
        audio, errors = {}, {}
        for a in map(json.loads, result.stdout.splitlines()):
            if a["type"] == "chunk":
                audio[a["id"]] = audio.get(a["id"], b"") + base64.b64decode(a["pcm"])
            elif a["type"] == "end":
                assert a["samples"] * 2 == len(audio[a["id"]])
                if a["codec_seconds"] > 0:
                    assert a["stages"]["codec"][0] > 0
            elif a["type"] == "error":
                errors[a["id"]] = (a["error"]["code"], a["error"]["option"])
        return audio, errors

    if not names:
        assert answer([{"id": "x", "codec_decoder": "original"}]) == ({}, {"x": ("unsupported", "codec_decoder")})
        print("codec_decoder is refused, as the file holds the codec's own decoder alone")
        return
    # Every decoder twice, the own one between the distilled ones, and a request that names none.
    requests = [{"id": f"{i}-{name}", "codec_decoder": name} for i in range(2) for name in names]
    requests += [{"id": "default"}, {"id": "x", "codec_decoder": "w1536-48k"}]
    audio, errors = answer(requests)
    assert errors == {"x": ("out_of_range", "codec_decoder")}, errors
    own = audio["default"]
    for name in names:
        assert audio[f"0-{name}"] == audio[f"1-{name}"] and len(audio[f"0-{name}"]) == len(own), name
    assert audio["0-" + names[0]] == own and len({audio["0-" + name] for name in names}) == len(names), "two decoders gave the same audio"
    for flags in (["--parallel", "2"], ["--low-memory"], ["--parallel", "2", "--low-memory"]):
        assert answer(requests, *flags) == (audio, errors), f"{flags} decoded otherwise"
    with tempfile.TemporaryDirectory() as tmp:
        for name in names[1:]:
            out = Path(tmp) / "say.wav"
            subprocess.run([binary, "say", model, "--text", TEXT, "--seed", str(SEED), "--codec-decoder", name, *FLAGS, "-o", out], check=True)
            expected = audio["0-" + name]
            if name == "fast-24k":
                with wave.open(str(out)) as w:
                    assert w.getframerate() == 24000
                expected = memoryview(expected).cast("h")[::2].tobytes()
            assert frames(out) == expected, name
            # As a worker's flag it is the default of every request.
            assert answer([{"id": "default"}], "--codec-decoder", name)[0]["default"] == audio["0-" + name], name
    print(f"codec_decoder {', '.join(names[1:])}: the own decoder's length and other audio, the same with --parallel 2, --low-memory and "
          "say, and a name the file does not hold refused")


def main():
    binary, model = sys.argv[1:3]
    chunks(binary, model)
    parallel(binary, model)
    decoders(binary, model)


if __name__ == "__main__":
    main()
