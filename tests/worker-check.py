"""Run with python3 tests/worker-check.py build/irodori-cpu [MODEL].

Checks the worker's --parallel: each request is answered once, with the same audio as the worker without it, and a
short request sent after a long one ends first, since they are spoken at once.
"""

import base64
import json
import subprocess
import sys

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


def main():
    exe = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "irodori-tts-v5-mf"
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


main()
