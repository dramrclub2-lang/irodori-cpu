"""Times a worker as a program reading many sentences drives it: one synthesis request after another, each answered
before the next, or with --at-once all of them sent first and answered as they end (for --parallel).

    python3 bench/worker-bench.py TEXTS [--at-once] -- COMMAND...

TEXTS has a sentence per line; COMMAND starts the worker with a voice named `v` (for example
`build/irodori-cpu worker MODEL.gguf --add-voice v=VOICE.gguf`, or `speech worker irodori-tts-v5-mf:f16 --add-voice
v=VOICE.gguf`). It prints one JSON line per sentence, with the time to its first audio and the SHA-256 of its 16-bit
samples, then a summary, to stdout.
"""
import base64
import hashlib
import json
import statistics
import subprocess
import sys
import time

texts_path, command = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
at_once = "--at-once" in sys.argv[2:sys.argv.index("--")]
texts = [line.strip() for line in open(texts_path, encoding="utf-8") if line.strip()]
start = time.time()
worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
ready = json.loads(worker.stdout.readline())
if ready["type"] != "ready":
    sys.exit(f"the worker did not start: {ready}")
rate = ready["model"]["sample_rate"]
loaded = time.time() - start
audio = synthesis = 0.0
firsts = []
stages = {}  # name: [seconds, multiply-adds], summed over the sentences, when the worker reports them
if at_once:
    t0 = time.time()
    for n, text in enumerate(texts):
        worker.stdin.write(json.dumps({"type": "synthesize", "id": str(n), "text": text, "voice": "v", "seed": n}, ensure_ascii=False) + "\n")
    worker.stdin.flush()
    samples, digests, firsts_at, open_ = {}, {}, {}, set(map(str, range(len(texts))))
    while open_:
        answer = json.loads(worker.stdout.readline())
        n = answer.get("id")
        if answer["type"] == "chunk":
            pcm = base64.b64decode(answer["pcm"])
            firsts_at.setdefault(n, time.time() - t0)
            samples[n] = samples.get(n, 0) + len(pcm) // 2
            digests.setdefault(n, hashlib.sha256()).update(pcm)
        elif answer["type"] == "end":
            for name, (seconds, macs) in answer.get("stages", {}).items():
                stages.setdefault(name, [0.0, 0.0])
                stages[name][0] += seconds
                stages[name][1] += macs
            open_.discard(n)
            print(json.dumps({"n": int(n), "seconds": round(samples[n] / rate, 2), "ended": round(time.time() - t0, 3),
                              "first": round(firsts_at[n], 3), "sha256": digests[n].hexdigest()}))
        elif answer["type"] != "progress":
            sys.exit(f"sentence {n}: {answer}")
    synthesis = time.time() - t0
    audio = sum(samples.values()) / rate
    firsts = list(firsts_at.values())
for n, text in enumerate(texts if not at_once else []):
    t0 = time.time()
    worker.stdin.write(json.dumps({"type": "synthesize", "id": str(n), "text": text, "voice": "v", "seed": n}, ensure_ascii=False) + "\n")
    worker.stdin.flush()
    samples = 0
    first = None
    digest = hashlib.sha256()
    while True:
        answer = json.loads(worker.stdout.readline())
        if answer.get("id") != str(n):
            continue
        if answer["type"] == "chunk":
            pcm = base64.b64decode(answer["pcm"])
            if first is None:
                first = time.time() - t0
            samples += len(pcm) // 2
            digest.update(pcm)
        elif answer["type"] == "end":
            for name, (seconds, macs) in answer.get("stages", {}).items():
                stages.setdefault(name, [0.0, 0.0])
                stages[name][0] += seconds
                stages[name][1] += macs
            break
        elif answer["type"] == "progress":
            continue
        else:
            sys.exit(f"sentence {n}: {answer}")
    seconds, took = samples / rate, time.time() - t0
    audio += seconds
    synthesis += took
    firsts.append(first)
    print(json.dumps({"n": n, "seconds": round(seconds, 2), "took": round(took, 3), "first": round(first, 3), "rtfx": round(seconds / took, 2),
                      "sha256": digest.hexdigest()}))
worker.stdin.close()
worker.wait()
print(json.dumps({"sentences": len(texts), "audio": round(audio, 1), "synthesis": round(synthesis, 1), "rtfx": round(audio / synthesis, 3),
                  "first": round(statistics.median(firsts), 3), "load": round(loaded, 1), **({"stages": stages} if stages else {})}))
