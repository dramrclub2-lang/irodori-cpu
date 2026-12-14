"""The README's table of speed and memory, measured in minutes: for each precision, v5-Small-MF at 4 steps on 4 threads
and under CPUQuota=150% on 2, and v5-Small at 8 steps on 4 threads, from which its 40 and 16 steps are computed.

    python3 bench/readme-numbers.py OUT_DIR TEXTS VOICE [--precisions f32,bf16,int8] [--cer PROMPTS]

TEXTS and VOICE are the 20 sentences and the voice file of bench/speechcpp-baseline.sh. f32 and bf16 run the F16
files, int8 the Q8_0 ones. A row already in OUT_DIR is not run again. With --cer, the CER of each precision and model on
speech-bench's sentences too (bench/cer.py, which needs $SPEECH); it takes far longer, and is needed only when a change
moves the audio.

Only sampling depends on the steps, and its time is about proportional to them. On a c4d-highcpu-4 on 955ab85
(2026-12-15), the 40 and 16 steps computed from 8 came within 1.1% of a run of each at int8 and bf16; the rows of int8
and bf16 took 77 and 125 s. Under the quota a run moved by up to 4% between two runs of the same build.
"""
import argparse
import json
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
binary = os.path.join(here, "..", "build", "irodori-cpu")
parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("texts")
parser.add_argument("voice")
parser.add_argument("--precisions", default="f32,bf16,int8")
parser.add_argument("--cer")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)


def model(precision, name):
    return subprocess.run([binary, "pull", name if precision == "int8" else name + ":f16"], check=True,
                          capture_output=True, text=True).stdout.strip()


def worker(precision, file):
    return [binary, "worker", file, "--precision", precision, "--add-voice", "v=" + os.path.abspath(args.voice)]


def timed(name, command, quota=False):
    """The worker's summary and the peak memory in MiB of one run, OUT_DIR/name.*."""
    out = os.path.join(args.out, name)
    if not os.path.exists(out + ".timed"):
        run = [sys.executable, os.path.join(here, "timed.py"), out, "--", sys.executable,
               os.path.join(here, "worker-bench.py"), args.texts, "--"] + command
        if quota:
            subprocess.run(["sudo", "systemctl", "reset-failed", "readme-quota.scope"], capture_output=True)
            run = ["sudo", "systemd-run", "--scope", "--quiet", "--unit=readme-quota", "-p", "CPUQuota=150%",
                   f"--uid={os.getuid()}", f"--gid={os.getgid()}", "env", "HOME=" + os.environ["HOME"]] + run
        timing = subprocess.run(run, check=True, capture_output=True, text=True).stdout
        if "exit: 0" not in timing:
            sys.exit(f"{name} failed: {timing}\n{open(out + '.err').read()[-2000:]}")
        open(out + ".timed", "w").write(timing)
    summary = json.loads(open(out + ".jsonl").read().splitlines()[-1])
    peak = next(float(line.split(":")[1]) for line in open(out + ".timed") if line.startswith("peak RSS MiB"))
    return summary, peak


def steps(summary, n, measured):
    sampling = summary["stages"]["sampling"][0]
    return round(summary["audio"] / (summary["synthesis"] - sampling + sampling * n / measured), 3)


rows = {}
for p in args.precisions.split(","):
    mf, v5 = model(p, "irodori-tts-v5-mf"), model(p, "irodori-tts-v5")
    mf4, peak = timed(f"{p}-mf-t4", worker(p, mf) + ["--threads", "4", "--steps", "4"])
    mfq, _ = timed(f"{p}-mf-q2", worker(p, mf) + ["--threads", "2", "--steps", "4"], quota=True)
    v8, _ = timed(f"{p}-v5-t4-s8", worker(p, v5) + ["--threads", "4", "--steps", "8"])
    rows[p] = {"mf_t4": mf4["rtfx"], "v5_s40": steps(v8, 40, 8), "v5_s16": steps(v8, 16, 8), "mf_q2": mfq["rtfx"],
               "peak_mib_mf": peak}
    if args.cer:
        for m, file in (("mf", mf), ("v5", v5)):
            out = os.path.join(args.out, f"cer-{p}-{m}")
            if not os.path.exists(out + ".txt"):
                result = subprocess.run([sys.executable, os.path.join(here, "cer.py"), args.cer, out, "--"] +
                                        worker(p, file) + ["--threads", "4"], check=True, capture_output=True, text=True)
                open(out + ".txt", "w").write(result.stdout)
            rows[p]["cer_" + m] = json.loads(open(out + ".txt").read().splitlines()[-1])["cer"]
    print(json.dumps({"precision": p, **rows[p]}), flush=True)

commit = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
boot = subprocess.run(["uptime", "-s"], capture_output=True, text=True).stdout.strip()
print(json.dumps({"commit": commit, "cpu": cpu, "boot": boot}))
