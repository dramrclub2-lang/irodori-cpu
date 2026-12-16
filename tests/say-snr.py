"""Says one sentence with each kernel set of a build and gives the SNR of its samples against the plain kernels', the same
seed throughout: what a set's rounding does to a whole synthesis, beside what each stage's check gives.

    python3 tests/say-snr.py BINARY MODEL.gguf [--precision P] [--voice VOICE.gguf] [--threads N] [--folder DIR] SET...

The samples are 16-bit, so equal speech gives `equal`; speech of another length fails, and so does f32 below 40 dB, where a
set differs from plain only in the order of its float32 sums (the avx2 set gave 91.6 dB on a Zen 3, the AVX-512 and ARM
sets 85 to 95 dB). Only f32's SNR says how close a set is. A product's rounded input turns a difference of 1e-7 into a whole step of int8 in a few values, and each product after
it into more: the plain kernels against themselves, the starting noise changed by 1e-7 of its value, gave 7 dB at int8 on
this sentence with v5-Small-MF's Q8_0 file, and 68 dB at f32, where the F16 file gave 93 (2026-12-16). At int8 and bf16
read kernels-check, which compares each kernel on the same input, and the checks against the official dumps.
"""
import array
import math
import os
import subprocess
import sys
import tempfile
import time
import wave

TEXT = "こんにちは、今日はいい天気ですね。"


def option(args, name, default):
    if name not in args:
        return default
    at = args.index(name)
    value = args[at + 1]
    del args[at:at + 2]
    return value


def samples(path):
    with wave.open(path) as w:
        a = array.array("h", w.readframes(w.getnframes()))
        if sys.byteorder == "big":
            a.byteswap()
        return a, w.getframerate()


args = sys.argv[1:]
precision, voice = option(args, "--precision", "f32"), option(args, "--voice", "none")
threads, folder = option(args, "--threads", "4"), option(args, "--folder", None)
exe, model, *sets = args
folder = folder or tempfile.mkdtemp(prefix="say-snr-")
reference, failed = None, False
for s in ["plain", *sets]:
    path = os.path.join(folder, f"{s}-{precision.replace(',', '_')}.wav")
    start = time.time()
    subprocess.run([exe, "say", model, "--text", TEXT, "--seed", "1", "--voice", voice, "--precision", precision, "--threads", threads, "-o", path],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "IRODORI_KERNELS": s})
    took = time.time() - start
    got, rate = samples(path)
    if reference is None:
        reference = got
        print(f"{precision} plain: {len(got) / rate:.2f} s of speech in {took:.1f} s, {path}", flush=True)
        continue
    if len(got) != len(reference):
        print(f"{precision} {s}: FAILED, {len(got)} samples where plain gives {len(reference)}", flush=True)
        failed = True
        continue
    noise = sum((a - b) ** 2 for a, b in zip(got, reference))
    db = math.inf if noise == 0 else 10 * math.log10(sum(a * a for a in reference) / noise)
    low = precision == "f32" and db < 40
    failed |= low
    print(f"{precision} {s}: {'FAILED, ' if low else ''}{'equal' if noise == 0 else f'{db:.1f} dB'}, in {took:.1f} s", flush=True)
sys.exit(1 if failed else 0)
