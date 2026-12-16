"""Check the streaming audio encoders with ffmpeg. Usage: python3 tests/stream-check.py build/stream-encode"""

import array
import math
import random
import subprocess
import sys


def encode(fmt, samples):
    return subprocess.check_output([sys.argv[1], fmt], input=samples.tobytes())


def ffmpeg(data, *args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", *args, "-f", "s16le", "-"], input=data)


def check_flac():
    rng = random.Random(0)
    # Constant, high entropy, isolated impulses, a ramp, low residuals and a short final block.
    samples = array.array("f", [0] * 4096)
    samples.extend(rng.uniform(-1.1, 1.1) for _ in range(4096))
    samples.extend([0] * 1900 + [1, -1] + [0] * 2194)
    samples.extend((i - 2048) / 2048 for i in range(4096))
    samples.extend(rng.uniform(-0.0001, 0.0001) for _ in range(4096))
    samples.extend(math.sin(i / 60) for i in range(4096 * 128 + 1))
    original = encode("pcm48", samples)
    flac = encode("flac", samples)
    decoded = ffmpeg(flac, "-err_detect", "crccheck+explode", "-f", "flac", "-i", "-")
    assert len(original) == len(samples) * 2 and decoded == original
    print(f"FLAC: {len(samples)} samples identical after decoding, {len(flac)} bytes")


def check_pcm():
    # Include tones above 12 kHz to test rejection of aliases. Silence at both ends avoids differences in padding.
    samples = array.array("f", [0] * 512)
    tones = [91, 367, 2400, 7431, 10753, 13500, 20105]
    for i in range(48000):
        gain = math.sin(math.pi * i / 48000) ** 2 / len(tones)
        samples.append(gain * sum(math.sin(2 * math.pi * f * i / 48000) for f in tones))
    samples.extend([0] * 513)
    ref = ffmpeg(samples.tobytes() + bytes(4), "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "-",
                 "-af", "aresample=24000:filter_size=128:cutoff=1")
    want = array.array("h", ref)
    got = array.array("h", encode("pcm", samples))
    assert len(got) == len(want) == (len(samples) + 1) // 2
    error = sum((x - y) ** 2 for x, y in zip(want, got))
    snr = 10 * math.log10(sum(x * x for x in want) / error) if error else math.inf
    print(f"PCM: {len(got)} samples at 24 kHz, SNR {snr:.2f} dB against ffmpeg")
    assert snr > 72


if __name__ == "__main__":
    check_flac()
    check_pcm()
