"""Compares irodori-cpu's Opus, MP3 or AAC encoder with other encoders on the same speech, by what a listener would
hear: each encoder's output decoded by ffmpeg, its delay found and removed, then scored against the original by
ViSQOL v3 in audio mode (48 kHz, MOS-LQO from 1 to 5) where a ViSQOL binary is given, PESQ wide-band (P.862.2, at
16 kHz) where Python's pesq is installed, and the SNR. Our encoder's speed is its single-thread time over the corpus.

    python3 bench/codec-quality.py CORPUS_DIR --codec opus --kbps 32,64 [--ours build/stream-encode]
        [--visqol PATH] [--keep DIR] [--json OUT.json]

CORPUS_DIR holds 48 kHz mono WAV files. The other encoders are ffmpeg's: for opus libopus (VBR as ours is, and CBR),
for mp3 libmp3lame at a constant bitrate, for aac Apple's AudioToolbox (aac_at) where present and ffmpeg's own aac.
Compare at the rate actually spent, which is printed: libopus's VBR spent 70.9 kbps on this speech when asked for 64.
"""
import argparse
import array
import csv
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import wave

REFERENCES = {
    "opus": [("libopus", ["-c:a", "libopus", "-application", "audio"], "ogg"),
             ("libopus-cbr", ["-c:a", "libopus", "-application", "audio", "-vbr", "off"], "ogg")],
    "mp3": [("lame", ["-c:a", "libmp3lame", "-compression_level", "2"], "mp3")],
    "aac": [("aac_at", ["-c:a", "aac_at", "-aac_at_mode", "cbr"], "m4a"), ("ffmpeg-aac", ["-c:a", "aac"], "m4a")],
}
SUFFIX = {"opus": "ogg", "mp3": "mp3", "aac": "aac"}


def read_wav(path):
    with wave.open(path) as w:
        if w.getframerate() != 48000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            sys.exit(f"{path} is not 48 kHz mono 16-bit")
        data = array.array("h", w.readframes(w.getnframes()))
    return [v / 32768.0 for v in data]


def write_wav(path, samples, rate=48000):
    data = array.array("h", (max(-32768, min(32767, int(round(v * 32768.0)))) for v in samples))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def decode(path, rate=48000):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return array.array("f", out).tolist()


def lag(reference, degraded, most=4096):
    """The delay of degraded behind reference, by normalized correlation over a stretch of speech."""
    start = max(range(0, max(1, len(reference) - 48000), 4800), key=lambda i: sum(abs(v) for v in reference[i:i + 4800]))
    ref = reference[start:start + min(len(reference) - start, 96000)]
    try:
        import numpy as np
        seg_start = max(0, start - most)
        seg_end = min(len(degraded), start + len(ref) + most)
        a = np.asarray(ref, dtype=np.float64)
        b = np.asarray(degraded[seg_start:seg_end], dtype=np.float64)
        if len(b) >= len(a) and len(a) > 0:
            n = 1 << (len(a) + len(b) - 1).bit_length()
            cc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
            j_lo = max(0, start - most - seg_start)
            j_hi = min(len(b) - len(a), start + most - seg_start)
            if j_lo <= j_hi:
                cs = np.concatenate(([0.0], np.cumsum(b * b)))
                eb = cs[j_lo + len(a):j_hi + len(a) + 1] - cs[j_lo:j_hi + 1]
                score = cc[j_lo:j_hi + 1] / np.sqrt(np.maximum(eb, 1e-30))
                return seg_start + j_lo + int(np.argmax(score)) - start
    except ImportError:
        pass
    sub = ref[:2048]
    best, at = -1.0, 0
    for d in range(-most, most + 1):
        seg = degraded[start + d:start + d + len(sub)] if start + d >= 0 else []
        if len(seg) < len(sub):
            continue
        eb = sum(b * b for b in seg)
        c = sum(a * b for a, b in zip(sub, seg)) / math.sqrt(max(eb, 1e-30))
        if c > best:
            best, at = c, d
    best = -1.0
    for d in range(at - 4, at + 5):
        seg = degraded[start + d:start + d + len(ref)] if start + d >= 0 else []
        if len(seg) < len(ref):
            continue
        eb = sum(b * b for b in seg)
        c = sum(a * b for a, b in zip(ref, seg)) / math.sqrt(max(eb, 1e-30))
        if c > best:
            best, at = c, d
    return at


def aligned(reference, degraded):
    d = lag(reference, degraded)
    out = degraded[d:] if d >= 0 else [0.0] * -d + degraded
    out = out[:len(reference)]
    return out + [0.0] * (len(reference) - len(out))


def snr(reference, degraded):
    noise = sum((a - b) ** 2 for a, b in zip(reference, degraded))
    signal = sum(a * a for a in reference)
    return math.inf if noise == 0 else 10 * math.log10(signal / noise)


def pesq_wb(ref_path, deg_path, folder):
    try:
        from pesq import pesq
    except ImportError:
        return None
    r16, d16 = (decode(p, 16000) for p in (ref_path, deg_path))
    n = min(len(r16), len(d16))
    import numpy
    return float(pesq(16000, numpy.array(r16[:n]), numpy.array(d16[:n]), "wb"))


def visqol_batch(binary, pairs):
    if not binary:
        return [None] * len(pairs)
    with tempfile.TemporaryDirectory() as tmp:
        batch = os.path.join(tmp, "pairs.csv")
        results = os.path.join(tmp, "results.csv")
        with open(batch, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["reference", "degraded"])
            w.writerows(pairs)
        out = subprocess.run([binary, "--batch_input_csv", batch, "--results_csv", results],
                             capture_output=True, text=True)
        if out.returncode or not os.path.isfile(results):
            sys.exit(f"ViSQOL batch failed: {out.stdout[-300:]} {out.stderr[-300:]}")
        with open(results, newline="") as f:
            rows = list(csv.DictReader(f))
        scores = {(r["reference"], r["degraded"]): float(r["moslqo"]) for r in rows}
        if len(rows) != len(pairs) or scores.keys() != set(pairs):
            sys.exit(f"ViSQOL did not return one score for each of the {len(pairs)} pairs")
        return [scores[pair] for pair in pairs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("--codec", required=True, choices=sorted(REFERENCES))
    p.add_argument("--kbps", required=True)
    p.add_argument("--ours", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "stream-encode"))
    p.add_argument("--visqol")
    p.add_argument("--keep")
    p.add_argument("--json")
    p.add_argument("--only", help="comma-separated encoder names to run")
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.corpus, "*.wav")))
    if not files:
        sys.exit(f"no WAV files in {a.corpus}")
    folder = a.keep or tempfile.mkdtemp()
    os.makedirs(folder, exist_ok=True)
    encoders = [("ours", None, SUFFIX[a.codec])] + REFERENCES[a.codec]
    if a.only:
        encoders = [e for e in encoders if e[0] in a.only.split(",")]
    results = []
    for kbps in [int(k) for k in a.kbps.split(",")]:
        for name, args, suffix in encoders:
            scores, pairs, seconds, nbytes, took = [], [], 0.0, 0, 0.0
            for f in files:
                stem = os.path.splitext(os.path.basename(f))[0]
                reference = read_wav(f)
                seconds += len(reference) / 48000
                out = os.path.join(folder, f"{stem}-{name}-{kbps}.{suffix}")
                if name == "ours":
                    raw = array.array("f", reference).tobytes()
                    t = time.perf_counter()
                    enc = subprocess.run([a.ours, a.codec, str(kbps)], input=raw, capture_output=True)
                    took += time.perf_counter() - t
                    if enc.returncode != 0:
                        sys.exit(f"{a.ours} {a.codec} {kbps} failed: {enc.stderr.decode()[-300:]}")
                    open(out, "wb").write(enc.stdout)
                else:
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f, *args, "-b:a", f"{kbps}k", out], check=True)
                nbytes += os.path.getsize(out)
                degraded = aligned(reference, decode(out))
                deg_wav = os.path.join(folder, f"{stem}-{name}-{kbps}.wav")
                write_wav(deg_wav, degraded)
                pairs.append((os.path.abspath(f), os.path.abspath(deg_wav)))
                scores.append({"file": stem, "snr": snr(reference, degraded), "pesq": pesq_wb(f, deg_wav, folder)})
            for score, value in zip(scores, visqol_batch(a.visqol, pairs)):
                score["visqol"] = value
            row = {"encoder": name, "kbps": kbps, "actual_kbps": nbytes * 8 / seconds / 1000,
                   "speed": seconds / took if took else None, "files": scores}
            for k in ("visqol", "pesq", "snr"):
                vals = [s[k] for s in scores if s[k] is not None]
                row[k] = statistics.mean(vals) if vals else None
                row[k + "_min"] = min(vals) if vals else None
            results.append(row)
            fmt = lambda v: "-" if v is None else f"{v:.3f}"
            print(f"{name:12} {kbps:4d} kbps (actual {row['actual_kbps']:6.1f})  ViSQOL {fmt(row['visqol'])} (min {fmt(row['visqol_min'])})"
                  f"  PESQ-WB {fmt(row['pesq'])} (min {fmt(row['pesq_min'])})  SNR {row['snr']:.2f} dB"
                  + (f"  {row['speed']:.1f}x real time on one thread" if row["speed"] else ""), flush=True)
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
