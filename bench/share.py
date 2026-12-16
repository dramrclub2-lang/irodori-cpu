"""Each stage's speed as a share of the host's peak: the summary line of worker-bench.py (its stages' seconds and
multiply-adds) against peak's line for the same thread count.

    python3 bench/share.py BENCH.jsonl PEAK.jsonl THREADS [f32|bf16|int8]

A stage's matrix products are compared with the peak of the instruction the precision runs them on: the float32 FMA,
vdpbf16ps or vpdpbusd; on a host without them (AVX2), bf16 runs on the FMA and int8 on vpmaddubsw (maddubs_gops).
"""
import json
import sys

bench_path, peak_path, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
precision = sys.argv[4] if len(sys.argv) > 4 else "f32"
summary = [json.loads(line) for line in open(bench_path) if line.strip()][-1]
peak = next(p for p in map(json.loads, open(peak_path)) if p["threads"] == threads)
top = {"f32": peak["fma_f32_gflops"], "bf16": peak["dpbf16_gflops"] or peak["fma_f32_gflops"],
       "int8": peak["vnni_gops"] or peak.get("maddubs_gops", 0)}[precision]
print(f"peak on {threads} threads: {top:.0f} G operations a second ({precision}), memory {peak['read_gbps']:.0f} GB/s")
total = sum(seconds for seconds, _ in summary["stages"].values())
for name, (seconds, macs) in summary["stages"].items():
    rate = 2 * macs / seconds / 1e9 if seconds else 0
    print(f"{name:9} {seconds:8.2f} s ({100 * seconds / total:4.1f}%)  {2 * macs / 1e9:9.1f} GFLOP  {rate:6.1f} GFLOPS  "
          f"{100 * rate / top:5.1f}% of peak")
