---
name: speed-up
description: Make irodori-cpu faster or lighter in memory, or measure it, and show the result with numbers. Covers finding where the time goes (the worker's stages, the share of the host's peak), changing a kernel or a stage, checking the output against the official dumps and the plain kernels, timing a change against its baseline in alternate runs, measuring on Muse's VM, and recording the result in AGENTS.md. Use when asked to speed up, profile or optimize a stage or a kernel, cut memory, compare precisions, measure RTFx or the CER, or run the benchmarks on Muse (速くする、高速化、計測、ベンチマーク、RTFx、メモリーを減らす、Muse で測る). Not for a release (release) or for rewriting the pages (docs).
---

# Making irodori-cpu faster

A change to the computation goes in only when a measurement shows a gain beyond the noise and the checks against the
official implementation still pass. AGENTS.md's Measuring holds the rules; every result so far and the open questions
are in the private repository nyosegawa/irodori-cpu-plan (`measurements/`, `open-questions.md`). Read them first.

## 1. Find where the time goes

- The worker's `end` line gives each stage's seconds and multiply-adds. `bench/worker-bench.py TEXTS -- COMMAND` sums
  them over the 20 sentences of `bench/speechcpp-baseline.sh` (its `texts.txt`) with a voice file `v`.
- `build/peak` (built on x86) measures the host's peaks on 1 to N threads; `bench/share.py BENCH.jsonl PEAK.jsonl
  THREADS [f32|bf16|int8]` gives each stage's share of the peak of the instruction its precision runs on.
- A stage is worth working on in proportion to its share of the time and the distance from its peak. A stage at 80%
  of the peak gains little from a faster kernel; a cheaper operation (a lower precision, less work) is what is left.

## 2. Change it

- A kernel exists twice: in `src/kernels/plain.cpp`, which runs anywhere and is the reference, and in the AVX-512
  files. A change to what a kernel computes changes both, and `src/numeric.h` when the rounding changes.
- Try ideas behind an environment switch on a branch that never merges, then write the one that gains again on main
  without the switch.
- Comments keep only what the code cannot show, with a measured value's condition and date (AGENTS.md's Code).

## 3. Check the output

Use the EC2 instance type and region in AGENTS.md. Check `lscpu -e` and `lscpu` for separate cores and CPU flags.
Stop the test instance when the checks and measurements end, even on failure. Run these checks with the AVX-512
kernels and again under `IRODORI_KERNELS=plain`:

- `build/kernels-check`: every kernel against the plain one, at every precision and weight type.
- The stage checks against the official dumps: `build/<stage>-check <model.gguf> <dump dir>...` for `text`, `voice`,
  `dit`, `codec`, `synthesis` and `encoder`, at each precision with `IRODORI_PRECISION=bf16` or `int8`.
  `tests/bounds.h` holds each precision's bounds and why; a bound is loosened only with a measurement that shows the
  official code differs as much from itself (its weights rounded as the file's are, or another device).
- The dumps come from speech.cpp's `reference/irodori-tts-v5/dump.py` (its usage is at its top) and the cases of
  `text_cases.py`; keep them on the development machine, outside the repository.
- For the Fast Decoder, follow `tests/fast-decoder-dump.py` and compare the native 24 kHz samples with
  `fast-decoder-check`. Pull `fast-24k` before running the worker and server checks so they exercise it.
- A change that rounds differently (another order of sums, a lower precision) is also judged as heard:
  `bench/cer.py`, speech-bench's 20 Japanese sentences with seeds 1 and 2, before and after.

## 4. Measure

- On one machine and one boot, build the baseline and the change into separate folders and run them alternately
  (A B A B …), at least 3 rounds, through `bench/timed.py OUT -- python3 bench/worker-bench.py texts.txt -- COMMAND`,
  which records the wall time, the peak memory and the steal. Compare medians.
- Record with every result: the commit, the CPU's model and flags, the kernels the worker logged, the boot time, the
  peak resident memory and the steal. Numbers from different VMs are compared by their share of each host's peak, not
  by their absolute values.
- Measure the case users run: v5-Small-MF at 4 steps, Q8_0 at int8 and F16 at f32, with 4 threads, and under
  `systemd-run --scope -p CPUQuota=150%` with 2 threads, which stands for Muse.
- On Muse's VM itself, everything goes under `/home/hatch/workspace/irodori-cpu-bench` (`$W`), which survives a
  replaced VM: `bench/speechcpp-baseline.sh` makes the sentences and the voice file there and times speech.cpp, then
  `bench/muse-worker.sh` builds the checkout at `$W/irodori-cpu` and times 1, 2 and 4 threads. Both continue from
  their results when run again. Run them in the foreground within one turn; a process left in the background may stop
  when the turn ends.

## 5. Decide and record

- A gain within the spread between rounds of one build does not go in, however clean its code.
- A change that trades speed for memory states both; when the trade is not clear, the user decides.
- The commit's body gives the numbers before and after with their conditions. irodori-cpu-plan's file of the topic gets
  the new table or row, and its `open-questions.md` loses what was answered and gains what was found. A number the
  README or docs give that moved is replaced there in the same commit (docs skill), so that a release measures nothing:
  `python3 bench/readme-numbers.py OUT texts.txt v [--precisions ...]` gives the README's table in a few minutes, and
  with `--cer PROMPTS` its CER, needed only when the audio changed (`say` before and after, compared byte for byte).
  Precisions may run on two machines at once.
