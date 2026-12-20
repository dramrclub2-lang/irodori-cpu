# AGENTS.md

irodori-cpu runs Irodori-TTS v5 on the CPU alone: v5-Small-MF at 4 steps (the default), v5-Small at 40 guided steps,
and DeNA's PDD distillations of v5-Small at 4 and 2 steps. Its first target is Muse's VM (4 vCPU, x86), where an agent
runs it for the people who use Muse; it also runs on other x86 and ARM CPUs and on Macs.

The measurements, Muse's runs, what was tried and not kept, the open questions and the plans are in the maintainer's
private repository nyosegawa/irodori-cpu-plan. Read it before measuring or speeding something up, and record results
there. Without access to it, give the numbers in the commit's body.

## Decisions

- Throughput comes first: what counts is when a sentence, or the last of many, is done.
- Memory is spent for speed: the weights are packed once and kept. `--low-memory` builds each stage when it runs.
- A voice is computed once into a voice file, the same file speech.cpp's `speech voice` makes.
- It answers as speech.cpp's `speech worker` does (JSON Lines), with speech.cpp's option names and error codes, so a
  program written for speech.cpp only chooses which process to start. `serve` speaks OpenAI's `/v1/audio/speech`.
- It reads the GGUF files speech.cpp makes, with its own reader. `pull` fetches them at the revisions and SHA-256 that
  speech.cpp's catalog pins (`tools/models.cpp`). One binary runs every model, told apart by the file's keys.
- `--precision` is `f32`, `bf16` or `int8` (the default) for the DiT's and the codec's products; `,part=p` sets a part
  apart. The text encoders, the norms and the activations stay float32.
- Where a speed-up goes (2026-12-16): one that gives the same values, or keeps a precision within `tests/bounds.h` and
  its CER, becomes the default. One that rounds more becomes a part of `--precision`. One that computes something else
  (fewer steps, a continuation, a distilled codec decoder) is an option of its own, by speech.cpp's name, and off by
  default; a request without it gives the same audio, byte for byte.
- Which model for what (2026-12-20): v5-Small-MF is the default. On Muse's EPYC 9D25, PDD2 ran 1.23 times as fast
  as MF with the original decoder and 1.60 times as fast with fast-24k. It slurs long continuations. Use PDD4
  for accuracy and voice captions.
- The reading skill's `read-aloud.py` prefers MF with `fast-24k` and offers `--original` for full bandwidth.
  Keep voice candidates and the CLI, worker and server defaults on the original decoder. The worker always sends
  48 kHz PCM. The fast decoder runs at f32 even when the rest of the model uses int8.
- Kept as they are: no external dependency, models pinned by revision and SHA-256, child processes started by
  posix_spawn without a shell, and CI without `pull_request_target` or caches.

## Layout

- `src/`: the synthesis, one file pair per stage (`text-encoder`, `duration`, `dit`, `sampler`, `codec`, `encoder`,
  `synthesizer` and others), and in `src/audio/` the encoders `serve` uses (FLAC, Opus, MP3, AAC).
- `src/kernels/`: `plain.cpp`, which runs anywhere and is the reference, and each instruction set's kernels in files
  of their own behind `src/kernels.h`. `src/numeric.h` holds the rounding that every set shares.
- `tools/`: the command `irodori-cpu` (`say`, `worker`, `serve`, `voice`, `pull`, `update`, `options`).
- `tests/`: the checks against the official implementation's dumps (`<stage>-check`), `kernels-check` (every set
  against plain), the checks of the worker, serve and the audio encoders, and `isa-audit.py`.
- `bench/`: the timing scripts. `skills/`: the agent skills. `README.md`, `README.en.md` and `docs/`: the user's pages.
- `.github/workflows/build.yml`: the Linux x64 and arm64 archives (GCC 11) and the macOS arm64 one; a tag
  `v<version>` makes a draft release.

Build with `cmake -B build && cmake --build build -j`.

## Kernel sets

- x86, tried in this order: `amx`, `avx512`, `avx512-vnni`, `avx512-skx`, `avx-vnni`, `avx2`. ARM: `sme`, `i8mm`,
  `dotprod`, `neon`. A CPU that runs none of them runs plain, and the log says so. `IRODORI_KERNELS=<name>` forces one.
- Every set computes what plain computes: int8 to the bit, f32 and bf16 within `kernels-check`'s bounds.
- A set's instructions must stay in its own files. On Linux `add_isa` in CMakeLists.txt links each x86 family into one
  object with local symbols, and `tests/isa-audit.py` fails a build where they leak. 0.1.8 stopped with SIGILL on CPUs
  without AVX-512 because they did.

## Machines

- Muse's VM: 4 vCPU but about 1.5 CPUs of work, so it runs with `--threads 2 --precision int8`. The host is an AMD
  EPYC 9D25 or an Intel Xeon 8321HC. All processes together get about 5.5 GiB. Only `/home/hatch` survives a
  replacement. It runs as root behind a proxy: keep its environment, and give tar `--no-same-owner`.
- For cloud tests, prefer AWS EC2 in Tokyo (`ap-northeast-1`). Run the usual x86 benchmarks on a `c8a.xlarge`
  (Zen 5, 4 physical cores, no SMT) with default tenancy and no other workloads. Check the CPU topology with
  `lscpu -e` and stop the instance after use.
- Earlier GCP `c4d-highcpu-4` runs used 2 physical cores with SMT. Rerun the baseline on AWS before judging a
  change. On either machine, 2 threads on separate cores under `CPUQuota=150%` approximate Muse's CPU allowance.

## Measuring

- A change and its baseline run alternately on one boot, 3 rounds or more, and their medians are compared. A gain
  within the rounds' spread does not go in.
- Measure the case users run: v5-Small-MF's Q8_0 file at int8, on 4 threads and under `CPUQuota=150%` with 2.
- Record the commit, the CPU, the kernel set, the boot time, the peak memory and the steal. Compare different
  machines by each one's share of its own peak (`bench/peak.cpp`), not by RTFx.
- Correctness: the official dumps through `<stage>-check` within `tests/bounds.h`, and `bench/cer.py` for a change
  that rounds differently.

## Code

- Comments are English and few. They say only what the code cannot: a quirk and the failure it causes, a measured
  value with its condition and date, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of what it does.
- No fallback that hides itself: what runs slower than it should says so.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a value.

## Workflow

- Commit to main as the work goes: one English sentence in the imperative, and a body that says what and why, with
  the numbers before and after.
- README.md is Japanese and short, README.en.md follows it, and `docs/` holds what a user looks up.
- Release with the `release` skill. The maintainer makes the keys and signs; an agent never makes, holds or asks for
  a key. Published tags and releases are never moved.

## Skills

`skills/` (linked from `.claude/skills` and `.agents/skills`) holds `irodori-cpu` (using it, on Muse and elsewhere),
`release`, `docs` and `speed-up`. Use one whenever a task matches it.
