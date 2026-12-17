"""Speaks one text in several candidate voices, a seed each, with one irodori-cpu worker, so that the user can choose a
voice to keep in a voice file.

    python3 candidates.py OUT_DIR [--caption WORDS] [--model MODEL] [--count N | --seeds 1,2,...] [--text TEXT]
                          [--bin IRODORI] [-- WORKER OPTIONS...]

With --caption the voice is described in words, which irodori-tts-v5 and the PDD models take, so the model is
irodori-tts-v5-pdd4, as fast as irodori-tts-v5-mf, unless --model says otherwise; without it the model picks the voices. The text is by default a sentence of about 60
characters that goes from sad to glad, so that the user hears each candidate in both, and the clip chosen is long
enough to make a voice file from. Each candidate is OUT_DIR/candidate-<seed>.wav; one already there is kept, so a run
stopped halfway is continued by running it again. The worker options after `--` (`--threads 2 --precision int8`)
apply to every candidate. Progress goes to stderr; one JSON line listing the files goes to stdout.
"""
import argparse
import json
import os
import sys

from irodori_worker import Worker, command_path, write_wav

TEXT = "大切にしていた花瓶を割ってしまって、昨日は本当に悲しかったです。でも今朝、友だちが花をくれて、すごくうれしくなりました。"


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser(description="Speaks one text in several candidate voices with one irodori-cpu worker.")
    p.add_argument("out_dir")
    p.add_argument("--caption", help="the voice in words, such as 落ち着いた低い男性の声 (not irodori-tts-v5-mf)")
    p.add_argument("--model")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seeds", help="the seeds, comma-separated, in place of 1 to --count")
    p.add_argument("--text", default=TEXT)
    p.add_argument("--bin", help="irodori-cpu, if it is not on PATH or in ~/.local/bin")
    a = p.parse_args(argv)

    model = a.model or ("irodori-tts-v5-pdd4" if a.caption else "irodori-tts-v5-mf")
    if a.caption and model.startswith("irodori-tts-v5-mf"):
        sys.exit("candidates: irodori-tts-v5-mf does not take a voice in words; leave --model out, or give irodori-tts-v5-pdd4 or irodori-tts-v5")
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(range(1, a.count + 1))
    os.makedirs(a.out_dir, exist_ok=True)
    options = {"voice_caption": a.caption} if a.caption else {}
    worker = None
    made = []
    for n, seed in enumerate(seeds, 1):
        path = os.path.join(a.out_dir, f"candidate-{seed}.wav")
        if not os.path.exists(path):
            if worker is None:
                worker = Worker([command_path(a.bin), "worker", model] + extra)
            pcm, error = worker.speak(a.text, "none", seed=seed, **options)
            if error is not None:
                sys.exit(f"candidates: seed {seed}: {error.get('message', error)}")
            write_wav(path + ".tmp", worker.rate, pcm)
            os.replace(path + ".tmp", path)
        made.append(path)
        print(f"candidates: {n} of {len(seeds)}: {path}", file=sys.stderr, flush=True)
    if worker is not None:
        worker.close()
    print(json.dumps({"model": model, "caption": a.caption, "text": a.text, "candidates": made}, ensure_ascii=False))


main()
