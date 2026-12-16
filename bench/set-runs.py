"""Times a build's kernel sets against each other on one machine: its worker on the 20 sentences of
speechcpp-baseline.sh under IRODORI_KERNELS, one set after another, so that their speeds compare within one run.

    python3 bench/set-runs.py W BINARY MODEL.gguf SET... [--rounds N] [-- WORKER OPTIONS...]

W is a folder for the runs; the voice file is made there once, from the binary's own `say --voice none --seed 3`, as
release-runs.py makes it. Each round runs every set once, the order reversed every other round. The worker options
default to `--threads 4 --precision int8`. It prints the machine, then a JSON line a set, with the load average (of one
minute) at the start of each run, since other work on the machine slows all sets. MODEL may be a v5-Small-MF file of
any type.
"""
import json
import os
import platform
import statistics
import subprocess
import sys

BENCH = os.path.dirname(os.path.abspath(__file__))
REFERENCE = "こんにちは。今日は、新しい声のための参照の音声を録音しています。少しゆっくり、はっきりと話してみますね。"


def output(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def machine():
    if platform.system() == "Darwin":
        cores = " and ".join(f"{output('sysctl', '-n', f'hw.perflevel{i}.physicalcpu')} {output('sysctl', '-n', f'hw.perflevel{i}.name')}"
                             for i in range(int(output("sysctl", "-n", "hw.nperflevels"))))
        return f"{output('sysctl', '-n', 'machdep.cpu.brand_string')}, cores: {cores}"
    return output("sh", "-c", "lscpu | grep -E '^(Model name|CPU\\(s\\))' | tr -s ' ' | paste -sd, -")


def main():
    args = sys.argv[1:]
    options = args[args.index("--") + 1:] if "--" in args else ["--threads", "4", "--precision", "int8"]
    args = args[:args.index("--")] if "--" in args else args
    rounds = 3
    if "--rounds" in args:
        rounds = int(args[args.index("--rounds") + 1])
        del args[args.index("--rounds"):args.index("--rounds") + 2]
    w, exe, model, *sets = args
    os.makedirs(w, exist_ok=True)
    voice, texts = os.path.join(w, "v.voice.gguf"), os.path.join(w, "texts.txt")
    if not os.path.exists(voice):
        wav = os.path.join(w, "ref.wav")
        subprocess.run([exe, "say", model, "--voice", "none", "--seed", "3", "--text", REFERENCE, "-o", wav], check=True)
        subprocess.run([exe, "voice", "--model", model, wav, voice], check=True)
    if not os.path.exists(texts):
        script = open(os.path.join(BENCH, "speechcpp-baseline.sh"), encoding="utf-8").read()
        with open(texts, "w", encoding="utf-8") as f:
            f.write(script.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0] + "\n")

    print(f"{machine()}; {os.path.basename(model)}; {' '.join(options)}", flush=True)
    runs = {s: [] for s in sets}
    for r in range(rounds):
        for s in sets if r % 2 == 0 else list(reversed(sets)):
            name = os.path.join(w, f"{s}-{r}")
            load = os.getloadavg()[0]
            timed = subprocess.run([sys.executable, os.path.join(BENCH, "timed.py"), name, "--", sys.executable, os.path.join(BENCH, "worker-bench.py"),
                                    texts, "--", exe, "worker", model, "--add-voice", f"v={voice}", *options],
                                   check=True, stdout=subprocess.PIPE, text=True, env={**os.environ, "IRODORI_KERNELS": s}).stdout
            if "exit: 0" not in timed:
                sys.exit(f"{s}: {timed}{open(name + '.err').read()}")
            result = json.loads(open(name + ".jsonl").read().splitlines()[-1])
            result["peak"] = int(timed.split("peak RSS MiB: ")[1].split()[0])
            result["busy"] = round(load, 1)
            runs[s].append(result)
            print(f"round {r + 1}: {s}: RTFx {result['rtfx']}, load average {result['busy']}", file=sys.stderr, flush=True)
    for s, rs in runs.items():
        stages = {k: round(statistics.median(x["stages"][k][0] for x in rs), 2) for k in rs[0]["stages"]}
        print(json.dumps({"set": s, "rtfx": [x["rtfx"] for x in rs], "median": statistics.median(x["rtfx"] for x in rs),
                          "first": statistics.median(x["first"] for x in rs), "load": statistics.median(x["load"] for x in rs),
                          "audio": rs[0]["audio"], "peak_mib": max(x["peak"] for x in rs), "stages": stages, "load_average": [x["busy"] for x in rs]}))


main()
