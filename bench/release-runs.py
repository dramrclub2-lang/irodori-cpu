"""Times releases against each other on one machine: each release's worker on the 20 sentences of
speechcpp-baseline.sh, in turn, so that their speeds compare within one run.

    python3 bench/release-runs.py W RELEASE... [--rounds N] [-- WORKER OPTIONS...]

W is a folder that survives (on Muse, /home/hatch/workspace/irodori-cpu-bench). A RELEASE is a published version, whose
archive is fetched into W/releases with the system's curl and its SHA-256 checked against SHA256SUMS, and its signature
with ssh-keygen where the release has one; or the path of an archive not yet published (CI's build of main), checked
against a SHA256SUMS beside it. `RELEASE@FLAG...` runs it with more worker flags, such as `0.1.8@--low-memory`. The last
release named fetches the model (v5-Small-MF's Q8_0 file) and makes the voice file from its own `say --voice none
--seed 3`, as the earlier runs on Muse did. Each round runs every release once, the order reversed every other round; a
run already done is kept, so the script continues when started again. The worker options default to `--threads 2
--precision int8`.
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tarfile

BENCH = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BENCH)
RELEASES = "https://github.com/nyosegawa/irodori-cpu/releases/download"
REFERENCE = "こんにちは。今日は、新しい声のための参照の音声を録音しています。少しゆっくり、はっきりと話してみますね。"


def run(command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def fetch(url, path):
    run(["curl", "-fsSL", "-o", path, url])


def unpacked(w, path):
    """The binary of an archive given by its path, its SHA-256 checked against the SHA256SUMS beside it."""
    archive = os.path.basename(path)
    sums = os.path.join(os.path.dirname(os.path.abspath(path)), "SHA256SUMS")
    listed = dict(reversed(line.split()) for line in open(sums) if line.strip())
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if listed.get(archive) != digest:
        sys.exit(f"{archive}: SHA-256 {digest} is not the one {sums} lists")
    folder = os.path.join(w, "candidates", digest[:12])
    os.makedirs(folder, exist_ok=True)
    run(["tar", "-xzf", path, "--no-same-owner", "-C", folder])
    return os.path.join(folder, archive[:-len(".tar.gz")], "irodori-cpu")


def binary(w, version):
    if version.endswith(".tar.gz"):
        return unpacked(w, version)
    folder = os.path.join(w, "releases", f"irodori-cpu-{version}-linux-x64")
    exe = os.path.join(folder, "irodori-cpu")
    if os.path.exists(exe):
        return exe
    work = os.path.join(w, "releases", version)
    os.makedirs(work, exist_ok=True)
    archive = f"irodori-cpu-{version}-linux-x64.tar.gz"
    fetch(f"{RELEASES}/v{version}/{archive}", os.path.join(work, archive))
    fetch(f"{RELEASES}/v{version}/SHA256SUMS", os.path.join(work, "SHA256SUMS"))
    sums = dict(reversed(line.split()) for line in open(os.path.join(work, "SHA256SUMS")) if line.strip())
    digest = hashlib.sha256(open(os.path.join(work, archive), "rb").read()).hexdigest()
    if sums.get(archive) != digest:
        sys.exit(f"{archive}: SHA-256 {digest} is not the one SHA256SUMS lists")
    signature = os.path.join(work, "SHA256SUMS.sig")
    if subprocess.run(["curl", "-fsSL", "-o", signature, f"{RELEASES}/v{version}/SHA256SUMS.sig"]).returncode == 0:
        allowed = os.path.join(work, "allowed_signers")
        with open(allowed, "w") as f:
            f.writelines(f"irodori-cpu {line}" for line in open(os.path.join(REPO, "tools", "release-keys.pub")) if line.startswith("ecdsa"))
        with open(os.path.join(work, "SHA256SUMS")) as sums_file:
            run(["ssh-keygen", "-Y", "verify", "-f", allowed, "-I", "irodori-cpu", "-n", "irodori-cpu-release", "-s", signature], stdin=sums_file)
    else:
        print(f"{version}: no signature (releases before 0.1.4 have none); its SHA-256 is checked", flush=True)
    run(["tar", "-xzf", os.path.join(work, archive), "--no-same-owner", "-C", os.path.join(w, "releases")])
    return exe


def texts(w):
    path = os.path.join(w, "release-runs", "texts.txt")
    if not os.path.exists(path):
        script = open(os.path.join(BENCH, "speechcpp-baseline.sh"), encoding="utf-8").read()
        body = script.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
        open(path, "w", encoding="utf-8").write(body + "\n")
    return path


def main():
    args = sys.argv[1:]
    options = args[args.index("--") + 1:] if "--" in args else ["--threads", "2", "--precision", "int8"]
    args = args[:args.index("--")] if "--" in args else args
    rounds = 2
    if "--rounds" in args:
        rounds = int(args[args.index("--rounds") + 1])
        del args[args.index("--rounds"):args.index("--rounds") + 2]
    w, specs = args[0], args[1:]
    out = os.path.join(w, "release-runs")
    os.makedirs(out, exist_ok=True)
    # A release's label is its version, the one its binary reports for an archive, with its extra flags.
    versions, exes, flags = [], {}, {}
    for spec in specs:
        release, *extra = spec.split("@")
        exe = binary(w, release)
        version = run([exe, "--version"], capture_output=True, text=True).stdout.split()[-1]
        label = "+".join([version, *(f.lstrip("-") for f in extra)])
        versions.append(label)
        exes[label], flags[label] = exe, extra
    newest = exes[versions[-1]]
    model = run([newest, "pull", "irodori-tts-v5-mf"], capture_output=True, text=True).stdout.strip()
    voice = os.path.join(out, "v.voice.gguf")
    if not os.path.exists(voice):
        wav = os.path.join(out, "ref.wav")
        run([newest, "say", model, "--voice", "none", "--seed", "3", "--text", REFERENCE, "-o", wav, *options])
        run([newest, "voice", "--model", model, wav, voice])
    sentences = texts(w)
    with open(os.path.join(out, "env.txt"), "w") as f:
        f.write(f"boot: {subprocess.run(['uptime', '-s'], capture_output=True, text=True).stdout.strip()}\n")
        f.write(next((line for line in open("/proc/cpuinfo") if line.startswith("model name")), ""))
        f.write(f"options: {' '.join(options)}\nmodel: {model}\n")

    for r in range(rounds):
        for v in versions if r % 2 == 0 else list(reversed(versions)):
            name = os.path.join(out, f"{v}-{r}")
            if os.path.exists(name + ".jsonl") and os.path.getsize(name + ".jsonl") > 0:
                continue
            print(f"round {r + 1}: {v}", flush=True)
            with open(name + ".txt", "w") as f:
                run([sys.executable, os.path.join(BENCH, "timed.py"), name, "--", sys.executable, os.path.join(BENCH, "worker-bench.py"),
                     sentences, "--", exes[v], "worker", model, "--add-voice", f"v={voice}", *options, *flags[v]], stdout=f)

    print()
    for v in versions:
        runs = [json.loads(open(os.path.join(out, f"{v}-{r}.jsonl")).read().splitlines()[-1]) for r in range(rounds)]
        steal = [open(os.path.join(out, f"{v}-{r}.txt")).read().split("steal percent: ")[1].split()[0] for r in range(rounds)]
        stages = {s: round(statistics.median(x["stages"][s][0] for x in runs), 2) for s in runs[0].get("stages", {})}
        peak = [open(os.path.join(out, f"{v}-{r}.txt")).read().split("peak RSS MiB: ")[1].split()[0] for r in range(rounds)]
        print(json.dumps({"version": v, "rtfx": [x["rtfx"] for x in runs], "synthesis": [x["synthesis"] for x in runs],
                          "first_audio": [x.get("first") for x in runs], "load": [x["load"] for x in runs], "audio": runs[0]["audio"],
                          "peak": peak, "steal_percent": steal, "stages": stages}))


main()
