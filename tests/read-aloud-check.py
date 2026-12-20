"""Run python3 tests/read-aloud-check.py BINARY [PREVIOUS] with MF installed.
Downloads the 37 MB decoder once into a temporary model folder.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

script = Path(__file__).resolve().parents[1] / "skills/irodori-cpu/scripts/read-aloud.py"
binary = Path(sys.argv[1]).resolve()
model = subprocess.check_output([binary, "pull", "irodori-tts-v5-mf"], text=True).strip()
text = "明日は晴れるそうです。"


def read(exe, *options, flags=(), offline=False):
    cmd = [sys.executable, "-B", script, "-", out, "--bin", exe, "--model", model, *options, "--", "--seed", "1", *flags]
    env = dict(os.environ, SPEECH_MODEL_DIR=str(cache))
    if offline:
        env["PATH"] = str(root)  # curl cannot run
    if out.exists():
        out.unlink()
    result = subprocess.run(cmd, env=env, input=text, text=True, stdout=subprocess.PIPE, check=True)
    with wave.open(str(out), "rb") as f:
        assert f.getframerate() == 48000 and f.getnframes() > 0
        assert round(f.getnframes() / f.getframerate(), 1) == json.loads(result.stdout)["seconds"]
        return f.readframes(f.getnframes())


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    cache, out = root / "models", root / "out.wav"
    original = read(binary, "--original", offline=True)
    if len(sys.argv) == 3:
        previous = Path(sys.argv[2]).resolve()
        assert read(previous, offline=True) == read(previous, "--original", offline=True)
    assert read(binary, offline=True) == original
    fast = read(binary)
    assert fast != original and len(fast) == len(original)
    assert read(binary, offline=True) == fast
    assert read(binary, flags=["--codec-decoder=original"], offline=True) == original
    assert read(binary, flags=["--codec-decoder", "fast-24k"], offline=True) == fast
    assert read(binary, "--original", offline=True) == original
    print("read-aloud chose the same audio as the explicit decoders, including offline and on first use")
