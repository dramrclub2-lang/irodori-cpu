"""Compare one short synthesis with the plain kernels, keeping the model, text and seed fixed.

    python3 bench/say-snr.py build/irodori-cpu MODEL PRECISION SET [SET ...]

The models round intermediate results, so a different order of sums can change the waveform.
Use kernels-check for the numerical bounds on each operation.
"""
import argparse
import array
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave


def say(args, kernels, path):
    subprocess.run([args.command, "say", args.model, "--precision", args.precision, "--text", "はい。",
                    "--seed", "3", "--voice", "none", "-o", str(path)],
                   env=dict(os.environ, IRODORI_KERNELS=kernels), check=True)
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("expected mono 16-bit PCM")
        samples = array.array("h", wav.readframes(wav.getnframes()))
        if sys.byteorder != "little":
            samples.byteswap()
        if not any(samples):
            raise ValueError(f"{kernels} produced no audible samples")
        return wav.getframerate(), samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command")
    parser.add_argument("model")
    parser.add_argument("precision")
    parser.add_argument("sets", nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "say.wav"
        rate, ref = say(args, "plain", path)
        signal = sum(s * s for s in ref)
        for kernels in args.sets:
            hz, got = say(args, kernels, path)
            if hz != rate or len(got) != len(ref):
                raise ValueError(f"{kernels} produced {len(got)} samples at {hz} Hz, plain {len(ref)} at {rate} Hz")
            noise = sum((a - b) ** 2 for a, b in zip(ref, got))
            snr = "equal" if not noise else f"{10 * math.log10(signal / noise):.2f} dB"
            print(f"{kernels} {args.precision} vs plain, {len(ref)} samples at {rate} Hz, {snr}")


if __name__ == "__main__":
    main()
