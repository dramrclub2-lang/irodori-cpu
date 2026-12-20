"""Make references for fast-decoder-check using Irodori-TTS and speech.cpp's v5 dumps.

Use Aratako/Irodori-TTS at 883a3ae070f29bee939586025c37f7f68f4d9bd7 and the checkpoint
Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder at 07a777cadedefe89c69a542abf3299b9f90e98c0.

    PYTHONPATH=Irodori-TTS/irodori_tts python3 tests/fast-decoder-dump.py weights.pth OUT DUMP_DIR...
    build/fast-decoder-check "$(build/irodori-cpu pull fast-24k)" OUT/pdd4-noref-short ...
"""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from lfm_decoder import LFMDecoder


checkpoint, output = map(Path, sys.argv[1:3])
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != "32a47bc08975f17a62d1b706f55b1d1971d0cd8df23670a16d12c76c07bce032":
    sys.exit("This is not the pinned fast decoder checkpoint")
payload = torch.load(checkpoint, map_location="cpu", weights_only=True)["decoder"]
decoder = LFMDecoder(**payload["config"]).eval()
decoder.load_state_dict(payload["state_dict"])
output.mkdir(parents=True, exist_ok=True)
with torch.inference_mode():
    for dump in map(Path, sys.argv[3:]):
        path = dump / "decode_latent.npy"
        latent = np.load(path) if path.exists() else np.load(dump / "dit_x.npy")[-1]
        latent = latent.reshape(-1, 32).copy()
        samples = decoder(torch.from_numpy(latent.T)[None])[0, 0]
        np.save(output / (dump.name + ".npy"), latent)
        np.save(output / (dump.name + "-audio.npy"), samples.numpy())
