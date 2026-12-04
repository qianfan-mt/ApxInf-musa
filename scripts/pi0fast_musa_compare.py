#!/usr/bin/env python3
"""Compare the MUSA π0-FAST runtime against the PyTorch-eager reference tokens.

The reference JSON comes from `scripts/pi0fast_torch_reference.py`; this builds
the same observation (the two views the caller supplies, NHWC) and runs
`infer_action_tokens_rgb`, then compares the prefix of the decoded stream token
by token. It needs the `apxinf_py` wheel on the machine that owns the M1000.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

import apxinf_py


def build_rgb(views: int, image_size: int, image: str) -> np.ndarray:
    size = views * image_size * image_size * 3
    if image == "const":
        return np.full(size, 128, np.uint8).reshape(views, image_size, image_size, 3)
    index = np.arange(size, dtype=np.uint64)
    return (((index * 37 + (index >> 5) * 11) % 256).astype(np.uint8)).reshape(
        views, image_size, image_size, 3
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--device", default="musa:0")
    # The port caches KV while the reference recomputes the prefix; after ~140
    # steps of a degenerate pad loop the two BF16 reduction orders decide a
    # near-tied argmax, so the two streams fork there. Compare well before that
    # and still report where the fork lands.
    parser.add_argument("--compare-tokens", type=int, default=128)
    args = parser.parse_args()

    with open(args.reference) as handle:
        reference = json.load(handle)
    expected = reference["tokens"]
    document = reference["input"]

    started = time.time()
    model = apxinf_py.ModelRunner.load("pi0_fast-cuda", args.checkpoint, device=args.device)
    print(f"load {time.time() - started:.1f}s views={model.num_views} image={model.image_size}", flush=True)

    rgb = build_rgb(model.num_views, model.image_size, document["image"])
    ids = np.asarray(document["token_ids"], np.uint32)
    started = time.time()
    decoded = np.asarray(model.infer_action_tokens_rgb(rgb, "nhwc", ids, stop_token=None))
    print(f"infer {time.time() - started:.1f}s n={decoded.size}", flush=True)

    steps = min(len(expected), decoded.size)
    compared = min(steps, args.compare_tokens)
    actual = decoded[:steps].tolist()
    print("reference:", expected[:compared])
    print("musa     :", actual[:compared])
    fork = next((index for index in range(steps) if expected[index] != actual[index]), None)
    print(f"first divergence: step {fork}" if fork is not None else "no divergence")
    mismatches = [
        (index, want, got)
        for index, (want, got) in enumerate(zip(expected[:compared], actual[:compared]))
        if want != got
    ]
    if mismatches or decoded.size < compared:
        print(f"MISMATCH: {len(mismatches)} of {compared} steps differ, decoded {decoded.size} tokens")
        for index, want, got in mismatches[:16]:
            print(f"  step {index}: reference {want}, musa {got}")
        return 1
    print(f"MATCH: {compared} of {compared} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
