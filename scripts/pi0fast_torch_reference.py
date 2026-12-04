#!/usr/bin/env python3
"""PyTorch-eager reference for π0-FAST, used to check the MUSA port.

The LeRobot checkpoint is plain PaliGemma (SigLIP so400m + Gemma-2B), so this
loads it into `transformers`' PaliGemma and then runs the FAST recipe the port
implements:

1. SigLIP per view, then the projector; the patch embedding is FP32, the
   encoder and projector BF16, as PaliGemma's own reference does;
2. prompt embeddings scaled by `bf16(sqrt(2048))`, image embeddings unscaled;
3. prefix = concatenated image rows then prompt rows, bidirectional attention;
4. greedy decode: last row -> the port's action-token column window
   (`[vocab - 128 - 2048, vocab - 128)` plus the extra stop/pad ids) -> argmax ->
   remapped global id, appended with the same scale until `--steps`.

The observation matches `crates/apxinf-model/tests/pi0fast_musa.rs`: the caller
supplies two views. The checkpoint declares three, one of them an empty camera,
and both LeRobot and the port drop it from the prefix rather than embedding a
zero image, so the prefix is `2 * 256` image rows plus the prompt. The token ids
this script prints are checked into the device test.

Usage: `python scripts/pi0fast_torch_reference.py [--steps N] [--out FILE]`
Needs torch (a MUSA build works on M1000), transformers and safetensors.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from safetensors.torch import load_file
from transformers import (
    GemmaConfig,
    PaliGemmaConfig,
    PaliGemmaForConditionalGeneration,
    SiglipVisionConfig,
)

VIEWS, IMAGE_SIZE = 2, 224
PROMPT_IDS = [2, 3, 4, 5]
VOCAB_SIZE, SKIP_TOKENS, ACTION_VOCAB = 257152, 128, 2048
EXTRA_TOKENS = [1, 4022, 235248, 235292, 235371]
HIDDEN = 2048
EMBED_SCALE = 45.25  # bf16(sqrt(2048)), the value the port's lookup folds in


def load_reference_model(checkpoint: str, device: str, attn: str = "eager"):
    text = GemmaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN,
        intermediate_size=16384,
        num_hidden_layers=18,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=256,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        hidden_activation="gelu_pytorch_tanh",
        tie_word_embeddings=True,
    )
    vision = SiglipVisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        image_size=IMAGE_SIZE,
        patch_size=14,
        vision_use_head=False,
    )
    config = PaliGemmaConfig(vision_config=vision.to_dict(), text_config=text.to_dict())
    state = load_file(checkpoint)
    renamed = {
        key.removeprefix("model.paligemma_with_expert.paligemma."): value
        for key, value in state.items()
    }
    del state
    model = PaliGemmaForConditionalGeneration(config)
    # Attention math is chosen per forward; eager is the explicit, portable
    # path (FP32 softmax over the full matrix) and the one "PyTorch eager"
    # means here. `sdpa` stays selectable for comparison. PaliGemma builds its
    # sub-models from *copies* of the sub-configs, so the switch has to go on
    # the config objects the layers actually hold.
    model.model.language_model.config._attn_implementation = attn
    model.vision_tower.vision_model.config._attn_implementation = attn
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    del renamed
    # The language embedding is tied to the LM head, so the checkpoint only
    # carries the head's copy.
    assert missing == ["model.language_model.embed_tokens.weight"], missing
    assert not unexpected, unexpected
    model.model.language_model.embed_tokens.weight = model.lm_head.weight
    # PaliGemma keeps the SigLIP patch projection in FP32 while the rest of the
    # stack is BF16, and the port uploads those three checkpoint tensors as they
    # are (`bf16_weights.rs::f32_to_device`). Holding the FP32 originals aside
    # before the BF16 cast is what keeps this reference on the checkpoint's own
    # values; casting first and widening back would run a rounded weight.
    embeddings = model.vision_tower.vision_model.embeddings
    fp32_patch = {
        "weight": embeddings.patch_embedding.weight.detach().clone(),
        "bias": embeddings.patch_embedding.bias.detach().clone(),
        "position": embeddings.position_embedding.weight.detach().clone(),
    }
    model = model.to(torch.bfloat16).to(device).eval()
    fp32_patch = {name: value.to(device) for name, value in fp32_patch.items()}
    return model, fp32_patch


def deterministic_pixels(image: str) -> np.ndarray:
    """The Rust device test's NHWC bytes in `[-1, 1]`."""
    size = VIEWS * IMAGE_SIZE * IMAGE_SIZE * 3
    if image == "const":
        real = np.full(size, 128, np.uint8)
    else:
        index = np.arange(size, dtype=np.uint64)
        real = ((index * 37 + (index >> 5) * 11) % 256).astype(np.uint8)
    normalized = (real.astype(np.float32) / 255.0) * 2.0 - 1.0
    return normalized.reshape(VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3)


def prompt_ids(name: str) -> list[int]:
    if name == "smoke":
        return [2] + [235248] * 38 + [2]
    return PROMPT_IDS


def action_window_head(model) -> torch.Tensor:
    start = VOCAB_SIZE - SKIP_TOKENS - ACTION_VOCAB
    columns = list(range(start, start + ACTION_VOCAB)) + EXTRA_TOKENS
    return model.lm_head.weight[torch.tensor(columns, device=model.device)]


def vision_features(model, pixels: torch.Tensor, fp32_patch) -> torch.Tensor:
    """SigLIP + projector, with PaliGemma's FP32 patch embedding.

    `pixels` is FP32 NCHW `[VIEWS, 3, 224, 224]` in `[-1, 1]`. `fp32_patch` holds
    the checkpoint's own FP32 patch weight, bias and position embedding -- not
    the BF16 copies the rest of the model runs on -- so the projection (and only
    its output) is the split the port implements; the encoder and the projector
    then run on the checkpoint's BF16 weights.
    """
    vision = model.vision_tower.vision_model
    conv = vision.embeddings.patch_embedding
    projected = torch.nn.functional.conv2d(
        pixels, fp32_patch["weight"], fp32_patch["bias"], stride=conv.stride
    )
    hidden = projected.flatten(2).transpose(1, 2)
    hidden = hidden + fp32_patch["position"].unsqueeze(0)
    hidden = hidden.to(torch.bfloat16)
    hidden = vision.encoder(hidden).last_hidden_state
    hidden = vision.post_layernorm(hidden)
    return model.multi_modal_projector(hidden.reshape(-1, hidden.shape[-1]))


def prefix_mask(prefix_len: int, total: int, device: str, dtype) -> torch.Tensor:
    """Prefix rows see the whole prefix; generated rows see up to themselves."""
    query = torch.arange(total, device=device)[:, None]
    key = torch.arange(total, device=device)[None, :]
    allowed = ((query < prefix_len) & (key < prefix_len)) | ((query >= prefix_len) & (key <= query))
    mask = torch.zeros(total, total, dtype=dtype, device=device)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def run_reference(
    model, steps: int, image: str, prompt: list[int], fp32_patch, trace_from: int | None = None
) -> list[int]:
    pixels = torch.from_numpy(deterministic_pixels(image)).to(model.device)
    images = vision_features(model, pixels.permute(0, 3, 1, 2), fp32_patch)

    scale = torch.tensor(EMBED_SCALE, dtype=torch.bfloat16, device=model.device)
    ids = torch.tensor(prompt, device=model.device)
    language = model.model.language_model.embed_tokens(ids) * scale
    prefix = torch.cat([images, language], 0).unsqueeze(0)
    prompt_len = prefix.shape[1]

    head = action_window_head(model)
    columns = list(range(VOCAB_SIZE - SKIP_TOKENS - ACTION_VOCAB, VOCAB_SIZE - SKIP_TOKENS)) + EXTRA_TOKENS
    embed = model.model.language_model.embed_tokens
    tokens: list[int] = []
    for step in range(steps):
        total = prefix.shape[1]
        mask = prefix_mask(prompt_len, total, str(model.device), torch.bfloat16)
        position_ids = torch.arange(total, device=model.device).unsqueeze(0)
        position_embeddings = model.model.language_model.rotary_emb(prefix, position_ids)
        hidden = prefix
        for layer in model.model.language_model.layers:
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False,
            )[0]
        hidden = model.model.language_model.norm(hidden)
        logits = hidden[:, -1] @ head.t()
        # The upstream rule, `torch.argmax`: the first maximum wins a tie. The
        # port keeps the higher index (the CUDA kernel's rule), so a reference
        # tie would be a known difference; `--trace-from` prints the top two so
        # a fork can be told apart from a rounding-scale near-tie.
        token = columns[int(torch.argmax(logits[0]))]
        if trace_from is not None and step >= trace_from:
            top = torch.topk(logits[0], 2)
            pad = columns.index(1)
            print(
                f"step {step}: {columns[int(top.indices[0])]} {float(top.values[0]):.6f}  "
                f"{columns[int(top.indices[1])]} {float(top.values[1]):.6f}  "
                f"gap {float(top.values[0] - top.values[1]):.6f}  "
                f"pad {float(logits[0][pad]):.6f}",
                flush=True,
            )
        tokens.append(token)
        if step + 1 == steps:
            break
        next_row = (embed(torch.tensor([token], device=model.device)) * scale).unsqueeze(0)
        prefix = torch.cat([prefix, next_row], 1)
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.environ.get("APXINF_PI0FAST_CKPT"))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--image", choices=["pattern", "const"], default="pattern")
    parser.add_argument("--prompt", choices=["test", "smoke"], default="test")
    parser.add_argument("--device", default="musa")
    parser.add_argument("--attn", choices=["eager", "sdpa"], default="eager")
    parser.add_argument("--out", default="pi0fast_torch_reference.json")
    parser.add_argument(
        "--trace-from",
        type=int,
        default=None,
        help="print the top two logits from this step on",
    )
    args = parser.parse_args()
    if not args.checkpoint:
        parser.error("pass --checkpoint or set APXINF_PI0FAST_CKPT")

    model, fp32_patch = load_reference_model(args.checkpoint, args.device, args.attn)
    tokens = run_reference(
        model,
        args.steps,
        args.image,
        prompt_ids(args.prompt),
        fp32_patch,
        trace_from=args.trace_from,
    )
    document = {
        "source": "transformers PaliGemma eager, FP32 patch embed + BF16 encoder, MUSA",
        "steps": args.steps,
        "input": {
            "views": VIEWS,
            "image_size": IMAGE_SIZE,
            "image": args.image,
            "prompt": args.prompt,
            "attention": args.attn,
            "token_ids": prompt_ids(args.prompt),
        },
        "tokens": tokens,
    }
    with open(args.out, "w") as handle:
        json.dump(document, handle, indent=1)
    print(json.dumps(tokens))


if __name__ == "__main__":
    main()
