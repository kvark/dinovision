#!/usr/bin/env python3
"""Dump a DINOv3 reference forward pass for `cargo run --example verify`.

Writes three files into the output directory:

  pixel_values.bin   f32 [3, S, S]      the preprocessed input tensor
  features.bin       f32 [tokens, 384]  expected last_hidden_state
  model.safetensors                     weights, in the graph's naming

Dumping the *preprocessed* pixel tensor rather than an image is deliberate:
it keeps resize and normalization differences out of the comparison, so a
mismatch in `verify` is a mismatch in the graph, not in the resampling
filter.

Saving the state dict here rather than downloading it in Rust also means
`verify` needs no Hub access and no license acceptance at run time.

    pip install torch transformers safetensors pillow numpy
    huggingface-cli login          # facebook/... is license-gated
    python tools/dump_reference.py --out ref/

The weights are gated. Either accept the DINOv3 license on the model page
and log in, or pass an ungated mirror with --model.
"""

import argparse
import pathlib

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModel

DEFAULT_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_input(size: int, image: str | None) -> np.ndarray:
    """Return a normalized f32 CHW tensor."""
    if image is not None:
        from PIL import Image

        rgb = Image.open(image).convert("RGB").resize((size, size), Image.BILINEAR)
        hwc = np.asarray(rgb, dtype=np.float32) / 255.0
    else:
        # A smooth, deterministic pattern. Smooth matters: white noise makes
        # every patch statistically identical, which would hide a bug in the
        # patch ordering or in the position encoding.
        ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
        u, v = xs / size, ys / size
        hwc = np.stack(
            [
                0.5 + 0.5 * np.sin(6.0 * u + 2.0 * v),
                0.5 + 0.5 * np.sin(4.0 * v - 3.0 * u * v),
                0.5 + 0.5 * np.cos(5.0 * u * v + u),
            ],
            axis=-1,
        ).astype(np.float32)

    chw = ((hwc - IMAGE_MEAN) / IMAGE_STD).transpose(2, 0, 1)
    return np.ascontiguousarray(chw, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ref", type=pathlib.Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--image", default=None, help="optional real photo instead of a test pattern")
    args = ap.parse_args()

    if args.size % 16:
        raise SystemExit(f"--size {args.size} is not a multiple of the patch size (16)")

    args.out.mkdir(parents=True, exist_ok=True)

    model = AutoModel.from_pretrained(args.model, dtype=torch.float32).eval()
    cfg = model.config
    print(
        f"{args.model}: {cfg.num_hidden_layers} layers, hidden {cfg.hidden_size}, "
        f"{cfg.num_register_tokens} register tokens, gated_mlp={cfg.use_gated_mlp}"
    )
    if cfg.use_gated_mlp:
        raise SystemExit("the Rust graph implements the plain MLP only (ViT-S/B)")

    chw = build_input(args.size, args.image)
    with torch.no_grad():
        out = model(pixel_values=torch.from_numpy(chw)[None])
    features = out.last_hidden_state[0].numpy().astype(np.float32)

    grid = args.size // cfg.patch_size
    expected_tokens = 1 + cfg.num_register_tokens + grid * grid
    assert features.shape == (expected_tokens, cfg.hidden_size), features.shape

    (args.out / "pixel_values.bin").write_bytes(chw.tobytes())
    (args.out / "features.bin").write_bytes(np.ascontiguousarray(features).tobytes())

    # `save_file` rejects shared storage, which `state_dict()` can contain.
    state = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    save_file(state, str(args.out / "model.safetensors"))

    print(f"wrote {args.out}/ — {args.size}x{args.size}, {grid}x{grid} grid, {expected_tokens} tokens")
    print(f"features: mean {features.mean():+.4f}  std {features.std():.4f}")
    print(f"\nnow run:  cargo run --release --example verify -- {args.out}")


if __name__ == "__main__":
    main()
