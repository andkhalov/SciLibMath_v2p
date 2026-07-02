"""One-time conversion: training checkpoint -> production weights.

Strips optimizer/scheduler state (1.28 GB -> ~0.45 GB) and writes:
  <out>/model.safetensors — model weights only
  <out>/config.json       — architecture + preprocessing parameters

Usage:
  python scripts/convert_checkpoint.py \
      --checkpoint /path/to/best_model.pt \
      --out weights/e8c_low_va_cnxt
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="weights/e8c_low_va_cnxt")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    train_cfg = ckpt.get("config", {})
    model_cfg = train_cfg.get("model", {})

    # Vocab sizes are read from the actual embedding shapes (source of truth)
    lean_vocab = state["text_encoders.lean.backbone.embeddings.tok_embeddings.weight"].shape[0]
    latex_vocab = state["text_encoders.latex.backbone.embeddings.tok_embeddings.weight"].shape[0]

    config = {
        "model_version": train_cfg.get("experiment", "e8c_low_va_cnxt"),
        "embedding_dim": model_cfg.get("embedding_dim", 256),
        "text_backbone": model_cfg.get("text_backbone", "mlsa-iai-msu-lab/sci-rus-tiny3.5-zh"),
        "visual_backbone": model_cfg.get("visual_backbone", "convnext_pico.d1_in1k"),
        "visual_patch_size": model_cfg.get("visual_patch_size", 64),
        "visual_patch_stride": model_cfg.get("visual_patch_stride", 32),
        "align_hidden_dim": model_cfg.get("align_hidden_dim", 512),
        "align_dropout": model_cfg.get("align_dropout", 0.1),
        "lean_vocab_size": lean_vocab,
        "latex_vocab_size": latex_vocab,
        "max_length": train_cfg.get("data", {}).get("max_length", 128),
        "training": {
            "epoch": ckpt.get("epoch"),
            "global_step": ckpt.get("global_step"),
            "best_metric_cm_at_1": ckpt.get("best_metric"),
        },
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    size_gb = (out / "model.safetensors").stat().st_size / 1e9
    print(f"Saved {out}/model.safetensors ({size_gb:.2f} GB), config.json")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
