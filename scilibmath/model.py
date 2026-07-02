"""SciLibMath v2 inference model.

Architecture is identical to the training FamilyA module
(github.com/andkhalov/SciLibMath_v2, checkpoint ``e8c_low_va_cnxt``):

  * 4 text encoders — ModernBERT ``sci-rus-tiny3.5-zh`` (312d), mean pooling.
    ``lean``/``latex`` encoders have extended vocabularies (custom BPE tokens).
  * 1 visual encoder — 64x64 patches (stride 32) -> ConvNeXt-Pico (1-channel)
    -> AlignNet (Linear 512 -> GELU -> LayerNorm -> Dropout -> Linear 312 -> LayerNorm)
    -> ModernBERT over patch embeddings (inputs_embeds) -> masked mean pooling.
  * Per-modality projection heads: Linear(312, 256), NO L2 normalization.

Embeddings are UNNORMALIZED; the object centroid is the mean of unnormalized
embeddings, normalized afterwards (mean(normalize(x)) != normalize(mean(x))).

Module attribute names match the training code exactly, so the training
checkpoint's ``model`` state dict loads without key remapping.

The backbone architecture is instantiated from a bundled config
(assets/backbone/config.json) — no network access needed at load time.
"""

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from transformers import AutoConfig, AutoModel

from .constants import MODALITIES, TEXT_MODALITIES


class TextEncoder(nn.Module):
    """ModernBERT text encoder with mean pooling over non-padded tokens."""

    def __init__(self, backbone_config, vocab_size: int | None = None):
        super().__init__()
        # deepcopy: resize_token_embeddings mutates the config, which must not
        # leak into the other encoders sharing the same architecture config
        self.backbone = AutoModel.from_config(copy.deepcopy(backbone_config))
        if vocab_size is not None and vocab_size != self.backbone.config.vocab_size:
            self.backbone.resize_token_embeddings(vocab_size, mean_resizing=False)
        self.output_dim = self.backbone.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # input_ids, attention_mask: [B, L] -> pooled [B, 312]
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class VisualEncoder(nn.Module):
    """Patch-based visual encoder: patches -> CNN -> AlignNet -> ModernBERT -> pool."""

    def __init__(
        self,
        backbone_config,
        cnn_name: str = "convnext_pico.d1_in1k",
        patch_size: int = 64,
        patch_stride: int = 32,
        align_hidden_dim: int = 512,
        align_dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride

        self.cnn_backbone = timm.create_model(
            cnn_name, pretrained=False, num_classes=0, in_chans=1,
        )
        cnn_out_dim = self.cnn_backbone.num_features

        d_text = backbone_config.hidden_size
        self.align_net = nn.Sequential(
            nn.Linear(cnn_out_dim, align_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(align_hidden_dim),
            nn.Dropout(align_dropout),
            nn.Linear(align_hidden_dim, d_text),
            nn.LayerNorm(d_text),
        )
        self.transformer = AutoModel.from_config(copy.deepcopy(backbone_config))
        self.output_dim = d_text

    def extract_patches(
        self, img: torch.Tensor, widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, 1, H, W_padded] + widths [B] -> patches [B, K, 1, P, P], mask [B, K]."""
        B, C, H, W = img.shape
        P, S = self.patch_size, self.patch_stride
        K_max = max(1, (W - P) // S + 1)

        patches = img.new_zeros(B, K_max, C, P, P)
        mask = torch.zeros(B, K_max, dtype=torch.bool, device=img.device)
        for b in range(B):
            w_b = int(widths[b].item())
            k_b = max(1, (w_b - P) // S + 1)
            for k in range(min(k_b, K_max)):
                start = k * S
                if start + P <= W:
                    patches[b, k] = img[b, :, :H, start:start + P]
                    mask[b, k] = True
        return patches, mask

    def forward(
        self, img: torch.Tensor, widths: torch.Tensor, cnn_chunk_size: int = 512
    ) -> torch.Tensor:
        """[B, 1, 64, W] + widths [B] -> features [B, 312]."""
        B = img.size(0)
        patches, mask = self.extract_patches(img, widths)
        K = patches.size(1)

        flat = patches.view(B * K, 1, self.patch_size, self.patch_size)
        if flat.size(0) <= cnn_chunk_size:
            feats = self.cnn_backbone(flat)
        else:
            feats = torch.cat([
                self.cnn_backbone(flat[i:i + cnn_chunk_size])
                for i in range(0, flat.size(0), cnn_chunk_size)
            ], dim=0)
        patch_features = feats.view(B, K, -1)

        aligned = self.align_net(patch_features)  # [B, K, 312]

        attn_mask = mask.long()
        attn_mask[:, 0] = 1  # at least one token
        hidden = self.transformer(
            inputs_embeds=aligned, attention_mask=attn_mask
        ).last_hidden_state

        m = attn_mask.unsqueeze(-1).float()
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


class ProjectionHead(nn.Module):
    """Linear projection 312 -> 256, no normalization."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SciLibMathModel(nn.Module):
    """Inference-only multimodal encoder (training FamilyA minus loss modules)."""

    def __init__(self, config: dict, backbone_config):
        super().__init__()
        vocab_sizes = {
            "lean": config["lean_vocab_size"],
            "latex": config["latex_vocab_size"],
        }
        self.text_encoders = nn.ModuleDict({
            mod: TextEncoder(backbone_config, vocab_sizes.get(mod))
            for mod in TEXT_MODALITIES
        })
        self.visual_encoder = VisualEncoder(
            backbone_config,
            cnn_name=config["visual_backbone"],
            patch_size=config["visual_patch_size"],
            patch_stride=config["visual_patch_stride"],
            align_hidden_dim=config["align_hidden_dim"],
            align_dropout=config["align_dropout"],
        )
        d_text = self.text_encoders["en"].output_dim
        self.projections = nn.ModuleDict({
            mod: ProjectionHead(d_text, config["embedding_dim"])
            for mod in MODALITIES
        })
        self.embedding_dim = config["embedding_dim"]
        self.config = config

    @torch.no_grad()
    def encode_text(self, modality: str, input_ids, attention_mask) -> torch.Tensor:
        """-> [B, 256] UNNORMALIZED."""
        feats = self.text_encoders[modality](input_ids, attention_mask)
        return self.projections[modality](feats)

    @torch.no_grad()
    def encode_image(self, img, widths) -> torch.Tensor:
        """-> [B, 256] UNNORMALIZED."""
        feats = self.visual_encoder(img, widths)
        return self.projections["img"](feats)

    @staticmethod
    def centroid(embeddings: list[torch.Tensor]) -> torch.Tensor:
        """Mean of UNNORMALIZED per-modality embeddings [B, 256] -> [B, 256]."""
        return torch.stack(embeddings, dim=0).mean(dim=0)

    @classmethod
    def load(
        cls,
        weights_dir: str | Path,
        assets_dir: str | Path,
        device: str | torch.device = "cpu",
    ) -> "SciLibMathModel":
        """Build the model from bundled assets and load safetensors weights.

        Args:
            weights_dir: directory with model.safetensors + config.json
            assets_dir:  repo assets/ directory (backbone config, tokenizers)
        """
        import json
        from safetensors.torch import load_file

        weights_dir = Path(weights_dir)
        config = json.loads((weights_dir / "config.json").read_text())
        backbone_config = AutoConfig.from_pretrained(Path(assets_dir) / "backbone")

        model = cls(config, backbone_config)
        state = load_file(weights_dir / "model.safetensors", device="cpu")
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        return model
