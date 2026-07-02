"""High-level embedding API.

Two modes:
  1. ``embed(content, modality)``          -> one vector per input
  2. ``embed_object({modality: content})`` -> per-modality vectors + centroid

The centroid is computed from UNNORMALIZED embeddings and then normalized,
exactly as in training (mean(normalize(x)) != normalize(mean(x))).
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from .constants import MODALITIES, TEXT_MODALITIES
from .model import SciLibMathModel
from .preprocessing import load_tokenizers, prepare_texts, prepare_images

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "weights" / "e8c_low_va_cnxt"
DEFAULT_ASSETS = REPO_ROOT / "assets"


class SciLibMathEmbedder:
    """Loads the model once and serves both embedding modes."""

    def __init__(
        self,
        weights_dir: str | Path = DEFAULT_WEIGHTS,
        assets_dir: str | Path = DEFAULT_ASSETS,
        device: str | None = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = SciLibMathModel.load(weights_dir, assets_dir, self.device)
        self.tokenizers = load_tokenizers(assets_dir)
        self.embedding_dim = self.model.embedding_dim
        self.version = self.model.config.get("model_version", "unknown")

    @torch.no_grad()
    def _encode_batch(self, contents: list, modality: str) -> torch.Tensor:
        """-> [B, 256] UNNORMALIZED, on CPU."""
        if modality not in MODALITIES:
            raise ValueError(f"Unknown modality '{modality}', expected one of {MODALITIES}")
        if modality in TEXT_MODALITIES:
            ids, mask = prepare_texts(contents, self.tokenizers[modality])
            emb = self.model.encode_text(
                modality, ids.to(self.device), mask.to(self.device)
            )
        else:  # img
            batch, widths = prepare_images(contents)
            emb = self.model.encode_image(batch.to(self.device), widths.to(self.device))
        return emb.cpu()

    def embed(self, content, modality: str, normalize: bool = True) -> list:
        """Mode 1: content + modality flag -> vector(s).

        Args:
            content: a single item or a list of items.
                Text modalities (en/ru/lean/latex): str.
                Image modality (img): PIL.Image, raw bytes, or base64 string.
            modality: one of en / ru / lean / latex / img
            normalize: L2-normalize output (default True, ready for cosine)
        Returns:
            [256] for a single input, [[256], ...] for a list.
        """
        single = not isinstance(content, list)
        contents = [content] if single else content
        emb = self._encode_batch(contents, modality)
        if normalize:
            emb = F.normalize(emb, dim=-1)
        vectors = emb.tolist()
        return vectors[0] if single else vectors

    def embed_object(self, inputs: dict, normalize: bool = True) -> dict:
        """Mode 2: several modalities of one object -> vectors + centroid.

        Args:
            inputs: {modality: content}, 1..5 modalities of the same object
            normalize: L2-normalize the returned vectors and centroid
        Returns:
            {"vectors": {modality: [256]}, "centroid": [256]}
        """
        if not inputs:
            raise ValueError("inputs must contain at least one modality")
        raw = {}
        for mod, content in inputs.items():
            raw[mod] = self._encode_batch([content], mod)[0]  # [256] unnormalized

        centroid = torch.stack(list(raw.values()), dim=0).mean(dim=0)
        if normalize:
            raw = {m: F.normalize(v, dim=-1) for m, v in raw.items()}
            centroid = F.normalize(centroid, dim=-1)
        return {
            "vectors": {m: v.tolist() for m, v in raw.items()},
            "centroid": centroid.tolist(),
        }
