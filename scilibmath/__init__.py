"""SciLibMath v2 — production inference for the e8c_low_va_cnxt multimodal encoder."""

from .constants import MODALITIES, TEXT_MODALITIES, MODEL_VERSION, EMBEDDING_DIM
from .embedder import SciLibMathEmbedder

__all__ = [
    "MODALITIES",
    "TEXT_MODALITIES",
    "MODEL_VERSION",
    "EMBEDDING_DIM",
    "SciLibMathEmbedder",
]
