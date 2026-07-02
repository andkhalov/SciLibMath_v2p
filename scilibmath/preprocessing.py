"""Input preprocessing: tokenization (text modalities) and image transforms.

Matches the training pipeline exactly:
  * text: per-modality HF tokenizer, max_length=128, padding to batch max
  * image: grayscale, height 64 px (resized keeping aspect ratio),
    Normalize(mean=0.449, std=0.226), variable width + widths tensor
"""

import base64
import io
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoTokenizer

from .constants import TEXT_MODALITIES

IMAGE_HEIGHT = 64
IMAGE_MAX_WIDTH = 2048  # safety cap: 2048 px = 63 patches
IMAGE_NORM_MEAN = 0.449
IMAGE_NORM_STD = 0.226
MAX_LENGTH = 128

_TOKENIZER_DIRS = {
    "en": "tokenizer_base",
    "ru": "tokenizer_base",
    "lean": "tokenizer_lean",
    "latex": "tokenizer_latex",
}


def load_tokenizers(assets_dir: str | Path) -> dict:
    """Load per-modality tokenizers from bundled assets (no network access)."""
    assets_dir = Path(assets_dir)
    cache: dict[str, AutoTokenizer] = {}
    tokenizers = {}
    for mod in TEXT_MODALITIES:
        subdir = _TOKENIZER_DIRS[mod]
        if subdir not in cache:
            cache[subdir] = AutoTokenizer.from_pretrained(str(assets_dir / subdir))
        tokenizers[mod] = cache[subdir]
    return tokenizers


def prepare_texts(
    texts: list[str], tokenizer, max_length: int = MAX_LENGTH
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize a list of strings -> (input_ids, attention_mask), each [B, L]."""
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def decode_image(content) -> Image.Image:
    """Accept PIL.Image, raw bytes, or a base64 string (data URI allowed)."""
    if isinstance(content, Image.Image):
        return content
    if isinstance(content, str):
        if content.startswith("data:"):
            content = content.split(",", 1)[1]
        content = base64.b64decode(content)
    if isinstance(content, (bytes, bytearray)):
        return Image.open(io.BytesIO(content))
    raise TypeError(f"Unsupported image content type: {type(content)}")


def prepare_images(images: list) -> tuple[torch.Tensor, torch.Tensor]:
    """Preprocess images -> (batch [B, 1, 64, W_max], widths [B]).

    Any input size is accepted: converted to grayscale and resized to
    height 64 keeping aspect ratio (training images are 64 px renders).
    """
    tensors = []
    for content in images:
        img = decode_image(content).convert("L")
        w, h = img.size
        if h != IMAGE_HEIGHT:
            w = max(1, round(w * IMAGE_HEIGHT / h))
            img = img.resize((w, IMAGE_HEIGHT), Image.LANCZOS)
        if w > IMAGE_MAX_WIDTH:
            img = img.crop((0, 0, IMAGE_MAX_WIDTH, IMAGE_HEIGHT))
            w = IMAGE_MAX_WIDTH
        # patch extractor needs width >= patch_size (64): pad narrow images
        if w < IMAGE_HEIGHT:
            padded = Image.new("L", (IMAGE_HEIGHT, IMAGE_HEIGHT), color=255)
            padded.paste(img, (0, 0))
            img = padded

        t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        t = t.view(1, IMAGE_HEIGHT, img.size[0]).float() / 255.0
        t = (t - IMAGE_NORM_MEAN) / IMAGE_NORM_STD
        tensors.append(t)

    widths = torch.tensor([t.shape[-1] for t in tensors])
    max_w = int(widths.max().item())
    batch = torch.zeros(len(tensors), 1, IMAGE_HEIGHT, max_w)
    for i, t in enumerate(tensors):
        batch[i, :, :, : t.shape[-1]] = t
    return batch, widths
