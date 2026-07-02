"""FastAPI worker for SciLibMath v2 embeddings.

Endpoints:
  GET  /health        — liveness + model info
  GET  /info          — modalities, dim, version
  POST /embed         — mode 1: content + modality -> vector(s)
  POST /embed_object  — mode 2: {modality: content} -> vectors + centroid

Environment:
  SCILIBMATH_WEIGHTS  — weights dir (default: <repo>/weights/e8c_low_va_cnxt)
  SCILIBMATH_DEVICE   — cpu / cuda (default: auto)
  SCILIBMATH_PORT     — port for __main__ launch (default: 8102)

Image content is passed as a base64 string (data URI accepted).
"""

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .constants import MODALITIES
from .embedder import SciLibMathEmbedder, DEFAULT_WEIGHTS

app = FastAPI(title="SciLibMath v2 embedding worker", version="1.0")
embedder: SciLibMathEmbedder | None = None


@app.on_event("startup")
def _load_model():
    global embedder
    embedder = SciLibMathEmbedder(
        weights_dir=os.getenv("SCILIBMATH_WEIGHTS", DEFAULT_WEIGHTS),
        device=os.getenv("SCILIBMATH_DEVICE") or None,
    )


class EmbedRequest(BaseModel):
    content: str | list[str] = Field(..., description="Text, or base64 image for modality=img")
    modality: str = Field(..., description=f"One of {MODALITIES}")
    normalize: bool = True


class EmbedObjectRequest(BaseModel):
    inputs: dict[str, str] = Field(
        ..., description="{modality: content} — several modalities of one object"
    )
    normalize: bool = True


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": embedder.version,
        "device": str(embedder.device),
        "embedding_dim": embedder.embedding_dim,
    }


@app.get("/info")
def info():
    return {
        "model": embedder.version,
        "modalities": MODALITIES,
        "embedding_dim": embedder.embedding_dim,
        "modes": ["embed (content + modality -> vector)",
                  "embed_object (multi-modality -> vectors + centroid)"],
    }


@app.post("/embed")
def embed(req: EmbedRequest):
    if req.modality not in MODALITIES:
        raise HTTPException(400, f"Unknown modality '{req.modality}', expected one of {MODALITIES}")
    try:
        result = embedder.embed(req.content, req.modality, normalize=req.normalize)
    except Exception as e:  # noqa: BLE001 — surface preprocessing errors as 400
        raise HTTPException(400, f"Embedding failed: {e}") from e
    key = "vector" if not isinstance(req.content, list) else "vectors"
    return {key: result, "modality": req.modality, "model": embedder.version}


@app.post("/embed_object")
def embed_object(req: EmbedObjectRequest):
    unknown = set(req.inputs) - set(MODALITIES)
    if unknown:
        raise HTTPException(400, f"Unknown modalities {sorted(unknown)}, expected subset of {MODALITIES}")
    if not req.inputs:
        raise HTTPException(400, "inputs must contain at least one modality")
    try:
        result = embedder.embed_object(req.inputs, normalize=req.normalize)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Embedding failed: {e}") from e
    result["model"] = embedder.version
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("SCILIBMATH_PORT", "8102")))
