# SciLibMath v2 — Production Embedding Worker

Production inference for the **e8c_low_va_cnxt** multimodal encoder of mathematical
objects (best model from [SciLibMath_v2](https://github.com/andkhalov/SciLibMath_v2),
cm@1 = 0.707 on 972K Mathlib objects).

Five modalities are embedded into a shared 256-dimensional space:

| Modality | Input | Example |
|----------|-------|---------|
| `en` | English statement | "Every natural number greater than 1 has a prime divisor" |
| `ru` | Russian statement | "Каждое натуральное число больше 1 имеет простой делитель" |
| `lean` | Lean 4 formal statement | `theorem Nat.exists_prime_and_dvd ...` |
| `latex` | LaTeX notation | `$\forall n > 1, \exists p \text{ prime}, p \mid n$` |
| `img` | Rendered formula image (base64 PNG) | 64 px height render |

**Two modes:**

1. **`/embed`** — content + modality flag → one 256-d vector
2. **`/embed_object`** — several modalities of one object → per-modality vectors + **centroid**
   (the object-level anchor vector used for retrieval)

## Quick start (one line)

```bash
git clone https://github.com/andkhalov/SciLibMath_v2p.git && cd SciLibMath_v2p && ./deploy.sh
```

`deploy.sh` downloads the weights (~470 MB) from S3, builds the Docker image (CPU
inference), starts the worker on port **8102** and waits for the health check.

Requirements: `docker` (compose v2), `python3`, `curl`. No GPU needed.

### Without Docker

```bash
pip install -r requirements.txt
python scripts/download_weights.py
uvicorn scilibmath.server:app --host 0.0.0.0 --port 8102
```

GPU is used automatically when available (`SCILIBMATH_DEVICE=cuda` to force).

### Jupyter notebooks

- [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) — click through the
  cells → get embeddings. Quick alternative to the worker deployment: no docker,
  no server, model runs in the notebook.
- [`notebooks/deploy_and_test.ipynb`](notebooks/deploy_and_test.ipynb) — full
  walkthrough: installs dependencies, downloads weights, embeds examples in both
  modes and launches the HTTP worker right from the notebook.

## API

### `GET /health`

```json
{"status": "ok", "model": "e8c_low_va_cnxt", "device": "cpu", "embedding_dim": 256}
```

### `POST /embed` — mode 1: content + modality → vector

```bash
curl -X POST http://localhost:8102/embed -H 'Content-Type: application/json' -d '{
  "content": "Every natural number greater than 1 has a prime divisor",
  "modality": "en"
}'
# -> {"vector": [0.033, -0.041, ...], "modality": "en", "model": "e8c_low_va_cnxt"}
```

`content` may also be a **list of strings** (batch) → `"vectors": [[...], ...]`.
For `modality: "img"` pass the image as a base64 string (data URI accepted).
`"normalize": false` returns raw unnormalized embeddings.

### `POST /embed_object` — mode 2: multi-modality → vectors + centroid

```bash
curl -X POST http://localhost:8102/embed_object -H 'Content-Type: application/json' -d '{
  "inputs": {
    "en":   "Every natural number greater than 1 has a prime divisor",
    "ru":   "Каждое натуральное число больше 1 имеет простой делитель",
    "lean": "theorem exists_prime_and_dvd {n : ℕ} (hn : n ≠ 1) : ∃ p, p.Prime ∧ p ∣ n"
  }
}'
# -> {"vectors": {"en": [...], "ru": [...], "lean": [...]}, "centroid": [...], "model": "..."}
```

The centroid is the mean of the *unnormalized* per-modality embeddings, normalized
afterwards — exactly as during training (`mean(normalize(x)) ≠ normalize(mean(x))`).

### Python (no HTTP)

```python
from scilibmath import SciLibMathEmbedder

emb = SciLibMathEmbedder()                       # loads weights/e8c_low_va_cnxt
vec = emb.embed("n^2 even implies n even", "en") # mode 1 -> [256]
obj = emb.embed_object({"en": "...", "lean": "..."})  # mode 2 -> vectors + centroid
```

## Weights

| File | Size | URL |
|------|------|-----|
| `model.safetensors` | 469 MB | https://object.pscloud.io/scilibmath-v2p/e8c_low_va_cnxt/model.safetensors |
| `config.json` | 1 KB | https://object.pscloud.io/scilibmath-v2p/e8c_low_va_cnxt/config.json |

`scripts/download_weights.py` fetches both into `weights/e8c_low_va_cnxt/` (public
bucket, no credentials). Checkpoint: epoch 14, step 216K, cm@1 = 0.707.

## Architecture (inference)

- **Text (en/ru/lean/latex):** ModernBERT [sci-rus-tiny3.5-zh](https://huggingface.co/mlsa-iai-msu-lab/sci-rus-tiny3.5-zh)
  (312d) → mean pooling → Linear(312, 256). `lean`/`latex` use extended BPE
  vocabularies (61 989 / 62 179 tokens, bundled in `assets/`).
- **Image:** 64×64 patches (stride 32) → ConvNeXt-Pico (grayscale) → AlignNet →
  ModernBERT over patch embeddings → mean pooling → Linear(312, 256).
- 117 M parameters total. All architecture configs and tokenizers are bundled in
  `assets/` — no HuggingFace downloads at runtime.

## Repository layout

```
scilibmath/        # package: model, preprocessing, embedder, FastAPI server
assets/            # backbone config + tokenizers (bundled, offline-ready)
scripts/           # download_weights.py, convert_checkpoint.py
tests/smoke_test.py
notebooks/deploy_and_test.ipynb
deploy.sh          # one-line deploy
```

## Verification

```bash
python tests/smoke_test.py
```

Checks: vector dims, L2 normalization, same-object cross-modal similarity ≫
unrelated-object similarity, centroid geometry.

## Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `SCILIBMATH_PORT` | `8102` | Host port (deploy.sh / docker-compose) |
| `SCILIBMATH_DEVICE` | auto | `cpu` / `cuda` |
| `SCILIBMATH_WEIGHTS` | `weights/e8c_low_va_cnxt` | Weights directory |

## Citation

```bibtex
@misc{scilibmath2026,
  title={SciLibMath v2: A Multimodal Contrastive Model for Mathematical Objects},
  author={Khalov, Andrey P. and Ataeva, Olga M. and Tuchkova, Natalia P.},
  year={2026},
  url={https://github.com/andkhalov/SciLibMath_v2}
}
```

See `CITATION.cff` for full metadata (ORCID, affiliations).

## License

MIT
