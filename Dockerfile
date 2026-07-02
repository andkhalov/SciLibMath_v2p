FROM python:3.11-slim

WORKDIR /app

# CPU-only torch keeps the image small (~2 GB vs ~8 GB with CUDA).
# torchvision (timm dependency) must come from the same index — a PyPI
# torchvision against CPU torch fails with "operator torchvision::nms does not exist".
# For GPU inference run outside docker or swap the index URL for a CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scilibmath ./scilibmath
COPY assets ./assets

# Weights are NOT baked into the image — mount ./weights (see docker-compose.yml)
ENV SCILIBMATH_WEIGHTS=/app/weights/e8c_low_va_cnxt \
    SCILIBMATH_DEVICE=cpu

EXPOSE 8102

CMD ["uvicorn", "scilibmath.server:app", "--host", "0.0.0.0", "--port", "8102"]
