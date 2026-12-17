# Docker image for the STEM -> structure pipeline (Mic Hackathon 3, challenge 2.8).
#
# Build:   docker build -t stem2structure .
# Run the whole pipeline (needs the NVIDIA Container Toolkit for --gpus):
#   docker run --gpus all --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
#     -v "$PWD/outputs:/app/outputs" -v "$PWD/submission:/app/submission" stem2structure
# Smoke test:        add  -e QUICK=1
# Without the VLM:   add  -e NO_VLM=1
# Demo web app:      docker run --gpus all --rm -p 7860:7860 -v "$PWD/data:/app/data" \
#                      -v "$PWD/models:/app/models" -v "$PWD/outputs:/app/outputs" stem2structure python app.py
# Data, models and outputs are mounted folders, so they survive the container and are not baked in.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/models/.hf_cache XDG_CACHE_HOME=/app/models/.cache
# (XDG_CACHE_HOME: the MACE-MP weights download once into the mounted models/ folder)
# compiler and Python headers: Triton (used by PyTorch/MACE) compiles small kernels at run time
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CUDA 12.8 build of PyTorch (works on RTX 50xx / Blackwell and older cards)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY app.py run.sh README.md ./
RUN chmod +x run.sh

EXPOSE 7860
CMD ["bash", "run.sh"]