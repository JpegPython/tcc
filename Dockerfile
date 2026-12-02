# Imagem do TCC para a DGX-1 (Tesla P100, Pascal sm_60).
#
# Driver da DGX (conferido em 2026-09-27): 465.19.01, CUDA nativo até 11.3.
# Base padrão: PyTorch com CUDA 11.8. Roda nesse driver pela "minor version
# compatibility" do CUDA 11.x (vale para driver >= 450.80.02), e o PyTorch
# cu118 traz código compilado para sm_60 (P100). Builds CUDA 12.x exigiriam
# driver >= 525.
#
# Plano B, se o teste de compatibilidade falhar: PyTorch 1.12 com CUDA 11.3
# (nativo do driver; o código do TCC também roda nele):
#   docker build --build-arg BASE=pytorch/pytorch:1.12.1-cuda11.3-cudnn8-runtime -t tcc .
#
# Build (na raiz do projeto, na DGX):
#   docker build -t tcc .

ARG BASE=pytorch/pytorch:2.4.1-cuda11.8-cudnn9-runtime
FROM ${BASE}

# Silencia avisos inofensivos do build (apt sem apt-utils; pip como root no container)
ARG DEBIAN_FRONTEND=noninteractive
ENV PIP_ROOT_USER_ACTION=ignore

RUN apt-get update && apt-get install -y --no-install-recommends unzip \
    && rm -rf /var/lib/apt/lists/*

# torch/torchvision já vêm na base: instalar pelo requirements trocaria a versão
COPY requirements.txt /tmp/requirements.txt
RUN grep -viE '^(torch|torchvision)\b' /tmp/requirements.txt > /tmp/req-notorch.txt \
    && pip install --no-cache-dir -r /tmp/req-notorch.txt kaggle \
    && rm /tmp/req*.txt

# O container roda com o SEU uid (ver scripts/dgx.sh), que não tem home na imagem:
# caches e configs vão para dentro do projeto montado em /workspace.
# NVIDIA_DISABLE_REQUIRE: algumas imagens declaram "cuda>=11.8" e o runtime da
# NVIDIA recusaria iniciar com o driver 465 (que reporta 11.3), embora a
# compatibilidade 11.x garanta que funciona.
ENV NVIDIA_DISABLE_REQUIRE=1 \
    HOME=/workspace \
    TORCH_HOME=/workspace/.cache/torch \
    MPLCONFIGDIR=/tmp/matplotlib \
    KAGGLE_CONFIG_DIR=/kaggle \
    PYTHONUNBUFFERED=1

WORKDIR /workspace
