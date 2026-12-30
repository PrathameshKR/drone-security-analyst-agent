FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SM_MODEL_DIR=/opt/ml/model

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev libglib2.0-0 libgl1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip
RUN python3 -m pip install \
    fastapi==0.115.12 \
    uvicorn[standard]==0.34.0 \
    numpy==1.26.4 \
    opencv-python-headless==4.11.0.86 \
    onnxruntime-gpu==1.20.1

WORKDIR /opt/program
COPY inference.py /opt/program/inference.py
COPY serve /opt/program/serve
RUN chmod +x /opt/program/serve && mkdir -p /opt/ml/model

EXPOSE 8080
ENTRYPOINT ["/opt/program/serve"]
