# Zero-friction reproducible container for spectf-gpu (zero Python/PyTorch/GDAL required!)
# Build: docker build --build-arg GPU_ARCH=-arch=sm_89 -t spectf-gpu .
# Bench: docker run --gpus all spectf-gpu --mode spectf --bench-in-vram 1311552
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ARG GPU_ARCH=-arch=sm_75
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential libhdf5-dev libcurl4-openssl-dev libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/spectf-gpu
COPY Makefile ./
COPY cuda/ ./cuda/
COPY cache/ ./cache/
COPY benchmarks/ ./benchmarks/

RUN make ARCH=${GPU_ARCH}

ENTRYPOINT ["/opt/spectf-gpu/bin/spectf-gpu"]
CMD ["--mode", "spectf", "--bench-in-vram", "1311552"]
