FROM ubuntu:22.04

LABEL org.opencontainers.image.source="https://github.com/santarinto/qwen4-fast-sm75"

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/usr/local/cuda/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:d93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb /tmp/cuda-keyring.deb

RUN dpkg -i /tmp/cuda-keyring.deb \
    && rm -f /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        cuda-nvcc-13-5 \
        cuda-cudart-dev-13-5 \
        libcublas-dev-13-5 \
        cuda-cuobjdump-13-5 \
        cuda-nvdisasm-13-5 \
        g++ \
        python3 \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* /tmp/*
# cuda-cuobjdump-13-5 does not depend on cuda-nvdisasm-13-5, but
# `cuobjdump --dump-sass` invokes nvdisasm.
