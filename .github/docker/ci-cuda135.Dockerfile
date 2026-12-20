FROM ubuntu:22.04

LABEL org.opencontainers.image.source="https://github.com/santarinto/qwen4-fast-sm75"

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/usr/local/cuda/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:d93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb /tmp/cuda-keyring.deb

# Pin all CUDA 13.5.1 packages so the cu13.5.1 tag cannot drift on rebuilds.
RUN dpkg -i /tmp/cuda-keyring.deb \
    && rm -f /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        cuda-nvcc-13-5=13.5.79-1 \
        cuda-cudart-dev-13-5=13.5.76-1 \
        libcublas-dev-13-5=13.11.0.59-1 \
        cuda-cuobjdump-13-5=13.5.76-1 \
        cuda-nvdisasm-13-5=13.5.76-1 \
        cuda-crt-13-5=13.5.79-1 \
        cuda-cudart-13-5=13.5.76-1 \
        cuda-culibos-dev-13-5=13.5.76-1 \
        cuda-driver-dev-13-5=13.5.76-1 \
        cuda-toolkit-13-5-config-common=13.5.76-1 \
        cuda-toolkit-13-config-common=13.5.76-1 \
        cuda-toolkit-config-common=13.5.76-1 \
        libcublas-13-5=13.11.0.59-1 \
        libnvptxcompiler-13-5=13.5.79-1 \
        libnvvm-13-5=13.5.79-1 \
        cccl-13-5=13.3.5.0.6-1 \
        g++ \
        python3 \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* /tmp/*
# cuda-cuobjdump-13-5 does not depend on cuda-nvdisasm-13-5, but
# `cuobjdump --dump-sass` invokes nvdisasm.
