#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Tested reference: llama.cpp 1.1.1-dev / ggml 1.2.0, commit ab5ff2f
# (from the reference build's LLAMA_COMMIT/GGML_COMMIT). The probe uses
# GLM-specific GGML operators, so older/other llama.cpp checkouts fail
# to compile. Select the tested tree with LLAMA_CPP or point it at a
# checkout that provides the operators checked below.
llama=${LLAMA_CPP:-../llama.cpp}
header="$llama/ggml/include/ggml.h"
if [[ ! -f "$header" ]]; then
    echo "LLAMA_CPP=$llama: missing $header (tested revision: ab5ff2f)" >&2
    exit 1
fi
for api in ggml_swiglu_clamp ggml_argsort_top_k ggml_scale_bias \
           ggml_dsv4_hc_comb ggml_dsv4_hc_pre ggml_dsv4_hc_post \
           ggml_gated_delta_net_ext; do
    if ! grep -Fq "$api" "$header"; then
        echo "LLAMA_CPP=$llama lacks $api (tested revision: ab5ff2f, llama.cpp 1.1.1-dev / ggml 1.2.0)" >&2
        exit 1
    fi
done

cmake -S "$llama" -B .ref -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
    -DGGML_CUDA=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=ON
cmake --build .ref --target llama --parallel 5
c++ -O2 -std=c++17 -I"$llama/include" -I"$llama/ggml/include" dump-prefix.cpp \
  -L.ref/bin -Wl,-rpath,'$ORIGIN' -lllama -lggml-cpu -lggml-base -lggml -o .ref/bin/dump-prefix
