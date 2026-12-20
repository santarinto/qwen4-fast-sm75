#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
llama=${LLAMA_CPP:-../llama.cpp}
cmake -S "$llama" -B .ref -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
    -DGGML_CUDA=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=ON
cmake --build .ref --target llama --parallel 5
c++ -O2 -std=c++17 -I"$llama/include" -I"$llama/ggml/include" dump-prefix.cpp \
  -L.ref/bin -Wl,-rpath,'$ORIGIN' -lllama -lggml-cpu -lggml-base -lggml -o .ref/bin/dump-prefix
