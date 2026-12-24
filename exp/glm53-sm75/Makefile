NVCC ?= nvcc
NVFLAGS = -std=c++17 -O3 -arch=sm_75 -Xcompiler=-fPIC --shared --cudart=static
SRC = ../../csrc
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

.PHONY: all test
all: native.so libstile.so

native.so: native.cu iq.cuh $(SRC)/glm_s24_iq.cuh latent.cuh Makefile $(SRC)/ggml_iq_tables.cuh $(SRC)/ggml_iq_tables_host.hpp
	$(NVCC) $(NVFLAGS) -I$(SRC) $< -o $@

libstile.so: repack.cu Makefile $(wildcard $(SRC)/*.cuh $(SRC)/*.hpp)
	$(NVCC) $(NVFLAGS) -I$(SRC) $< -o $@

test: all
	python3 -m unittest -v

LLAMA_CPP ?= ../llama.cpp
GGML = $(LLAMA_CPP)/ggml
q8_ops.so: q8_ops.cpp
	$(CXX) -std=c++17 -O2 -fPIC -shared -I$(GGML)/include $< -L.ref/bin -Wl,-rpath,'$$ORIGIN:$$ORIGIN/.ref/bin' -lggml-cpu -lggml-base -o $@

q8_dot.so: q8_dot.cu $(SRC)/glm_s24_dot.cuh $(SRC)/glm_s24_iq.cuh $(SRC)/ggml_iq_tables.cuh $(SRC)/ggml_iq_tables_host.hpp
	$(NVCC) $(NVFLAGS) -I$(SRC) $< -o $@

.PHONY: q8
q8: all q8_dot.so q8_ops.so
