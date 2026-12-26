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

# Native Linux SM75 build. Keep fast math out of the strict PP2 and CPU units.
CPU_DIR := ../cpu-140
TEST_DIR := ../../tests
BUILD := .build
S24_HEADERS := $(wildcard $(SRC)/*.hpp $(SRC)/*.cuh $(SRC)/*.h $(CPU_DIR)/*.h $(CPU_DIR)/*.hpp)
S24_DEPS := Makefile $(S24_HEADERS)
S24_INC := -I$(SRC) -I$(CPU_DIR)
S24_GPU := -O3 -std=c++17 -arch=sm_75 $(S24_INC)
S24_STRICT := $(S24_GPU) --fmad=false --ftz=false
S24_CPU := -std=c++17 -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math -fno-associative-math -fno-tree-vectorize -pthread $(S24_INC)
S24_LINK := -arch=sm_75 -Xcompiler -pthread

.PHONY: pp2 pp2-long pp2-fixtures check-pp2
pp2: $(BUILD)/pp2
pp2-long: $(BUILD)/pp2-long
pp2-fixtures: $(BUILD)/cpu_pool_selftest $(BUILD)/group_selftest $(BUILD)/parity144_grouped $(BUILD)/group_bench144

$(BUILD):
	mkdir -p $@

$(BUILD)/engine.o: $(SRC)/engine_iq.cu $(S24_DEPS) | $(BUILD)
	$(NVCC) $(S24_GPU) --use_fast_math -DQ4IQ_S24_PP2 -c $< -o $@

$(BUILD)/cpu_lane.o: $(CPU_DIR)/cpu_lane140.cpp $(S24_DEPS) | $(BUILD)
	$(CXX) $(S24_CPU) -c $< -o $@

$(BUILD)/pp2-long.o: S24_LIMIT := -DQ4IQ_S24_LONG
$(BUILD)/pp2.o $(BUILD)/pp2-long.o: $(SRC)/glm_s24_pp2.cu $(S24_DEPS) | $(BUILD)
	$(NVCC) $(S24_STRICT) -DQ4SM_S24_NVTX $(S24_LIMIT) -c $< -o $@

$(BUILD)/pp2 $(BUILD)/pp2-long: %: %.o $(BUILD)/engine.o $(BUILD)/cpu_lane.o
	$(NVCC) $(S24_LINK) $(BUILD)/engine.o $< $(BUILD)/cpu_lane.o -lcublas -o $@

$(BUILD)/cpu_pool_selftest $(BUILD)/group_selftest $(BUILD)/group_bench144: $(BUILD)/%: $(TEST_DIR)/%.cpp $(BUILD)/cpu_lane.o
	$(CXX) $(S24_CPU) $^ -o $@

$(BUILD)/parity144_grouped: $(TEST_DIR)/parity144_grouped.cu $(BUILD)/cpu_lane.o
	$(NVCC) $(S24_STRICT) -Xcompiler -pthread $^ -o $@

S24_CHECKS := $(addprefix $(BUILD)/test_pp2_,cache input order placement read rms_guard scalar wave)
$(S24_CHECKS): $(BUILD)/%: %.cpp $(S24_DEPS) | $(BUILD)
	$(CXX) -std=c++17 -O2 -ffp-contract=off -pthread $(S24_INC) $< -o $@
$(BUILD)/test_pp2_input_long: test_pp2_input.cpp $(S24_DEPS) | $(BUILD)
	$(CXX) -std=c++17 -O2 -ffp-contract=off -pthread -DQ4IQ_S24_LONG $(S24_INC) $< -o $@
$(BUILD)/q140_fixture_test: $(TEST_DIR)/q140_fixture_test.cpp $(TEST_DIR)/q140_fixture.hpp | $(BUILD)
	$(CXX) -std=c++17 -O2 $< -o $@
$(BUILD)/host_bank140_test: $(TEST_DIR)/host_bank140_test.cpp $(CPU_DIR)/host_bank140.hpp | $(BUILD)
	$(CXX) -std=c++17 -O2 $(S24_INC) $< -o $@
$(BUILD)/cpu_lane140_testing.o: $(CPU_DIR)/cpu_lane140.cpp $(S24_DEPS) | $(BUILD)
	$(CXX) $(S24_CPU) -DCPU140_TESTING -c $< -o $@
$(BUILD)/cpu_lane140_errors_test: $(TEST_DIR)/cpu_lane140_errors_test.cpp $(BUILD)/cpu_lane140_testing.o
	$(CXX) $(S24_CPU) $^ -o $@

check-pp2: $(S24_CHECKS) $(BUILD)/test_pp2_input_long $(BUILD)/q140_fixture_test $(BUILD)/host_bank140_test $(BUILD)/cpu_lane140_errors_test
	@set -e; for t in $^; do echo "Checking $$t"; "$$t"; done
	python3 -m unittest -v test_pp2_worker test_s24_chat
