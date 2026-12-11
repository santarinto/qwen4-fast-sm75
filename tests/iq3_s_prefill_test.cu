#include "iq_prefill_probe.cuh"

int main(int argc, char** argv) {
    return prefill_probe<q4iq::GGML_TYPE_IQ3_S, q4iq::block_iq3_s>(argc, argv);
}
