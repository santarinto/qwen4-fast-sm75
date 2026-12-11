#include "iq_prefill_probe.cuh"

int main(int argc, char** argv) {
    return prefill_probe<q4iq::GGML_TYPE_IQ2_XS, q4iq::block_iq2_xs>(argc, argv);
}
