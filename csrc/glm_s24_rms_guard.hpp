#pragma once

namespace q4iq::glm_s24::gpu {

// Certify that the FP32 mean produced from an out-of-order FP64 sum of
// positive FP32-rounded squares equals the serial FP64 mean.
//
// Each FP64 summation order has relative error at most gamma_(n-1) for
// positive terms, where gamma_k = k*2^-53/(1-k*2^-53). For n <= 2^14 the
// difference between serial and parallel sums is below 2^-38 relative, and
// n = 2^12 or 2^14 is an exact binary exponent shift. The 2^-36 interval
// therefore conservatively contains the serial result; if both rounded FP32
// bounds coincide, monotonic round-to-nearest conversion certifies the mean.
// Zero is exact. Any double subnormal, out-of-range value, invalid n, or
// uncertain/nonfinite result returns false so the caller can use the serial
// device fallback.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool certified_rms_mean(double parallel_sum, int n, float& mean) {
    if (n != 4096 && n != 16384) return false;
    if (!(parallel_sum >= 0.0) || !(parallel_sum <= 0x1.fffffffffffffp+1023))
        return false;
    if (parallel_sum == 0.0) {
        mean = 0.0f;
        return true;
    }
    // The smallest positive FP32 square is 2^-149.
    if (parallel_sum < 0x1p-149) return false;

    const double scaled = parallel_sum / double(n);
    if (!(scaled >= 0x1p-1022) || !(scaled <= 0x1.fffffffffffffp+1023))
        return false;

    const double slack = 0x1p-36;
    const double lower = scaled * (1.0 - slack);
    const double upper = scaled * (1.0 + slack);
    if (lower < 0x1p-1022 || !(upper <= 0x1.fffffep+127))
        return false;

    const float lo = static_cast<float>(lower);
    const float hi = static_cast<float>(upper);
    if (!(lo == hi)) return false;
    if (!(lo >= 0.0f) || !(lo <= 0x1.fffffep+127f)) return false;
    mean = lo;
    return true;
}

} // namespace q4iq::glm_s24::gpu
