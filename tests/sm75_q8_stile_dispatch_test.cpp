// Host-only directed tests for TP2 B=1 flag-off dispatch preservation.
#include "moe_q8_stile.hpp"

#include <cstdio>

using q4iq::make_tp2_b1_stile_policy;
using q4iq::tp2_b1_stile_policy;

namespace {

bool check(const char* name, const tp2_b1_stile_policy& p,
           bool raw_gu_t1, bool raw_t1_epilogue, bool t1_exchange) {
    const bool ok = p.raw_gu_t1 == raw_gu_t1 &&
                    p.raw_t1_epilogue == raw_t1_epilogue &&
                    p.t1_exchange == t1_exchange;
    std::printf("%s %-34s raw_gu_t1=%d epilogue=%d exchange=%d\n",
                ok ? "PASS" : "FAIL", name,
                (int)p.raw_gu_t1, (int)p.raw_t1_epilogue, (int)p.t1_exchange);
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    // No opt-in: the original raw/raw T1 path is unchanged.
    ok &= check("raw/raw reference and actual",
                make_tp2_b1_stile_policy(false, false, false, false),
                true, true, true);
    // New GU stile retains the raw T1 epilogue, but uses grouped exchange.
    ok &= check("new GU stile, raw DN",
                make_tp2_b1_stile_policy(true, false, false, false),
                false, true, false);
    // Regression case: new DN stile must not force raw GU from T1 to PF.
    ok &= check("raw GU, new DN stile",
                make_tp2_b1_stile_policy(false, true, false, false),
                true, true, false);
    ok &= check("new GU and DN stile",
                make_tp2_b1_stile_policy(true, true, false, false),
                false, true, false);
    // A pre-existing stile DN means the flag-off GU reference was PF, not T1.
    ok &= check("raw GU, pre-existing DN stile",
                make_tp2_b1_stile_policy(false, true, false, true),
                false, false, false);
    ok &= check("pre-existing GU stile, raw DN",
                make_tp2_b1_stile_policy(true, false, true, false),
                false, false, false);
    ok &= check("pre-existing GU, new DN stile",
                make_tp2_b1_stile_policy(true, true, true, false),
                false, false, false);
    ok &= check("both pre-existing stile",
                make_tp2_b1_stile_policy(true, true, true, true),
                false, false, false);
    // Opt-in may add stile but never remove a pre-existing choice.
    ok &= check("new GU, pre-existing DN stile",
                make_tp2_b1_stile_policy(true, true, false, true),
                false, false, false);
    if (!ok) return 1;
    std::puts("PASS: TP2 B=1 stile dispatch policy (9 directed cases)");
    return 0;
}
