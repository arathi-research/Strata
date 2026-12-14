// Wave164 decode grids and private split-selection workspace, in int32_t words.
#pragma once

namespace strata::kernels {

inline constexpr int kWave164Rows = 4;
inline constexpr int kWave164MaxBlocks = 65538;
inline constexpr int kWave164Chunks = 33;

constexpr int wave164_grid(int t) {
    return t == 1 || t == 2 ? 256 : t == 3 ? 246 : t == 4 ? 164 : 0;
}

#if defined(__CUDACC__)
#define STRATA_WAVE164_HD __host__ __device__
#else
#define STRATA_WAVE164_HD
#endif

// Only the histograms need clearing. Group them by row so a single memset covers all active rows.
STRATA_WAVE164_HD constexpr int wave164_hist(int q, int pass) {
    return (q * 4 + pass) * 256;
}

STRATA_WAVE164_HD constexpr int wave164_reset_ints(int t) {
    return wave164_hist(t, 0);
}

STRATA_WAVE164_HD constexpr int wave164_state(int pass, int q) {
    return wave164_reset_ints(kWave164Rows) + (pass * kWave164Rows + q) * 2;
}

STRATA_WAVE164_HD constexpr int wave164_cnt(int q, int chunk) {
    return wave164_state(5, 0) + (q * kWave164Chunks + chunk) * 2;
}

#undef STRATA_WAVE164_HD

inline constexpr int kWave164ScratchInts = wave164_cnt(kWave164Rows, 0);
static_assert(kWave164ScratchInts == 4400);

}  // namespace strata::kernels
