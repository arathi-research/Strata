#pragma once

#include <cstdint>
#include <string_view>

namespace strata::core {

enum class VerifyPurpose { Stock, Decode };
enum class Wave164Flag { Disabled, Enabled, Invalid };

constexpr Wave164Flag wave164_flag(const char* v) {
    if (!v || std::string_view(v) == "0") return Wave164Flag::Disabled;
    return std::string_view(v) == "1" ? Wave164Flag::Enabled : Wave164Flag::Invalid;
}

constexpr bool wave164_selectors(const char* rows, const char* old, const char* split, const char* long_select,
                                 const char* sample, const char* thread, const char* two_pass, const char* multi) {
    // TOPK_OLD tests presence, even when set to "0". The other overrides must match the stock SM86 path.
    return wave164_flag(rows) == Wave164Flag::Enabled && !old &&
           wave164_flag(split) == Wave164Flag::Disabled && wave164_flag(long_select) == Wave164Flag::Disabled &&
           wave164_flag(sample) == Wave164Flag::Disabled && wave164_flag(thread) == Wave164Flag::Disabled &&
           wave164_flag(two_pass) == Wave164Flag::Disabled && (!multi || wave164_flag(multi) == Wave164Flag::Enabled);
}

constexpr bool wave164_serve(bool serve, bool mtp, bool df2, int batch, int stages, bool multi_gpu, bool split_same,
                             bool peer, bool remote_caches, bool remote_opt, bool pipe, bool batch_mtp) {
    return serve && mtp && !df2 && batch == 0 && stages == 1 && !multi_gpu && !split_same && !peer &&
           !remote_caches && !remote_opt && !pipe && !batch_mtp;
}

constexpr bool wave164_device(int major, int minor, int sms, const char* geometry, bool full_range,
                              int64_t blocks, int64_t cap, int64_t dim, int64_t heads, int64_t block) {
    return major == 8 && minor == 6 && sms == 82 && std::string_view(geometry) == "q4_lite" && full_range &&
           blocks == 65538 && cap == 2051 && dim == 128 && heads == 4 && block == 4;
}

constexpr bool wave164_target(int64_t cells, bool hybrid, int mode) {
    return cells == 262144 && hybrid && mode == 0;
}

constexpr bool wave164_window(bool enabled, VerifyPurpose purpose, int64_t pos0, int t) {
    // Trial cutoff on the active end position, not the allocated KV capacity.
    return enabled && purpose == VerifyPurpose::Decode && t >= 1 && t <= 4 &&
           pos0 >= 0 && pos0 <= 262144 - t && pos0 + t >= 131072;
}

}  // namespace strata::core
