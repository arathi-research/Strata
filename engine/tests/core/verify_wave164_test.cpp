// Host-only decisions and address arithmetic shared with the verifier and CUDA selector.
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#include "strata/core/verify_wave164.hpp"
#include "strata/kernels/qsa_wave164.hpp"

using namespace strata::core;
using namespace strata::kernels;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void check_flags() {
    CHECK(wave164_flag(nullptr) == Wave164Flag::Disabled);
    CHECK(wave164_flag("0") == Wave164Flag::Disabled);
    CHECK(wave164_flag("1") == Wave164Flag::Enabled);
    for (const char* bad : {"", "2", "01", "10", "0 ", "true"})
        CHECK(wave164_flag(bad) == Wave164Flag::Invalid);

    struct Selectors {
        const char* rows = "1";
        const char* old = nullptr;
        const char* split = nullptr;
        const char* long_select = nullptr;
        const char* sample = nullptr;
        const char* thread = nullptr;
        const char* two_pass = nullptr;
        const char* multi = nullptr;

        bool allowed() const {
            return wave164_selectors(rows, old, split, long_select, sample, thread, two_pass, multi);
        }
    };
    CHECK(Selectors{}.allowed());
    CHECK(wave164_selectors("1", nullptr, "0", "0", "0", "0", "0", "1"));
    CHECK(!Selectors{.rows = nullptr}.allowed());
    CHECK(!Selectors{.rows = "0"}.allowed());
    CHECK(!Selectors{.rows = "11"}.allowed());
    CHECK(!Selectors{.old = "0"}.allowed()); // Presence alone selects the old implementation.
    CHECK(!Selectors{.old = "1"}.allowed());
    for (const char* bad : {"1", "", "00"}) {
        CHECK(!Selectors{.split = bad}.allowed());
        CHECK(!Selectors{.long_select = bad}.allowed());
        CHECK(!Selectors{.sample = bad}.allowed());
        CHECK(!Selectors{.thread = bad}.allowed());
        CHECK(!Selectors{.two_pass = bad}.allowed());
    }
    CHECK(!Selectors{.multi = "0"}.allowed());
    CHECK(!Selectors{.multi = ""}.allowed());
    CHECK(!Selectors{.multi = "10"}.allowed());
}

static void check_admission() {
    struct Serve {
        bool serve = true, mtp = true, df2 = false;
        int batch = 0, stages = 1;
        bool multi_gpu = false, split_same = false, peer = false;
        bool remote_caches = false, remote_opt = false, pipe = false, batch_mtp = false;

        bool allowed() const {
            return wave164_serve(serve, mtp, df2, batch, stages, multi_gpu, split_same, peer,
                                 remote_caches, remote_opt, pipe, batch_mtp);
        }
    };
    CHECK(Serve{}.allowed());
    CHECK(!Serve{.serve = false}.allowed());
    CHECK(!Serve{.mtp = false}.allowed());
    CHECK(!Serve{.df2 = true}.allowed());
    CHECK(!Serve{.batch = 1}.allowed());
    CHECK(!Serve{.stages = 2}.allowed());
    CHECK(!Serve{.multi_gpu = true}.allowed());
    CHECK(!Serve{.split_same = true}.allowed());
    CHECK(!Serve{.peer = true}.allowed());
    CHECK(!Serve{.remote_caches = true}.allowed());
    CHECK(!Serve{.remote_opt = true}.allowed());
    CHECK(!Serve{.pipe = true}.allowed());
    CHECK(!Serve{.batch_mtp = true}.allowed());

    struct Device {
        int major = 8, minor = 6, sms = 82;
        const char* geometry = "q4_lite";
        bool full_range = true;
        int64_t blocks = 65538, cap = 2051, dim = 128, heads = 4, block = 4;

        bool allowed() const {
            return wave164_device(major, minor, sms, geometry, full_range, blocks, cap, dim, heads, block);
        }
    };
    CHECK(Device{}.allowed());
    CHECK(!Device{.major = 9}.allowed());
    CHECK(!Device{.minor = 9}.allowed());
    CHECK(!Device{.sms = 80}.allowed());
    CHECK(!Device{.geometry = "q4_lite_extra"}.allowed());
    CHECK(!Device{.full_range = false}.allowed());
    CHECK(!Device{.blocks = 65537}.allowed());
    CHECK(!Device{.blocks = 65539}.allowed());
    CHECK(!Device{.cap = 2050}.allowed());
    CHECK(!Device{.cap = 2052}.allowed());
    CHECK(!Device{.dim = 64}.allowed());
    CHECK(!Device{.heads = 8}.allowed());
    CHECK(!Device{.block = 8}.allowed());
    CHECK(wave164_target(262144, true, 0));
    CHECK(!wave164_target(131072, true, 0));
    CHECK(!wave164_target(262144, false, 0));
    CHECK(!wave164_target(262144, true, 1));
}

static void check_windows() {
    using enum VerifyPurpose;
    constexpr int grid[] = {0, 256, 256, 246, 164};
    for (int t = 1; t <= 4; ++t) {
        CHECK(wave164_grid(t) == grid[t]);
        for (int64_t end : {131071, 131072, 131073, 262144}) {
            CHECK(wave164_window(true, Decode, end - t, t) == (end >= 131072));
            CHECK(!wave164_window(true, Stock, end - t, t));
            CHECK(!wave164_window(false, Decode, end - t, t));
        }
        CHECK(!wave164_window(true, Decode, -1, t));
        CHECK(!wave164_window(true, Decode, 262145 - t, t));
        CHECK(!wave164_window(true, Decode, INT64_MAX, t));
    }
    for (int t : {-1, 0, 5, 6, 12, 16}) {
        CHECK(!wave164_window(true, Decode, 240000, t));
        CHECK(wave164_grid(t) == 0);
    }
    // Same graph size after a restore, then a smaller retry at the same position.
    CHECK(wave164_window(true, Decode, 240000, 4));
    CHECK(!wave164_window(true, Decode, 32768, 4));
    CHECK(wave164_window(true, Decode, 240000, 4));
    CHECK(wave164_window(true, Decode, 131068, 4));
    CHECK(!wave164_window(true, Decode, 131068, 3));
}

static void check_scratch() {
    // Walk in physical order: every span must start exactly where the preceding one ended.
    int next = 0;
    for (int q = 0; q < 4; ++q) {
        for (int pass = 0; pass < 4; ++pass) {
            CHECK(wave164_hist(q, pass) == next);
            next += 256;
        }
        CHECK(wave164_reset_ints(q + 1) == next); // Active rows only, never state or counts.
    }
    for (int pass = 0; pass <= 4; ++pass) {
        for (int q = 0; q < 4; ++q) {
            CHECK(wave164_state(pass, q) == next);
            next += 2;
        }
    }
    for (int q = 0; q < 4; ++q) {
        for (int chunk = 0; chunk < 33; ++chunk) {
            CHECK(wave164_cnt(q, chunk) == next);
            next += 2;
        }
    }
    CHECK(wave164_cnt(3, 32) + 1 == 4399);
    CHECK(next == kWave164ScratchInts);
}

int main() {
    check_flags();
    check_admission();
    check_windows();
    check_scratch();
    if (failed) return 1;
    std::printf("verify_wave164_test OK\n");
    return 0;
}
