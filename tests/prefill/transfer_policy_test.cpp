#include "lamina/prefill/transfer_policy.hpp"

#include <cstdio>
#include <limits>

using namespace lamina::prefill;

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        std::printf("%s: %s\n", name, ok ? "ok" : "FAIL");
        failed += !ok;
    };
    const TransferPolicy slow{6.0}, fast{48.0};
    check(fast.piece_bytes() == 8 * slow.piece_bytes(), "pieces follow bandwidth, independent of GPU role");
    check(fast.area_cap(16384, 5) == 8 * slow.area_cap(16384, 5), "areas follow the same measured window");
    check(slow.area_cap(8192, 10) == slow.area_cap(16384, 5), "area follows tokens and measured overlap");
    check(slow.area_cap(16384, 6) == 16384ull * 24000, "prefetch leaves one third of the window as headroom");
    const uint64_t layer = 1ull << 30;
    check(slow.storage_bytes(16384, layer, 6, true) == layer, "slow links keep storage for two-pass reuse");
    check(fast.storage_bytes(16384, layer, 6, true) == layer, "reuse storage is independent of link speed");
    check(slow.storage_bytes(16384, layer, 6, false) == slow.area_cap(16384, 6), "one-pass storage follows the window");
    check(fast.storage_bytes(16384, 1024, 6, false) == 1024, "storage never exceeds the expert need");
    check(slow.area_cap(0, 5) == 0 && slow.area_cap(-1, 5) == 0, "empty chunks");
    check(slow.area_cap(16384, 0) == 0 && slow.area_cap(16384, -1) == 0, "invalid window");
    for (double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        const TransferPolicy policy{bad};
        check(!policy.measured() && policy.piece_bytes() == TransferPolicy{}.piece_bytes(), "failed probe fallback");
        check(policy.area_cap(16384, 5) == TransferPolicy{}.area_cap(16384, 5), "fallback area is finite");
    }
    check(TransferPolicy{1e300}.piece_bytes() == (64ull << 20), "piece upper bound");
    check(TransferPolicy{1e-100}.piece_bytes() == (256ull << 10), "piece lower bound");
    check(TransferPolicy{1e300}.area_cap(INT64_MAX, 5) == UINT64_MAX / 2, "area overflow bound");
    // the experts the main GPU lacks, in MB a layer: all of them over its link, or the tier's own misses over the
    // tier's
    const auto streams = [](double main, double tier, uint64_t main_lacks, uint64_t both_lack) {
        return ExpertCopies{{main}, {tier}, main_lacks * 1000000, both_lack * 1000000}.streaming_pays();
    };
    check(streams(50, 6, 800, 300), "a main GPU on the faster link streams its experts");
    check(!streams(6, 50, 800, 300), "a tier on the faster link computes them");
    check(!streams(25, 25, 800, 800) && !streams(6, 6, 800, 300), "equal links: the tier");
    check(streams(50, 5, 800, 160) && !streams(50, 5, 800, 159), "half the copies' time is the bound");
    check(!streams(50, 6, 200, 0), "a tier that holds them all computes them");
    check(!streams(50, 6, 0, 0), "nothing to stream");
    check(!streams(0, 6, 800, 300) && !streams(50, 0, 800, 300), "an unmeasured link: the tier");
    const int64_t full = 2048;   // a sub-chunk's tokens
    TransferWindow window;
    window.observe(10, 256, full);
    window.observe(-1, full, full);
    check(!window.finish(), "short or invalid observations do not calibrate");
    for (double ms : {8.0, 10.0, 12.0, 400.0}) window.observe(ms, full, full);
    check(window.finish() && window.calibrated && window.us_per_token == 12000.0 / full,
          "median rejects a cold-kernel outlier");
    const double frozen = window.us_per_token;
    window.observe(1000, full, full);
    check(!window.finish() && window.us_per_token == frozen, "calibration is fixed for the runner's lifetime");
    TransferWindow small;   // a card whose chunks were halved to 1,024 tokens: its whole chunks calibrate
    for (double ms : {5.0, 6.0, 7.0, 6.5}) small.observe(ms, 1024, 1024);
    check(small.finish() && small.us_per_token == 6500.0 / 1024, "a shorter card's whole chunks calibrate");
    TransferWindow part;   // a part of a 1,024-token chunk does not
    for (double ms : {5.0, 6.0, 7.0, 6.5}) part.observe(ms, 512, 1024);
    check(!part.finish() && part.us_per_token == TransferWindow::kBootstrapUs, "a part of a chunk does not");
    uint64_t bytes = 0;
    check(fit_prefetch(100, 500, 300, bytes) && bytes == 300, "optional prefetch shrinks to available memory");
    check(fit_prefetch(100, 500, 100, bytes) && bytes == 100, "fixed buffers fit without any prefetch");
    check(!fit_prefetch(100, 500, 99, bytes) && bytes == 0, "fixed buffers cannot grow the allocation");
    check(fit_prefetch(100, 80, 300, bytes) && bytes == 100, "fixed buffers are never truncated");
    return failed ? 1 : 0;
}
