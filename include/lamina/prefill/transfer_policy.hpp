// Prompt copies: a measured link rate and a dense-work window, independent of the runner's role.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace lamina::prefill {

struct TransferPolicy {
    double gbps = 0;
    bool measured() const { return std::isfinite(gbps) && gbps > 0; }
    double bytes_per_us() const { return (measured() ? gbps : 1.0) * 1000.0; }
    uint64_t piece_bytes() const {
        // Two pending pieces delay another copy by about 1.25 ms; a whole expert may be larger.
        return (uint64_t) std::clamp(bytes_per_us() * 625.0, 256.0 * 1024, 64.0 * 1024 * 1024);
    }
    uint64_t area_cap(int64_t tokens, double overlap_us) const {
        if (tokens <= 0 || !std::isfinite(overlap_us) || overlap_us <= 0) return 0;
        // Leave headroom for input/checkpoint traffic and the cost of borrowing and refilling more cache slots.
        const double bytes = (double) tokens * bytes_per_us() * overlap_us * (2.0 / 3.0);
        // Leave headroom for alignment and the fixed buffers added by the caller.
        constexpr uint64_t limit = std::numeric_limits<uint64_t>::max() / 2;
        return bytes >= (double) limit ? limit : (uint64_t) bytes;
    }
    uint64_t storage_bytes(int64_t tokens, uint64_t needed, double overlap_us, bool reuse) const {
        // A two-pass runner also retains first-pass staging copies; link speed must not discard that reuse.
        return reuse ? needed : std::min(needed, area_cap(tokens, overlap_us));
    }
};

/// A run with full sub-chunks calibrates the dense window: `full` tokens, a sub-chunk's, or the card's whole chunk
/// where its chunk is smaller (a chunk halved to fit a small card would else keep the bootstrap, an RTX 3090's figure,
/// for good). Selection is frozen until the next buffer binding.
class TransferWindow {
public:
    // Bootstrap only: replaced by GPU timestamps, including the server's ordinary warm-up.
    static constexpr double kBootstrapUs = 6.0;
    double us_per_token = kBootstrapUs;
    bool calibrated = false;
    void observe(double ms, int64_t tokens, int64_t full) {
        if (calibrated || tokens < std::max<int64_t>(1, full) || !std::isfinite(ms) || ms <= 0) return;
        const double us = ms * (1000.0 / (double) tokens);
        if (std::isfinite(us) && us > 0) samples_.push_back(us);
    }
    bool finish() {
        if (calibrated || samples_.size() < 4) return false;
        std::sort(samples_.begin(), samples_.end());
        us_per_token = samples_[samples_.size() / 2];
        samples_.clear();
        calibrated = true;
        return true;
    }

private:
    std::vector<double> samples_;
};

/// The experts a layer of a prompt copies in the two homes of those the main GPU lacks: streamed to it, all of them
/// over its link, or computed on the first tier, those the tier lacks too over the tier's.  (The rows' way to the tier
/// and back is left out: it runs beside the main GPU's dense work.)
struct ExpertCopies {
    TransferPolicy main, tier;
    uint64_t main_lacks = 0, both_lack = 0;   // bytes a layer
    double stream_ms() const { return (double) main_lacks / main.bytes_per_us() / 1e3; }
    double tier_ms() const { return (double) both_lack / tier.bytes_per_us() / 1e3; }
    /// The tier also shares the experts' work, which streaming leaves to the main GPU: the copies must take half the
    /// time
    bool streaming_pays() const {
        return main.measured() && tier.measured() && main_lacks > 0 && tier_ms() >= 2.0 * stream_ms();
    }
};

/// A prefetch estimate may shrink to fit the cache, but cannot displace fixed buffers or grow the allocation.
inline bool fit_prefetch(uint64_t fixed, uint64_t requested, uint64_t room, uint64_t& bytes) {
    bytes = 0;
    if (fixed > room) return false;
    bytes = std::max(fixed, std::min(requested, room));
    return true;
}

}   // namespace lamina::prefill
