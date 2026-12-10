// include/lamina/program/lane_plan.hpp - a lane window's rows (Flash-Next's --batch): which lanes take part and how
// many rows each, their token and drafts (header-only: tests/core/lane_plan_test.cpp).
#pragma once

#include <algorithm>
#include <vector>

namespace lamina::program {

/// A lane that decodes: its index and the rows it would verify (its token and its drafts, 1 at least)
struct LaneWant {
    int lane = 0;
    int rows = 1;
};
/// A lane's share of a window: its rows, from row0 on
struct LaneShare {
    int lane = 0;
    int row0 = 0;
    int rows = 0;
};

/// The window's rows among `wants` (ascending lanes) for a window of `width` rows, `turn` the window's count: every
/// lane a row where they fit, else `width` of them in turn from `turn`; the rows left go to their drafts one at a time,
/// the lanes in turn from `turn`, a lane's drafts in order (the first ones first: a later draft is verified only after
/// the ones before it).  In ascending lanes, their rows one after the other.
inline std::vector<LaneShare> plan_lanes(const std::vector<LaneWant>& wants, int width, long long turn) {
    std::vector<LaneShare> out;
    const int S = (int) wants.size();
    if (S == 0 || width < 1) return out;
    const int start = (int) (turn % S < 0 ? turn % S + S : turn % S);
    std::vector<int> rows((size_t) S, 0);
    if (S > width) {
        for (int k = 0; k < width; ++k) rows[(size_t) ((start + k) % S)] = 1;
    } else {
        std::fill(rows.begin(), rows.end(), 1);
        int spare = width - S;
        for (bool gave = true; spare > 0 && gave;) {
            gave = false;
            for (int k = 0; k < S && spare > 0; ++k) {
                const int i = (start + k) % S;
                if (rows[(size_t) i] < std::max(1, wants[(size_t) i].rows)) {
                    ++rows[(size_t) i];
                    --spare;
                    gave = true;
                }
            }
        }
    }
    int at = 0;
    for (int i = 0; i < S; ++i)
        if (rows[(size_t) i] > 0) {
            out.push_back({wants[(size_t) i].lane, at, rows[(size_t) i]});
            at += rows[(size_t) i];
        }
    return out;
}

/// The lane a BGEN takes (an engine session, not the server's slot number): of the lanes not decoding, the one holding
/// the longest start of the prompt (`held[i]`: its cells that match, 0: none), else the one used longest ago
/// (`used[i]`: the time it was last used, 0 never); -1 when every lane decodes.
inline int pick_lane(const std::vector<bool>& busy, const std::vector<long long>& held,
                     const std::vector<unsigned long long>& used) {
    int best = -1, lru = -1;
    for (int i = 0; i < (int) busy.size(); ++i) {
        if (busy[(size_t) i]) continue;
        if (held[(size_t) i] > 0 && (best < 0 || held[(size_t) i] > held[(size_t) best])) best = i;
        if (lru < 0 || used[(size_t) i] < used[(size_t) lru]) lru = i;
    }
    return best >= 0 ? best : lru;
}

}   // namespace lamina::program
