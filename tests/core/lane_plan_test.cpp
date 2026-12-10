// tests/core/lane_plan_test.cpp - a lane window's rows (lane_plan.hpp), CPU only:
//
//   1. lanes that fit the window: a row each, the rows left to their drafts in turn, a lane's no more than it has;
//   2. more lanes than rows: the lanes take turns, a row each, every lane served over enough windows;
//   3. the rows one after the other in ascending lanes, never past the window;
//   4. the lane a BGEN takes: the longest held start, else the least recently used, never a decoding one.
#include "lamina/program/lane_plan.hpp"

#include <cstdio>
#include <vector>

using lamina::program::LaneShare;
using lamina::program::LaneWant;
using lamina::program::pick_lane;
using lamina::program::plan_lanes;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

bool well_formed(const std::vector<LaneShare>& p, int width) {
    int at = 0, last = -1;
    for (const LaneShare& s : p) {
        if (s.row0 != at || s.rows < 1 || s.lane <= last) return false;
        at += s.rows;
        last = s.lane;
    }
    return at <= width;
}

int rows_of(const std::vector<LaneShare>& p, int lane) {
    for (const LaneShare& s : p)
        if (s.lane == lane) return s.rows;
    return 0;
}

}   // namespace

int main() {
    std::printf("1. lanes that fit\n");
    {
        const std::vector<LaneWant> w{{0, 4}, {2, 4}, {5, 1}};
        const auto p = plan_lanes(w, 8, 0);
        check(well_formed(p, 8), "rows in order, inside the window");
        check(rows_of(p, 5) == 1, "a lane without drafts keeps one row");
        check(rows_of(p, 0) + rows_of(p, 2) == 7 && rows_of(p, 0) >= 3 && rows_of(p, 2) >= 3,
              "the five rows left shared between the lanes with drafts");
        const auto q = plan_lanes({{0, 2}, {1, 2}}, 8, 3);
        check(rows_of(q, 0) == 2 && rows_of(q, 1) == 2, "no lane gets more rows than its token and drafts");
        const auto r = plan_lanes({{0, 4}, {1, 4}, {2, 4}}, 4, 1);
        check(rows_of(r, 1) == 2 && rows_of(r, 0) == 1 && rows_of(r, 2) == 1, "one spare row: the turn's lane");
        const auto r2 = plan_lanes({{0, 4}, {1, 4}, {2, 4}}, 4, 2);
        check(rows_of(r2, 2) == 2, "the next window: the next lane");
    }
    std::printf("2. more lanes than rows\n");
    {
        std::vector<LaneWant> w;
        for (int i = 0; i < 6; ++i) w.push_back({i, 3});
        std::vector<int> served(6, 0);
        for (long long t = 0; t < 6; ++t) {
            const auto p = plan_lanes(w, 4, t);
            check(well_formed(p, 4) && p.size() == 4, "four lanes of six, a row each");
            for (const LaneShare& s : p) served[(size_t) s.lane] += s.rows;
        }
        bool all = true;
        for (int s : served) all = all && s == 4;
        check(all, "over six windows every lane gets four rows");
    }
    std::printf("3. edges\n");
    {
        check(plan_lanes({}, 8, 0).empty(), "no lanes: no rows");
        check(plan_lanes({{3, 1}}, 0, 0).empty(), "no width: no rows");
        const auto p = plan_lanes({{7, 0}}, 8, -5);
        check(p.size() == 1 && p[0].rows == 1 && p[0].lane == 7, "a lane asking for none still verifies its token");
    }
    std::printf("4. the lane a BGEN takes\n");
    {
        check(pick_lane({false, false, false}, {0, 120, 40}, {5, 1, 2}) == 1, "the longest held start");
        check(pick_lane({false, true, false}, {0, 120, 0}, {5, 1, 2}) == 2, "not a decoding lane: the least recent");
        check(pick_lane({true, true}, {0, 0}, {0, 0}) == -1, "every lane decodes");
        check(pick_lane({false, false}, {0, 0}, {0, 3}) == 0, "never used first");
    }
    if (g_fail != 0) std::printf("%d check(s) failed\n", g_fail);
    else std::printf("all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
