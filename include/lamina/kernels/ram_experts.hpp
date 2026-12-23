// include/lamina/kernels/ram_experts.hpp - the kernels of a MoE layer whose routed experts lie partly on its card and
// partly in pinned RAM (core/ram_experts.hpp): the rows for the CPU's experts out and back, inside a captured graph
// too; the RAM experts' blobs into VRAM where the card runs a window's itself; a prompt chunk's picks as the places
// its experts are multiplied in.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {

/// What a card and the host's CPU pool exchange a layer's rows over (device addresses, mapped memory but `count`).
/// Each layer the card publishes takes the next number: `count` (the card's memory) holds the last one, `rung` shows
/// it once the layer's picks and rows are in.  The host answers a layer it has rows of by raising `done` to its
/// number, and the merge waits for `done` to reach `count`.  No flag is ever lowered, so neither side can miss one;
/// the host lets a card go that will get no answer by raising `done` past every number (kDoorOpen ahead).
struct RamDoor {
    float* rows = nullptr;   ///< the rows the CPU reads [n][n_in]
    float* out = nullptr;    ///< its outputs [n][n_in]
    uint32_t* rung = nullptr;
    uint32_t* done = nullptr;
    uint32_t* count = nullptr;
};
inline constexpr uint32_t kDoorOpen = 1u << 30;

/// The most rows (tokens) ram_publish takes, and entries (rows x picks)
inline constexpr int kDoorRows = 16, kDoorEntries = 256;

/// A window's picks `ids` (n_ent entries, top_k a row) into `ids_out` (mapped).  With door.rows: each row of `x` (n_in
/// floats, a multiple of 4) that an expert in RAM reads (slot_of[id] < 0) into door.rows at its place, then the ring.
void ram_publish(const int32_t* ids, int n_ent, int top_k, const int32_t* slot_of, const float* x, int n_in,
                 int32_t* ids_out, const RamDoor& door, void* stream);
/// The CPU's outputs of the entries whose expert is in RAM into `parts` [entry][n_in], once the host answers
void ram_merge(float* parts, const int32_t* ids, int n_ent, const int32_t* slot_of, int n_in, const RamDoor& door,
               void* stream);

/// A prompt chunk's: row i of door.rows = x[tok[i]], i < n, then the ring (its outputs the host copies back itself)
void ram_publish_rows(const float* x, const int32_t* tok, int n, int n_in, const RamDoor& door, void* stream);

/// A window's groups' blobs in RAM (grp_ptr's: `blob` bytes each, 16-byte aligned) into the card's `stage`, back to
/// back, the first `cap` of them; staged[g] = where group g's blob is now (past `cap`: still in RAM, read across the
/// link by the experts' kernels)
void ram_stage(const unsigned long long* grp_ptr, const int32_t* n_groups, size_t blob, uint8_t* stage, int cap,
               unsigned long long* staged, void* stream);

/// The n picks counted: uses[id] += 1 each
void ram_count(const int32_t* ids, int64_t n, int32_t* uses, void* stream);
/// out[i] = table[ids[i]] for n picks (`out` may be `ids`)
void ram_lookup(const int32_t* ids, int64_t n, const int32_t* table, int32_t* out, void* stream);

}   // namespace lamina::kernels
