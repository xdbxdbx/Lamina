// include/lamina/core/ram_experts.hpp - the MoE layers whose routed experts lie partly on their cards and partly in
// pinned RAM (ExpertStore::split), for the paths that split their layers over GPUs (Gemma 4, NemoChonk).
//
// WHICH EXPERTS ARE ON THE CARD.  A text uses a layer's experts very unevenly: half of them take over nine tenths of
// its picks.  So every layer of a card keeps the same number there and the picks of the text read so far decide which:
// each pick is counted, the counts fade, and the most used experts in RAM change places with the least used
// on the card where that pays: those a prompt chunk brings to the card anyway at once (promote), the others after the
// prompt and every kMoveEvery tokens of an answer (move).
//
// WHO RUNS THE OTHERS.  In a decode or verify window the CPU pool does (RamRun::Cpu): the card publishes the layer's
// picks and rows and goes on with its own experts, the host computes the rest from RAM and answers, and the card takes
// its rows in (kernels/ram_experts.hpp's door).  Or the card does (RamRun::Card), the blobs copied across its link
// first.  Auto takes the one that is faster for one expert, both timed at the start.
//   A prompt chunk's experts have many rows: each is copied to a stage in VRAM and multiplied there while the next
// ones cross the link, and meanwhile the CPU takes those with the fewest rows, as many as it finishes by then
// (ChunkOrder).
//   Each expert's outputs are its own whoever computes them, to the rounding of the CPU's and the card's activations.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/expert_places.hpp"
#include "lamina/core/expert_store.hpp"
#include "lamina/kernels/cpu/miss_jobs.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/ram_experts.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lamina::core {

enum class RamRun { Auto, Cpu, Card };

/// --ram-experts, --pool-workers, --ram-moves, --ram-stream
struct RamOptions {
    RamRun run = RamRun::Auto;
    int workers = 0;      ///< the CPU pool's threads beside the host's (0: a physical core each)
    bool moves = true;    ///< the experts on the cards follow the text (off: those the load put there stay)
    bool stream = true;   ///< a split's cards may stream a layer's experts in RAM whole (streams_ram)
};

class RamExperts {
public:
    RamExperts() = default;
    ~RamExperts();
    RamExperts(const RamExperts&) = delete;
    RamExperts& operator=(const RamExperts&) = delete;

    /// Layer li's experts (split ones; `store` outlives this) on card `card` as the card's kernels read them
    void add(int li, int card, const ExpertStore& store, const kernels::NativeExpertLayout& layout);
    /// Everything the layers added take, on the cards of the streams `st` (current after: the first): rows of n_in
    /// floats, top_k picks a row, windows of up to `window` rows; the rates timed, said on the console
    void start(const RamOptions& o, const std::vector<int>& devs, const std::vector<cudaStream_t>& st, int n_in,
               int top_k, int window);
    bool on() const { return !layers_.empty(); }
    bool split(int li) const { return li >= 0 && li < (int) index_.size() && index_[(size_t) li] >= 0; }
    /// The CPU runs a window's experts in RAM
    bool cpu() const { return cpu_; }

    // ---- a window, its layers in order: publish, the card's experts (slots), then merge or the card's second pass
    // (ram_cells, stage).  In a graph's capture these record; serve() is the host's side after each launch.  Run
    // eagerly, merge() answers by itself.
    /// Each expert's cell on the card, -1 where it is in RAM (a device table)
    const int32_t* slots(int li) const { return layer(li).table_d; }
    /// Each expert's cell in RAM, -1 where it is on the card
    const int32_t* ram_cells(int li) const { return layer(li).table_d + layer(li).store->n; }
    /// The picks [T][top_k] and, for the CPU, the rows x [T][n_in] that read experts in RAM
    void publish(int li, const int32_t* ids, const float* x, int T);
    /// The CPU's rows into parts [T * top_k][n_in]
    void merge(int li, const int32_t* ids, float* parts, int T);
    /// The groups' blobs in RAM into the card's stage: their addresses there
    const unsigned long long* stage(int li, const unsigned long long* grp_ptr, const int32_t* n_groups);
    /// The CPU's part of a launched window of T rows on `card`
    void serve(int card, int T);

    // ---- a prompt chunk: plan_chunk, the entries sorted by place, then run_streamed or run_chunk
    /// Layer li's chunks read each of its experts in RAM across the link whether the chunk uses it or not: the host
    /// waits for no layer, so a layer split's cards run a prompt's chunks at once
    bool streams(int li) const { return streaming_ && sides_[(size_t) layer(li).card].streams; }
    /// Each of layer li's picks `ids` (n_ent) replaced by its expert's place: the card's cells, then the experts in
    /// RAM, in the order returned (the picks waited for), or by cell where the layer streams (null)
    const ChunkOrder* plan_chunk(int li, int32_t* ids, int n_ent);
    /// The chunk of a layer that streams: `run` for every place, the experts in RAM at `rest`, by cell
    void run_streamed(int li, const std::function<void(const uint8_t* rest)>& run);
    /// The products of the places [first, first + n), the first one's blob at `w`, the others `stride` apart
    using Products = std::function<void(const uint8_t* w, int first, int n)>;
    /// The chunk just planned, its entries sorted by place (entry row r reads row tok[r] of x [T][n_in]): `run` for the
    /// card's experts and those across the link, the CPU's rows into `parts` [n_ent][n_in] (the sorted rows)
    void run_chunk(int li, const float* x, const int32_t* tok, float* parts, const Products& run);

    // ---- the text
    /// Before a prompt's chunks (their count)
    void begin_feed(int64_t chunks);
    /// The prompt is read (every card's work done): the experts move
    void end_feed();
    /// The last window's first n rows are the text's
    void kept(int n);

private:
    struct Layer {
        int li = 0, card = 0;
        const ExpertStore* store = nullptr;
        kernels::cpu::NativeFmt fmt;
        ExpertPlaces places;
        int32_t* table_d = nullptr;            // places.table() on the card
        Mapped<int32_t> ids;                   // the last window's picks
        cudaEvent_t landed = nullptr;          // a chunk's evicted blobs are in RAM
        bool landing = false, stale = false;   // (they may not be yet; table_d is an older table)
        // a streamed chunk's uses, which reach the host behind the card's work: the feed's, their last copy, the part
        // of it counted
        int32_t *used = nullptr, *used_h = nullptr;
        std::vector<int32_t> counted;
        cudaEvent_t copied = nullptr;
        bool copying = false;
    };
    struct Side {
        int dev = 0;
        cudaStream_t st = nullptr, copies = nullptr, evicts = nullptr;
        cudaEvent_t ready[2] = {}, free[2] = {};   // a half of the stage is filled, may be filled
        cudaEvent_t exchanged = nullptr;           // the promoted blobs are in their places
        uint8_t *half[2] = {}, *spare = nullptr;
        size_t half_bytes = 0;
        bool streams = false;   // its halves hold a layer's experts in RAM whole
        int turn = 0;           // the half the next streamed layer fills
        unsigned long long* staged = nullptr;
        Mapped<float> rows, out;
        Mapped<uint32_t> flags;   // rung, then done, a cache line each
        kernels::RamDoor door;
        uint32_t number = 0;   // the last layer's the host has seen or expects
        int32_t *cnt = nullptr, *place = nullptr;
        int32_t* cnt_h = nullptr;   // pinned
        double link_ms = 0;         // a MiB across the link
        std::vector<int> layers;    // its layers here, in order
    };
    /// A MiB of experts on the CPU, one row an expert and MAXT rows
    struct CpuRate {
        double one = 0, most = 0;
    };

    const Layer& layer(int li) const { return layers_[(size_t) index_[(size_t) li]]; }
    Layer& layer(int li) { return layers_[(size_t) index_[(size_t) li]]; }
    void card_memory(Side& c, size_t widest);
    void time_links();
    void time_cpu();
    /// Layer y's blobs'
    ChunkRates rates(const Layer& y) const;
    void say() const;
    /// Whether the stream records a graph
    static bool capturing(cudaStream_t st);
    /// The host waits for the card's next number
    void await_ring(Side& c);
    /// It answers layer y's window of T rows; its picks counted where `count`
    void answer(Layer& y, int T, bool counted);
    void compute(Side& c, Layer& y);   // jobs_, and the answer
    void open(Side& c) noexcept;       // no card waits for the host any more
    void count(Layer& y, int rows, double weight);
    void passed(int64_t tokens, double weight, double half_life);
    void link_experts(Side& c, Layer& y, const Products& run);
    /// The staged experts x[i] at `staged` (i blobs on) into the places of held[i] (-1: none), those on their way to
    /// RAM; whether any was
    bool promote(Side& c, Layer& y, uint8_t* staged, const int32_t* x, const int32_t* held, int n);
    std::vector<int32_t> promotions(const Layer& y, const std::vector<int32_t>& incoming) const;
    void copy_uses(Side& c, Layer& y);
    void count_uses(Layer& y);   // the copy that has arrived
    void last_uses();
    void landed(Layer& y);   // the host waits for its evicted blobs
    void trade(Layer& y, int held, int other);
    void upload(Layer& y);   // table_d, where it is stale
    /// The picks more than its pair a blob needs to change places, `links` blobs crossing the link for it
    double least_gain(const Layer& y, int links) const;
    void cpu_experts(Side& c, Layer& y, float* parts);
    void move(size_t most);
    void swap(Side& c, Layer& y, int held, int other);

    std::vector<Layer> layers_;
    std::vector<int> index_;   // by layer: its entry, -1
    std::vector<Side> sides_;
    int n_in_ = 0, top_k_ = 0;
    bool cpu_ = false, moves_ = true;
    bool feeding_ = false;   // between begin_feed and end_feed
    bool may_stream_ = false;
    bool streaming_ = false;   // ... of more than one chunk
    int64_t chunks_ = 0;       // ... those not begun
    int64_t pending_ = 0;      // the last window's rows, their picks uncounted
    int64_t since_ = 0;        // tokens since the last moves
    UseClock clock_;
    CpuRate rate_;
    ChunkOrder chunk_;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    std::unique_ptr<kernels::cpu::HostPin> pin_;
    kernels::cpu::MissJobs jobs_;
    std::vector<uint8_t> acts_;
};

}   // namespace lamina::core
