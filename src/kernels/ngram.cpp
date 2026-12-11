// src/kernels/ngram.cpp - the PLE n-gram hash and the table read (IQ4_NL, Q5_1, Q8_0 or BF16).
//
// See include/lamina/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "lamina/kernels/ngram.hpp"
#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/ngram/ple_reader.hpp"
#include "lamina/platform/direct_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+): a mapped table's rows asked for ahead (`will_need` below).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace lamina::kernels {

PleConsts ple_artifact_consts() {
    // Flash-Next's qwen4exp.ple.* keys, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  ngram_rows_test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
                                         20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
                                         20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {0,         20000003,  40000026,  60000059,  80000106,  100000165,
                                          120000228, 140000297, 160000374, 180000455, 200000548, 220000655,
                                          240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    c.eos = 248044;   // qwen4exp.ple.eos_token_id (the engine takes the model file's)
    return c;
}

std::string ple_consts_read(const GgufFile& meta, PleConsts& c) {
    const std::string p = "qwen4exp.ple.";
    std::vector<uint64_t> mult, vocab, offset;
    const bool any = meta.get(p + "layer_multipliers") != nullptr || meta.get(p + "head_vocab_sizes") != nullptr ||
                     meta.get(p + "head_offsets") != nullptr;
    if (!any) {   // a file before the converters wrote them: Flash-Next's alone
        const MetaValue* w = meta.get("qwen4exp.embedding_length");
        if (w != nullptr && w->is_int() && w->u != (uint64_t) NG_N_EMBD)
            return "the model names no PLE hash constants (" + p + "layer_multipliers, head_vocab_sizes, head_offsets)";
        c = ple_artifact_consts();
    } else {
        for (const char* k : {"ngram_size", "heads_per_ngram"}) {
            const MetaValue* v = meta.get(p + k);
            const uint64_t want = std::string(k) == "ngram_size" ? NGRAM_SIZE : HEADS_PER_NGRAM;
            if (v != nullptr && (!v->is_int() || v->u != want))
                return p + k + " is not " + std::to_string(want) + ", the hash's";
        }
        if (!meta.numbers(p + "layer_multipliers", &mult) || mult.size() < (size_t) NGRAM_SIZE)
            return p + "layer_multipliers: not " + std::to_string(NGRAM_SIZE) + " numbers";
        if (!meta.numbers(p + "head_vocab_sizes", &vocab) || vocab.size() < (size_t) PLE_N_HEADS)
            return p + "head_vocab_sizes: not " + std::to_string(PLE_N_HEADS) + " numbers";
        if (!meta.numbers(p + "head_offsets", &offset) || offset.size() < (size_t) PLE_N_HEADS)
            return p + "head_offsets: not " + std::to_string(PLE_N_HEADS) + " numbers";
        for (int i = 0; i < NGRAM_SIZE; ++i) c.mult[i] = mult[(size_t) i];
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // a row index is 32 bits (ngram_rows' out, the table's reads): every head's rows below 2^32
            if (vocab[(size_t) h] == 0 || offset[(size_t) h] + vocab[(size_t) h] > 0xffffffffull)
                return p + "head " + std::to_string(h) + "'s rows do not fit a 32-bit row index";
            c.vocab[h] = vocab[(size_t) h];
            c.offset[h] = offset[(size_t) h];
        }
        c.eos = ple_artifact_consts().eos;
    }
    if (const MetaValue* v = meta.get(p + "eos_token_id"); v != nullptr && v->is_int()) c.eos = (int64_t) v->u;
    return {};
}

namespace {

/// `mixed_n = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])` in uint64
uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

}   // namespace

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

void ple_dequant_row(int type, const uint8_t* row, float* out_row, int head_dim) {
    if (type == GgmlType::BF16) {
        for (int j = 0; j < head_dim; ++j) out_row[j] = lamina::bf16_to_fp32(lamina::read_u16(row + 2 * j));
        return;
    }
    const int bb = ple_row_bytes(type, 32);   // a block's bytes; the row's blocks of 32 in order
    for (int b = 0; b < head_dim / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * bb;
        float* out = out_row + b * 32;
        if (type == GgmlType::IQ4_NL) lamina::dequantize_iq4_nl(blk, out);
        else if (type == GgmlType::Q5_1) lamina::dequantize_q5_1(blk, out);
        else lamina::dequantize_q8_0(blk, out);
    }
}

std::string ple_table_shard(const std::vector<std::string>& shards) {
    for (const auto& path : shards) {
        try {
            if (GgufFile(path).find("per_layer_token_embd.weight") != nullptr) return path;
        } catch (const std::exception&) {}
    }
    return {};
}

// ---------------------------------------------------------------------------------------------------
struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    int type = GgmlType::IQ4_NL;   // a type ple_row_bytes takes
    int head_dim = PLE_HEAD_DIM;   // a row's values
    uint32_t row_bytes = PLE_ROW_BYTES_IQ4_NL;
    // Direct mode: the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    lamina::ngram::PleReader reader;
    // Ram mode: the table read into `ram_base` by `loader`; `ram` (the table's first row) valid once `ram_ready`
    std::string path;
    uint64_t table_offset = 0;
    uint8_t* ram_base = nullptr;
    uint64_t ram_bytes = 0;
    const uint8_t* ram = nullptr;
    std::atomic<bool> ram_ready{false}, cancel{false};
    std::thread loader;
    std::string ram_note;
    // the read-ahead slots: a token's rows in flight from the SSD (`via_reader`), else read at collect
    struct Ahead {
        bool pending = false, via_reader = false;
        uint32_t rows[PLE_N_HEADS] = {};
        uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
        lamina::ngram::PleReader::Ticket ticket;
    };
    Ahead aheads[PleTable::kAheadSlots];

    bool from_ram() const { return mode == PleIo::Ram && ram_ready.load(std::memory_order_acquire); }
    bool direct() const { return (mode == PleIo::Direct || mode == PleIo::Ram) && !from_ram(); }
    void load();
    void will_need(const uint32_t* ids, size_t n) const;
};

// A mapped table's rows asked for ahead of their reads, all at once: their pages come from the drive together where
// the reads would fault them in one at a time (16 a token: `gather`'s note below). A hint: a page it does not bring is
// faulted in by the read, so it cannot change a row. Nothing where the rows do not come through the mapping.
void PleTable::Impl::will_need(const uint32_t* ids, size_t n) const {
    if (data == nullptr || from_ram()) return;
#if defined(_WIN32)
    constexpr size_t kBatch = 4096;   // ranges a call (gather_batch's window)
    WIN32_MEMORY_RANGE_ENTRY ranges[kBatch];
    for (size_t a = 0; a < n; a += kBatch) {
        ULONG_PTR k = 0;
        for (size_t i = a; i < std::min(n, a + kBatch); ++i) {
            if (ids[i] >= n_rows) continue;   // read as zeros by `read_row`: no address to fetch
            ranges[k].VirtualAddress = (PVOID) (data + (size_t) ids[i] * row_bytes);
            ranges[k].NumberOfBytes = row_bytes;
            ++k;
        }
        if (k > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), k, ranges, 0);
    }
#else
    // madvise takes an address at the start of one of the system's pages: 4 KiB on x86-64, 16 or 64 KiB on some arm64
    // kernels, which refuse an address rounded to 4 KiB (EINVAL), so the row's first page by the system's size
    static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] >= n_rows) continue;
        const uintptr_t r0 = (uintptr_t) (data + (size_t) ids[i] * row_bytes);
        const uintptr_t p0 = r0 & ~(page - 1);
        (void) madvise((void*) p0, (size_t) (r0 + row_bytes - p0), MADV_WILLNEED);
    }
#endif
}

// The whole table in 8 MiB unbuffered reads, four in flight.  Pageable: locking it resident first (VirtualLock of
// 28.8 GB) faults in its pages under the process's working-set lock and stalled the startup's other threads ~8 s.
void PleTable::Impl::load() {
    using lamina::platform::DirectFile;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t a0 = table_offset & ~(uint64_t) (DirectFile::alignment() - 1);
    const uint64_t need = table_offset + n_rows * (uint64_t) row_bytes - a0;
    constexpr uint32_t kChunk = 8u << 20;
    constexpr int kDepth = 4;
    DirectFile f;
    std::string err;
    if (!f.open(path, err, kDepth)) {
        ram_note = "PLE table in RAM: " + err;
        std::fprintf(stderr, "lamina: %s\n", ram_note.c_str());
        return;
    }
    uint64_t next = 0, got = 0;
    int inflight = 0;
    bool ok = true;
    while (ok && !cancel.load() && (next < need || inflight > 0)) {
        while (ok && inflight < kDepth && next < need) {
            const uint32_t len = (uint32_t) std::min<uint64_t>(kChunk, ram_bytes - next);
            ok = f.submit(a0 + next, ram_base + next, len, next, err);
            next += len;
            ++inflight;
        }
        lamina::platform::Completion c[kDepth];
        const int k = ok ? f.wait(c, kDepth, -1) : 0;
        for (int i = 0; i < k; ++i) {
            if (c[i].tag == DirectFile::WAKE_TAG) continue;
            --inflight;
            ok = ok && c[i].ok;
            got += c[i].bytes;
        }
    }
    while (inflight > 0) {   // a failed or cancelled load still collects what it queued
        lamina::platform::Completion c[kDepth];
        const int k = f.wait(c, kDepth, -1);
        for (int i = 0; i < k; ++i)
            if (c[i].tag != DirectFile::WAKE_TAG) --inflight;
    }
    if (cancel.load()) return;
    if (!ok || got < need) {
        ram_note =
            "PLE table in RAM: the load failed" + (err.empty() ? std::string() : ": " + err) + "; rows stay on the SSD";
        std::fprintf(stderr, "lamina: %s\n", ram_note.c_str());
        return;
    }
    ram = ram_base + (table_offset - a0);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char buf[120];
    std::snprintf(buf, sizeof buf, "PLE table in RAM: %.1f GB in %.1f s", (double) need / 1e9, s);
    ram_note = buf;
    ram_ready.store(true, std::memory_order_release);
    std::fprintf(stderr, "lamina: %s\n", ram_note.c_str());
}

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() {
    close();
    delete impl_;
}

bool PleTable::open(const std::string& gguf_path, std::string& err) { return open(gguf_path, err, PleIoOptions{}); }

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.  A row's
    // width is the model's (n_embd / 16: the caller checks), whole blocks of 32, at most Flash-Next's.
    if (t->shape.size() != 2 || t->shape[0] == 0 || t->shape[0] % 32 != 0 || t->shape[0] > (uint64_t) PLE_HEAD_DIM) {
        err = "per_layer_token_embd.weight has " +
              (t->shape.size() != 2 ? std::to_string(t->shape.size()) + " dimensions"
                                    : "rows of " + std::to_string(t->shape[0]) + " values") +
              ", and the PLE's are rows of a multiple of 32 values, at most " + std::to_string(PLE_HEAD_DIM);
        close();
        return false;
    }
    if (ple_row_bytes((int) t->type) == 0) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not IQ4_NL, Q5_1, Q8_0 or BF16";
        close();
        return false;
    }
    impl_->type = (int) t->type;
    impl_->head_dim = (int) t->shape[0];
    impl_->row_bytes = (uint32_t) ple_row_bytes((int) t->type, impl_->head_dim);
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills its span - up to the next tensor or the end of the file, less the alignment padding -
    // which is what makes the whole arrangement checkable rather than assumed.  A wrong data offset would
    // leave a different remainder.  (The table fills ISTA's shard 2, unsloth's table shard and its engram files
    // alone; the shard 2 of unsloth's Dynamic 3.0 UD-Q4_K_XL holds other tensors too.)
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->row_bytes;
    uint64_t end = impl_->file->file_size() - impl_->file->data_start();
    for (const auto& o : impl_->file->tensors())
        if (o.offset > t->offset && o.offset < end) end = o.offset;
    const uint64_t have = end - t->offset;
    if (need > have || have - need >= impl_->file->alignment()) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu, but its span in the file is %llu B "
                      "(data_start %llu)",
                      (unsigned long long) impl_->n_rows, (int) impl_->row_bytes, (unsigned long long) need,
                      (unsigned long long) have, (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    if (io.mode == PleIo::Direct || io.mode == PleIo::Ram) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        impl_->path = gguf_path;
        impl_->table_offset = table_offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->row_bytes)) {
            close();
            return false;
        }
        impl_->n_rows = n_rows;
    } else {   // the mapping's page faults go through ntfs3's map of the file as the reader's reads do
        lamina::ngram::note_scattered(gguf_path, impl_->file->data_start() + t->offset, need);
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::close() {
    if (impl_->loader.joinable()) {
        impl_->cancel = true;
        impl_->loader.join();
    }
    impl_->ram_ready = false;
    impl_->cancel = false;
    impl_->ram = nullptr;
    if (impl_->ram_base != nullptr) {
        lamina::platform::DirectFile::free_aligned(impl_->ram_base);
        impl_->ram_base = nullptr;
    }
    impl_->reader.close();
    for (auto& a : impl_->aheads) a.pending = false;
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }

bool PleTable::start_ram_load(std::string& err) {
    using lamina::platform::DirectFile;
    if (impl_->mode != PleIo::Ram || impl_->ram_base != nullptr) return true;
    const uint64_t a0 = impl_->table_offset & ~(uint64_t) (DirectFile::alignment() - 1);
    const uint64_t end = impl_->table_offset + impl_->n_rows * (uint64_t) impl_->row_bytes;
    impl_->ram_bytes = (end - a0 + DirectFile::alignment() - 1) / DirectFile::alignment() * DirectFile::alignment();
    impl_->ram_base = (uint8_t*) DirectFile::alloc_aligned((size_t) impl_->ram_bytes);
    if (impl_->ram_base == nullptr) {
        err = "PLE table in RAM: " + std::to_string(impl_->ram_bytes >> 20) + " MiB could not be allocated";
        return false;
    }
    impl_->loader = std::thread([m = impl_] { m->load(); });
    return true;
}

bool PleTable::ram_ready() const { return impl_->from_ram(); }
void PleTable::wait_ram_load() {
    if (impl_->loader.joinable()) impl_->loader.join();
}
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
int PleTable::head_dim() const { return impl_->head_dim; }

void PleTable::read_row(uint32_t row, float* out) const {
    if (impl_->from_ram()) {
        if (row >= impl_->n_rows) std::memset(out, 0, (size_t) impl_->head_dim * sizeof(float));
        else ple_dequant_row(impl_->type, impl_->ram + (size_t) row * impl_->row_bytes, out, impl_->head_dim);
        return;
    }
    if (impl_->direct() && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out, 0, (size_t) impl_->head_dim * sizeof(float));
            return;
        }
        ple_dequant_row(impl_->type, raw, out, impl_->head_dim);
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out, 0, (size_t) impl_->head_dim * sizeof(float));
        return;
    }
    ple_dequant_row(impl_->type, impl_->data + (size_t) row * impl_->row_bytes, out, impl_->head_dim);
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->direct()) {
        std::vector<uint8_t> raw(n * impl_->row_bytes);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i)
            ple_dequant_row(impl_->type, raw.data() + i * impl_->row_bytes, out + i * impl_->head_dim, impl_->head_dim);
        return true;
    }
    // A mapped table not in the file cache serves this loop as serial demand faults, a random page at a time (16 a
    // token), with only layer 0 to hide a prompt's first chunk behind: the next window's pages are asked for in one
    // go while this window is read (upstream 62497bff; a hint, an unfetched page is faulted by the read).
    constexpr size_t kWin = 4096;   // rows a window
    impl_->will_need(rows, std::min(n, kWin));
    for (size_t w = 0; w < n; w += kWin) {
        if (w + kWin < n) impl_->will_need(rows + w + kWin, std::min(n, w + 2 * kWin) - (w + kWin));
        const size_t e = std::min(n, w + kWin);
        for (size_t i = w; i < e; ++i) read_row(rows[i], out + i * impl_->head_dim);
    }
    return true;
}

void PleTable::ahead(int slot, const uint32_t* rows16) {
    if (slot < 0 || slot >= kAheadSlots) return;
    Impl::Ahead& a = impl_->aheads[slot];
    if (a.pending && a.via_reader) {   // the slot's earlier rows (a draft the window left out): long since read
        std::string err;
        (void) impl_->reader.collect(a.ticket, err);
    }
    std::memcpy(a.rows, rows16, sizeof a.rows);
    a.via_reader = impl_->direct() && impl_->reader.is_open();
    if (a.via_reader) a.ticket = impl_->reader.issue(a.rows, PLE_N_HEADS, a.raw);
    else impl_->will_need(a.rows, PLE_N_HEADS);   // a mapped table's rows, read by ahead_collect
    a.pending = true;
}

bool PleTable::ahead_holds(int slot, const uint32_t* rows16) const {
    if (slot < 0 || slot >= kAheadSlots) return false;
    const Impl::Ahead& a = impl_->aheads[slot];
    return a.pending && std::memcmp(a.rows, rows16, sizeof a.rows) == 0;
}

bool PleTable::ahead_collect(int slot, float* out, std::string& err) {
    if (slot < 0 || slot >= kAheadSlots || !impl_->aheads[slot].pending) {
        err = "PleTable::ahead_collect: slot " + std::to_string(slot) + " holds no rows";
        return false;
    }
    Impl::Ahead& a = impl_->aheads[slot];
    a.pending = false;
    if (!a.via_reader) {
        for (int h = 0; h < PLE_N_HEADS; ++h) read_row(a.rows[h], out + (size_t) h * impl_->head_dim);
        return true;
    }
    if (!impl_->reader.collect(a.ticket, err)) return false;
    for (int h = 0; h < PLE_N_HEADS; ++h)
        ple_dequant_row(impl_->type, a.raw + (size_t) h * impl_->row_bytes, out + (size_t) h * impl_->head_dim,
                        impl_->head_dim);
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->from_ram()) return "ple io: " + impl_->ram_note;
    if (impl_->mode == PleIo::Mmap || !impl_->reader.is_open()) return {};
    const lamina::ngram::ReaderStats& s = impl_->reader.stats();
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests,
                  s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0, (unsigned long long) s.reads,
                  (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99), s.wait_us / 1000.0,
                  s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    return buf;
}

}   // namespace lamina::kernels
