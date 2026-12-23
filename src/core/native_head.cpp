#include "lamina/core/native_head.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/slice_read.hpp"

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <exception>
#include <utility>

namespace lamina::core {
namespace {

constexpr int64_t kHeadRowValues = 256;   // a head row's values a multiple of it: every format's super-block

}   // namespace

void head_argmax(int type, const void* weights, int64_t rows, const float* x, int64_t n_in, int T, void* xq, void* xil,
                 float* logits, void* scratch, int32_t* idx, float* val, uint32_t* nonfinite, void* stream,
                 bool tensor_cores) {
    using namespace lamina::kernels;
    if (T >= 2) {
        native_quantize_q8_1_il(x, xq, xil, (int) n_in, T, stream);
        native_mmvq_il(type, weights, xq, xil, logits, (int) n_in, (int) rows, T, stream, tensor_cores);
    } else {
        native_quantize_q8_1(x, xq, (int) n_in, T, stream);
        native_mmvq(type, weights, xq, logits, (int) n_in, (int) rows, T, stream);
    }
    argmax_rows(logits, T, (int) rows, scratch, idx, stream, val, nonfinite);
}

namespace {
// a tensor's shape as "4096 x 151936"
std::string shape_text(const lamina::TensorInfo& t) {
    std::string out;
    for (const uint64_t d : t.shape) out += (out.empty() ? "" : " x ") + std::to_string(d);
    return out;
}
}   // namespace

std::string NativeHead::problem(const lamina::GgufModel& model, int64_t n_in) {
    size_t at = 0;
    const lamina::TensorInfo* t = model.find("output.weight", &at);
    if (t == nullptr) return "output.weight is missing";
    if (n_in <= 0 || n_in > INT_MAX || n_in % kHeadRowValues != 0)
        return "native head: the model's width, " + std::to_string(n_in) + ", is not a multiple of " +
               std::to_string(kHeadRowValues);
    if (!lamina::kernels::native_mmvq_supported((int) t->type))
        return std::string("native head: output.weight is ") + t->type_name() +
               ", a type the GPU head does not read (llama-quantize's --leave-output-tensor leaves it so)";
    if (t->shape.size() != 2 || t->shape[0] != (uint64_t) n_in || t->shape[1] == 0 || t->shape[1] > INT_MAX)
        return "native head: output.weight is " + shape_text(*t) + ", not " + std::to_string(n_in) +
               " x the vocabulary";
    if (!model.in_bounds(*t, at)) return "native head: output.weight's data runs past the end of its file";
    return {};
}

bool NativeHead::keep_rows(int64_t rows, std::string& err) {
    if (!loaded() || rows <= 0 || rows >= n_out_) {
        err = "native head: keep_rows out of range";
        return false;
    }
    const uint64_t bytes = (uint64_t) rows * row_bytes();
    DeviceBuffer w;
    const cudaError_t e = w.alloc(bytes) ? cudaMemcpy(w, weights_, bytes, cudaMemcpyDeviceToDevice) : w.refusal();
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head: keep_rows: " + std::string(cudaGetErrorString(e));
        return false;
    }
    weights_ = std::move(w);
    bytes_ = bytes;
    n_out_ = (int) rows;
    return true;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    if (loaded()) {
        err = "native head is already loaded";
        return false;
    }
    try {
        const lamina::GgufModel model(shards);
        err = lamina::check_architecture(model.shard(0));
        if (!err.empty()) return false;
        if (err = problem(model, n_in); !err.empty()) return false;
        size_t at = 0;
        const lamina::TensorInfo* tensor = model.find("output.weight", &at);
        const lamina::GgufFile& gguf = model.shard(at);
        if (tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: output.weight has " + std::to_string(tensor->shape[1]) + " rows, the caller's " +
                  std::to_string(n_out);
            return false;
        }
        const uint64_t bytes = lamina::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        DeviceBuffer weights;
        if (!weights.alloc(bytes)) {
            err = std::string("native head upload: ") + cudaGetErrorString(weights.refusal());
            return false;
        }
        lamina::platform::FileAt file;
        if (!file.open(gguf.path(), false, err) ||
            !upload_files({{weights.get(), &file, gguf.data_start() + tensor->offset, bytes}}, "native head upload",
                          err))
            return false;
        weights_ = std::move(weights);
        bytes_ = bytes;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

// ======================================= THE NATIVE EMBEDDING =======================================

std::string NativeEmbed::problem(const lamina::GgufModel& model, int64_t n_embd, int64_t n_vocab) {
    const lamina::TensorInfo* t = model.find("token_embd.weight");
    if (t == nullptr) return "native embedding: token_embd.weight is missing";
    if (t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab)
        return "native embedding: token_embd.weight is " + shape_text(*t) + ", not " + std::to_string(n_embd) + " x " +
               std::to_string(n_vocab);
    if (!lamina::kernels::iq_embed_supported((int) t->type, n_embd))
        return std::string("native embedding: token_embd.weight is ") + t->type_name() +
               ", a type the GPU embedding does not read";
    return {};
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, int threads,
                       bool uncached, std::string& err) {
    try {
        const lamina::GgufModel model(shards);
        if (err = problem(model, n_embd, n_vocab); !err.empty()) return false;
        size_t at = 0;
        const lamina::TensorInfo* t = model.find("token_embd.weight", &at);
        const lamina::GgufFile& gguf = model.shard(at);
        row_ = lamina::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        void* h = nullptr;
        if (cudaHostAlloc(&h, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            if (!vram_.alloc(bytes_) ||
                cudaMemcpy(vram_, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                vram_.reset();
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB, nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "lamina: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = vram_.get();
        } else {
            host_.reset(h);
            // read in pieces on several threads (a copy out of the mapping takes its page faults one at a time)
            const std::vector<lamina::platform::SliceRun> run{
                {gguf.path(), gguf.data_start() + t->offset, bytes_, 0, bytes_, 1, 0}};
            const uint64_t piece = uncached ? lamina::platform::kUncachedPiece : lamina::platform::kCachedPiece;
            uint8_t* table = host_.as<uint8_t>();
            if (!lamina::platform::read_slices(run, threads, uncached, piece, [table](int) { return table; }, err)) {
                err = "native embedding: " + err;
                return false;
            }
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    lamina::kernels::iq_embed_rows(type_, dev_, row_, n_vocab_, tokens, n_tok, n_embd_, out, stream);
}

}   // namespace lamina::core
