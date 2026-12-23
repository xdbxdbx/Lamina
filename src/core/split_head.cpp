// src/core/split_head.cpp - see include/lamina/core/split_head.hpp.
#include "lamina/core/split_head.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/graph_capture.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include <chrono>

namespace lamina::core {
namespace {}   // namespace

SplitHead::~SplitHead() {
    if (dev_ < 0) return;
    const OnDevice scope(dev_);
    if (s_ != nullptr) cudaStreamSynchronize(s_);   // its last part done before the owners give back what they hold
}

bool SplitHead::init(int device, const NativeHead& head, int head_device, int64_t n_in, int64_t n_vocab, int64_t split,
                     int max_t, std::string& err) {
    if (split <= 0 || split >= n_vocab || max_t < 1 || max_t > lamina::kernels::kVerifyMaxT || head.rows() != n_vocab) {
        err = "split head: bad arguments";
        return false;
    }
    max_t_ = max_t;
    n_in_ = n_in;
    split_ = split;
    rows_ = n_vocab - split;
    type_ = head.type();
    const uint64_t row = head.row_bytes();
    bytes_ = row * (uint64_t) rows_;
    OnDevice scope(device);
    if (!scope.ok) {
        err = "split head: " + device_refused(device);
        return false;
    }
    const unsigned pm = cudaHostAllocPortable | cudaHostAllocMapped;
    const size_t T = (size_t) max_t;
    cudaError_t e = cudaSuccess;
    const char* step = nullptr;
    auto run = [&](const char* what, cudaError_t r) {
        if (e == cudaSuccess && r != cudaSuccess) {
            e = r;
            step = what;
        }
    };
    run("context", cudaFree(nullptr));
    // (an owner whose step fails leaves that step's error as the thread's last)
    auto made = [&](const char* what, bool ok) { run(what, ok ? cudaSuccess : cudaGetLastError()); };
    made("stream", s_.create(cudaStreamNonBlocking));
    made("its rows", w_.alloc(bytes_));
    // from the main GPU's copy: through host memory where the cards have no peer access, a copy out and one in
    run("its rows",
        cudaMemcpyPeer(w_, device, (const uint8_t*) head.weights() + (uint64_t) split * row, head_device, bytes_));
    run("its rows", cudaDeviceSynchronize());
    made("buffers", mixed_.alloc(T * (size_t) n_in * 4) && out_.alloc(T * (size_t) rows_ * 4) &&
                        xq_.alloc(lamina::kernels::native_q8_1_bytes((int) n_in, max_t)) &&
                        xil_.alloc(lamina::kernels::native_q8_1_il_bytes((int) n_in, max_t)) &&
                        scratch_.alloc(lamina::kernels::argmax_rows_scratch_bytes(max_t)));
    // (on the head's stream, which its kernels read the scratch on: the legacy stream's zeroing is not ordered with it)
    run("buffers", cudaMemsetAsync(scratch_, 0, lamina::kernels::argmax_rows_scratch_bytes(max_t), s_));
    run("buffers", cudaStreamSynchronize(s_));
    made("mapped", h_in_.alloc(T * (size_t) n_in * 4, pm) && h_hand_.alloc(64, pm) && h_done_.alloc(64, pm) &&
                       h_idx_.alloc(T * 4 + 64, pm) && h_val_.alloc(T * 4 + 64, pm) && h_bad_.alloc(T * 4 + 64, pm) &&
                       h_logits_.alloc(T * (size_t) rows_ * 4, pm));
    if (e != cudaSuccess) {
        err = std::string("split head: ") + step + ": " + cudaGetErrorString(e);
        return false;
    }
    *h_hand_.as<uint32_t>() = 0;
    *h_done_.as<uint32_t>() = 0;
    dev_ = device;   // on() from here
    return true;
}

// One window's part: the input from mapped memory, quantized as the main GPU's head does, the rows' projection, the
// per-token argmax (and logit) to mapped memory, the count raised.
bool SplitHead::capture(int T, bool logits, std::string& err) {
    using namespace lamina::kernels;
    if (exec_[T][logits] != nullptr) return true;
    const auto record = [&] {
        float *mixed = mixed_.as<float>(), *out = out_.as<float>();
        uint8_t *xq = xq_.as<uint8_t>(), *xil = xil_.as<uint8_t>();
        copy_from_mapped(mixed, src_ != nullptr ? src_ : h_in_.as<const float>(), (int64_t) T * n_in_, s_);
        head_argmax(type_, w_, rows_, mixed, n_in_, T, xq, xil, out, scratch_.as<uint8_t>(), h_idx_.as<int32_t>(),
                    h_val_.as<float>(), h_bad_.as<uint32_t>(), s_, tensor_cores_);
        if (logits) copy_from_mapped(h_logits_.as<float>(), out, (int64_t) T * rows_, s_);
        mapped_bump(h_done_.as<uint32_t>(), s_);
        return true;
    };
    return capture_graph(s_, exec_[T][logits], "split head: a window of " + std::to_string(T) + " rows", err, record);
}

bool SplitHead::capture_all(std::string& err) {
    OnDevice scope(dev_);
    for (int T = 1; T <= max_t_; ++T)
        for (const bool logits : {false, true})
            if (!capture(T, logits, err)) return false;
    return true;
}

bool SplitHead::submit(int T, bool logits, std::string& err) {
    if (T < 1 || T > max_t_) {
        err = "split head: window size out of range";
        return false;
    }
    OnDevice scope(dev_);
    if (!capture(T, logits, err)) return false;
    if (cudaGraphLaunch(exec_[T][logits], s_) != cudaSuccess) {
        err = std::string("split head: launch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(s_);   // submit now
    return true;
}

// how long the head's part on the other card may take before it is given up
enum : int { kPartTimeoutS = 5 };

bool SplitHead::wait(uint32_t n, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    while (*h_done_.as<volatile uint32_t>() < n) {
        platform::cpu_relax();
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(kPartTimeoutS)) {
            OnDevice scope(dev_);
            err = std::string("split head: its part never finished (") + cudaGetErrorString(cudaStreamQuery(s_)) + ")";
            return false;
        }
    }
    platform::device_load_fence();   // (its results, read after the count)
    return true;
}

}   // namespace lamina::core
