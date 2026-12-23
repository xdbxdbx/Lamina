// src/program/options.cpp - the engine's options as the help lists them (options.hpp).
#include "lamina/program/options.hpp"

#include <cstring>

namespace lamina::program {

namespace {

constexpr unsigned C = kListCommon, S = kListServed;

}   // namespace

const std::vector<OptionHelp>& engine_options() {
    static const std::vector<OptionHelp> table = {
        {"", "", 0, "The model's files"},
        {"--native", "MODEL.gguf", C,
         "the model's GGUF (lamina: -m; --model on the other paths); its architecture selects the engine, and the "
         "other shards are found by name"},
        {"--ple-gguf", "PATH", S,
         "Flash-Next: the per-layer embedding table from another GGUF, such as one of unsloth's engram tables "
         "(default: the model's shard that holds it)"},
        {"--ple-io", "direct|ram|mmap", S,
         "Flash-Next: read the embedding table directly from disk (default), copy it to RAM, or memory-map it. RAM "
         "uses the table's full size and may slow generation"},
        {"--no-file-cache", "", S,
         "read expert or model data without keeping a second copy in the OS file cache; starts then reread the disk. "
         "--file-cache restores the default"},
        {"--load-threads", "N", S, "Inkling 2: the threads that read the model file (default 8)"},

        {"", "", 0, "GPUs"},
        {"--gpu", "CARD[,key=value...]", C,
         "a GPU and optional settings; repeat in role order. CARD may be a unique name, UUID prefix, PCI bus id, "
         "nvidia-smi index, or auto. Later cards hold expert tiers, split layers, or Inkling context cells"},
        {"", "", 0,
         "Card settings: --gpu CARD,key=value,... or {\"id\": CARD, \"key\": \"value\"} in a config. Sizes are binary "
         "(8G, 700M); times include a unit (55us, 1.5ms, 1s)"},
        {"cache=auto|SIZE|N", "", C | S,
         "VRAM for experts: all but reserve (auto, default), a size such as 22G, or on the first card a slot count"},
        {"reserve=SIZE", "", C | S, "VRAM left free for the desktop, drivers and temporary engine buffers"},
        {"vram-only=SIZE|auto", "", C | S,
         "Flash-Next: keep this much of the expert set only in VRAM when RAM cannot hold another copy"},
        {"prefetch=SIZE", "", C | S,
         "Flash-Next tier: VRAM used to prefetch likely experts while the RAM link is idle"},
        {"clocks=MIN-MAX/MEM", "", C | S,
         "graphics and memory clocks in MHz while the engine works; 0 keeps the driver's setting. Requires "
         "administrator rights (root on Linux)"},
        {"sleep=TIME", "", C | S,
         "Flash-Next tier: sleep when the CPU can replace it within TIME, saving idle power at some cost to speed"},
        {"layers=A-B", "", C | S,
         "Inkling 2, a later card: it runs those layers (6-17) with their weights and their part of the context"},
        {"--p2p", "auto|off|RULES", C,
         "GPU peer access: auto (default) tests each pair, off routes copies through host memory, and comma-separated "
         "CARD+CARD=MODE rules override individual pairs. lamina check shows the selected modes"},

        {"", "", 0, "The tiers and the CPU"},
        {"--warm-ms", "N", S,
         "Hy4-flash, and Gemma 4 and Mistral 5 Nano over two or more GPUs: a request after a pause of a second or "
         "more runs a low-priority kernel on each GPU whose clocks are not locked for N ms, so that their clocks are "
         "up (default 500; 0: off)"},
        {"--clocks-hold", "TIME", S,
         "Flash-Next, Inkling 2, Gemma 4 and Mistral 5 Nano: keep card clock locks this long after a request "
         "(defaults: 5s; the others 1s)"},
        {"--clocks-lead", "TIME", S,
         "Flash-Next: request clock locks this long before prompt processing ends (default: at the last chunk)"},
        {"--tier-min", "SIZE", S,
         "Flash-Next: a layer's missed experts from which the tiers take their shares (default 4M; below it the CPU "
         "is quicker than their ~100 us round trip)"},
        {"--no-tier-adapt", "", S,
         "Flash-Next: the tiers keep the experts the start placed, while the main GPU's go on adapting "
         "(--tier-adapt: every card adapts, the default)"},
        {"--head-split", "F", S,
         "Flash-Next: share of the output head run on the first tier (default auto; 0: all on the main GPU)"},
        {"--pcie-frac", "F", S,
         "Flash-Next: share of uncached experts read by the main GPU over PCIe instead of computed on the CPU "
         "(default auto)"},
        {"--pcie-mode", "kernel|dma|direct", S,
         "Flash-Next: how that share reaches the main GPU: a copy kernel in the window's graph (the default), the "
         "copy engine, or the expert kernels reading the RAM"},
        {"--pool-workers", "N", S,
         "CPU expert workers (default 0: one per physical core, minus Flash-Next's GPU-driving core; --cpu-threads "
         "on the other paths)"},
        {"--expert-split", "0|1", S,
         "Mistral 5 Nano on several cards: the first runs every layer, all of them each layer's routed experts (1), "
         "in place of some of the layers a card (0, the default)"},
        {"--ram-experts", "auto|cpu|gpu", S,
         "Gemma 4 and Mistral 5 Nano: what computes the experts the cards do not hold while generating: the CPU, or "
         "their card, copying them over its link (auto, the default: the CPU unless the link is much faster)"},
        {"--ram-moves", "0|1", S,
         "Gemma 4 and Mistral 5 Nano: the cards' experts follow the text, its most used ones trading places with the "
         "least used (1, the default); 0: those the load placed stay"},
        {"--ram-stream", "0|1", S,
         "Gemma 4 and Mistral 5 Nano on several cards: a long prompt reads all of a layer's experts in RAM over the "
         "card's link, so the cards work on it at once (1, the default, where at most a quarter of the experts are "
         "in RAM); 0: only those it uses, which takes less VRAM"},

        {"", "", 0, "The context"},
        {"--max-context", "N|auto", C | S,
         "context length in tokens; auto chooses the model's trained limit or the longest that fits, depending on "
         "the engine. An explicit value that cannot fit is refused (--ctx on Qwen3.6 and Qwen3.8-27B)"},
        {"--kv", "FORMAT", C | S,
         "K/V cache format. Smaller formats use less VRAM and trade some precision: Flash-Next supports fp16, int8, "
         "k8v4 and q4_0; other engines support fp16 and q8_0"},
        {"--kv-grow", "", C | S,
         "allocate K/V cache as the context grows (default); --no-kv-grow allocates the full context at startup"},
        {"--rope-scaling", "none|linear|yarn", S,
         "Flash-Next: rotary positions for a context past the trained 262,144 tokens, as llama.cpp computes them "
         "(default none); fixed for the run, so the output changes at every length"},
        {"--rope-scale", "F", S, "Flash-Next: the context's extension factor (2: 524,288 tokens)"},
        {"--rope-freq-base", "N", S, "Flash-Next: the rotation base (0, the default: the file's rope.freq_base)"},
        {"--rope-freq-scale", "F", S, "Flash-Next: the frequency scale (0, the default: 1 / --rope-scale)"},
        {"--yarn-orig-ctx", "N", S, "Flash-Next: YaRN's trained context (0, the default: 262,144)"},
        {"--yarn-ext-factor", "F", S, "Flash-Next: YaRN's extrapolation mix (below 0, the default: 1 for yarn)"},
        {"--yarn-attn-factor", "F", S, "Flash-Next: YaRN's attention factor (default 1)"},
        {"--yarn-beta-fast", "F", S, "Flash-Next: YaRN's fast correction bound (default 32)"},
        {"--yarn-beta-slow", "F", S, "Flash-Next: YaRN's slow correction bound (default 1)"},

        {"", "", 0, "Prompts"},
        {"--prefill", "N|auto", C | S,
         "prompt chunk size in tokens; larger chunks read long prompts faster but need more VRAM. auto chooses a "
         "size that fits; 0 uses the generation path (--chunk on Qwen3.6 and Qwen3.8-27B)"},
        {"--feed-max", "N", S,
         "Flash-Next: process prompt additions up to N tokens through verify windows, avoiding the batched path's "
         "fixed cost (default auto)"},
        {"--prompt-shift", "F", S,
         "Flash-Next with a tier: in prompt chunks of 8K tokens or more the first tier also computes the likeliest "
         "share F (0-1) of each layer's experts the main GPU holds (default 0)"},
        {"--prompt-split", "L[,M]", S,
         "Flash-Next: pipeline long prompts across tiers from layer L, or across three stages with L,M (default 0: "
         "off). Uses pinned RAM and temporarily borrows tier cache VRAM"},
        {"--prompt-split-from", "N", S,
         "Flash-Next with --prompt-split: a prompt part of N tokens or more that fits one chunk is read as two halves "
         "through the stages (default 0: in one chunk)"},
        {"--prompt-tiers", "N", S,
         "Flash-Next: number of tiers that compute their own experts during prompts (default 1)"},
        {"--no-prefill-borrow", "", S,
         "Flash-Next: the prompt path's buffers keep VRAM of their own instead of borrowing the expert caches' last "
         "slots while a prompt runs: fewer experts in VRAM, nothing to refill after a prompt"},
        {"--no-warmup", "", S,
         "Flash-Next, Qwen3.6 and Qwen3.8-27B, --serve: no warm-up before the engine is ready: a quicker start, and "
         "the first request loads the prompt path's kernels"},

        {"", "", 0, "Drafts"},
        {"--drafter", "FILE", C | S,
         "a compatible external drafter. Lamina also discovers supported MTP, DSpark and DFly2 files beside the "
         "model; models with a built-in MTP block use it by default. Earlier names: --mtp, --dspark, --dfly"},
        {"--spec", "T", C | S,
         "Flash-Next: verify windows of up to T tokens, the last one and T-1 drafts (2-8, default 4; 6 with a DFlash2 "
         "drafter): every further token routes its own experts"},
        {"--spec-min-p", "P", S,
         "stop drafting when the drafts' joint probability falls below P, on Flash-Next's path a draft's own, on "
         "Mistral 5 Nano's a sampled request's alone (default 0.5; Qwen3.6, Qwen3.8-27B and Hy4-flash: 0; not Gemma 4)"},
        {"--spec-lookup", "N", S,
         "where the text's last N tokens or more occurred before, up to 7 of the tokens that followed there are the "
         "window's drafts (prompt lookup; default 16; 0: off)"},
        {"--mtp-window", "N", S,
         "Flash-Next: the context cells the draft layer attends to (default 32768; 0: every cell)"},
        {"--drafts-per-step", "N", S,
         "maximum drafts per step: 0-7 for built-in MTP and Inkling 2, or 0-5 for Hy4-flash with DFly2. Default 0 "
         "except Inkling 2 (7), Gemma 4 (3) and Mistral 5 Nano (2)"},
        {"--draft-vocab", "N", S,
         "Qwen3.6, Qwen3.8-27B and Mistral 5 Nano: the draft head scores the first N token ids and the special tokens "
         "(default: all), every token again while the text's last 32 hold one outside those (Mistral 5 Nano: more "
         "than 4): quicker drafts in English, code and tool calls"},
        {"--dspark-reach", "N", S,
         "Inkling 2: the context cells the drafter's layer without a window keeps, 4.5 KiB each (default 131,072; "
         "32,768 with experts in RAM; no more than a set --max-context)"},
        {"--no-mtp", "", S,
         "Hy4-flash: the file's MTP block left out (no drafts without --drafter; 3.6 GiB of RAM saved). Flash-Next: "
         "a model file's own MTP block (Qwen4-35B-A3B's) drafts nothing (~0.6 GiB of VRAM saved)"},

        {"", "", 0, "The prompt cache (--serve)"},
        {"--prompt-cache", "N", S,
         "the checkpoints of the sequence state each conversation keeps in RAM, so that a request continues from the "
         "longest start of its prompt the engine holds (default 16; 0: off)"},
        {"--prompt-cache-every", "N", S,
         "the checkpoints' interval inside a long prompt, in whole chunks (default 16384; Hy4-flash: 8192, at each "
         "multiple inside a chunk)"},
        {"--conversation-cache-mib", "MIB", S,
         "RAM for parked conversations, including K/V and checkpoints (default 16384; 0: none). Least recently used "
         "conversations leave first (--park-mib on Hy4-flash)"},
        {"--conversation-cache-slots", "N", S, "such conversations at most (default 0: as many as fit)"},
        {"--conversation-cache-min-tokens", "N", S, "a shorter conversation is not kept (default 1024)"},
        {"--ram-reserve-mib", "MIB", S,
         "keep at least this much system RAM free by evicting parked conversations (default 6144; 0: no reserve)"},
        {"--conversation-spill-dir", "DIR", S,
         "store parked conversations that do not fit in RAM under this folder (default: disabled)"},
        {"--conversation-spill-mib", "MIB", S,
         "those files' size at most (default: 32 GiB or a quarter of the disk's free space, the less; never its last "
         "4 GiB free; 0: none)"},
        {"--park-vram", "0|1", S,
         "Inkling 2: a parked conversation's K and V stay on the cards until the VRAM is needed (1, the default; not "
         "with experts in RAM); 0: to RAM at once"},

        {"", "", 0, "The experts"},
        {"--expert-profile", "P", C | S,
         "Flash-Next, Hy4-flash and Inkling 2: builtin expert ranking or a profile file used to fill the GPUs"},
        {"--adapt-every", "N", S,
         "Flash-Next: every N verify rounds the GPUs swap in the conversation's most routed experts they lack "
         "(default 1); 0 (Hy4-flash too): the start's placement stays, and every run writes the same output"},
        {"--adapt-swaps", "N", S, "Flash-Next: an update's moves at most (default 96)"},
        {"--adapt-decay", "F", S,
         "Flash-Next: the share of the routing counts kept after an update, between 0 and 1 (default 0.7)"},
        {"--deterministic-adapt", "", S,
         "Flash-Next: each update settled before the next, so that runs repeat bitwise while the GPUs adapt "
         "(a little slower)"},
        {"--arena-place", "", S,
         "Flash-Next and Hy4-flash: measure RAM regions and move CPU experts out of slower ones; adds 2-5 seconds "
         "to startup and is off by default (--no-arena-place)"},
        {"--arena-pin", "G", S,
         "Hy4-flash: GiB of the experts' RAM pinned (default auto: under Windows half the RAM less 7 GiB, the most "
         "its driver pins; elsewhere all): a pinned expert streams to a GPU over twice as fast, and the start takes "
         "longer"},
        {"--ssd-keepalive", "", S,
         "Hy4-flash: keep the Engram drive active to avoid first-read stalls on affected SSDs (off by default; "
         "--no-ssd-keepalive)"},
        {"--hc-q8", "", S,
         "Flash-Next: the hyper-connection projections in 8 bits only (the default: 644 MiB of VRAM, read ~30% "
         "faster); --no-hc-q8: BF16 copies, 1.27 GiB"},
        {"--expert-math", "fast|exact", S,
         "Flash-Next: the GPUs' expert arithmetic: fast (the default, llama.cpp's CUDA kernels') or exact (K-quant "
         "files: the CPU's, so the output does not depend on where an expert is computed; slower, for tests)"},
        {"--expert-vram", "G", S,
         "GiB of VRAM for routed experts; experts that do not fit run from RAM or on the CPU, depending on the engine"},
        {"--hybrid-rows", "N", S,
         "Qwen3.6 with experts in RAM: a prompt chunk of more rows streams its experts to the GPU, a smaller batch "
         "runs them from the VRAM slots and the CPU (default 128, at least 8)"},

        {"", "", 0, "Control vectors (Qwen3.8-Flash-Next)"},
        {"--control-vector", "F[,F]", S,
         "a control vector in llama.cpp's GGUF format (direction.<layer> tensors), applied to every hyper-connection "
         "stream after each layer at scale 1 (several files add up)"},
        {"--control-vector-scaled", "F:S[,F:S]", S, "the same at scale S"},
        {"--control-vector-layer-range", "A B", S, "the layers it applies after, inclusive (default 1 to the last)"},
        {"--cvec-mode", "add|project", S,
         "add the scaled direction (default, llama.cpp-compatible), or project that direction out"},
        {"--cvec-dir", "per-layer|single:L", S,
         "project: each layer's own direction (the default), or layer L's in every layer"},

        {"", "", 0, "LoRA adapters (Qwen3.6-35B-A3B and Qwen3.8-27B)"},
        {"--lora", "F[,F]", S, "GGUF LoRA adapters, each loaded at scale 1"},
        {"--lora-scaled", "F:S[,F:S]", S, "the same at scale S (the scale after the last colon)"},
        {"--lora-init-without-apply", "", S,
         "the adapters loaded at scale 0: a request's \"lora\" or POST /lora-adapters sets their scales"},

        {"", "", 0, "Layer splits and batch slots"},
        {"--layer-split", "LIST", S,
         "Qwen3.6 and Qwen3.8-27B: layer counts per GPU, such as 26,38. Inkling 2: DEV:A-B, or 0 to keep layers on "
         "the first GPU and overflow experts to RAM"},
        {"--batch-mtp", "", S,
         "Qwen3.6, Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next: use MTP drafts for every parallel session"},
        {"--kv-pool-tokens", "N", S,
         "Qwen4-35B-A3B and Qwen3.8-Flash-Next with parallel sessions: the K/V they hold together, at most one session's "
         "for N tokens beside the others' least (default 0: what one stream can reach; at least --max-context)"},

        {"", "", 0, "Hy4-flash"},
        {"--prefill-min", "N", S,
         "a prompt part shorter than N tokens goes through the decode's forwards (default 24)"},
        {"--prefill-pass", "N", S,
         "process long-prompt chunks of up to N rows with the main GPU and tiers in parallel (default 16384; 0: off)"},
        {"--prefill-lend", "N", S,
         "an answer that has run N tokens lends the prompt path's buffers on the main GPU to its expert "
         "slots until the next prompt part (default 0: off)"},
        {"--tier-doorbell", "", S,
         "queue tier work behind host-signaled doorbells (off by default; intended for measurements)"},

        {"", "", 0, "Inkling 2 Mini"},
        {"--layer-split-back", "N", S,
         "move the last N loop applications from a split-layer GPU back to the first GPU (default 0)"},
        {"--cell-spread", "N", S,
         "spread context cells evenly across their GPUs from N tokens onward (default 0: when the first GPU fills)"},
        {"--prefill-max", "N", S,
         "the rows a long prompt's chunk grows to while the free VRAM holds its larger buffers (default "
         "4096: 2.3 GiB more; at most --prefill: fixed chunks)"},

        {"", "", 0, "Set from the --gpu cards (CUDA numbers)"},
        {"--stage-gpus", "LIST", 0,
         "Qwen3.6, Qwen3.8-27B, Gemma 4 and Mistral 5 Nano: the layer split's GPUs, the cards in their order"},
        {"--stage-reserve-mib", "R[,R]", 0,
         "Qwen3.6, Qwen3.8-27B, Gemma 4 and Mistral 5 Nano: those cards' reserve= in MiB, the first card's first (-: by "
         "the card's use)"},
        {"--stage-clocks", "SPEC[,SPEC]", 0, "Gemma 4 and Mistral 5 Nano: those cards' clocks= (0: none)"},
        {"--tier-gpus", "LIST", 0, "Hy4-flash: the expert tiers' GPUs, the cards after the first"},
        {"--cell-gpus", "LIST", 0, "Inkling 2: the cards that hold the context's cells the first has no room for"},
        {"--cell-gpu-clocks", "SPEC[,SPEC]", 0, "Inkling 2: their clocks= (0: none)"},
        {"--cell-gpu-reserve-mib", "R[,R]", 0, "Inkling 2: their reserve= in MiB (-: by the card's use)"},
        {"--layer-split-clocks", "SPEC", 0, "Inkling 2: the clocks= of the card with layers="},
        {"--layer-split-reserve-mib", "N", 0, "Inkling 2: its reserve= in MiB"},
        {"--main-gpu-clocks", "SPEC", 0, "Inkling 2: the first card's clocks="},
        {"--expert-gpu", "D", 0, "Inkling 2: the later card with cache=, the RAM experts' copy"},
        {"--expert-cache", "auto|SIZE", 0, "Inkling 2: the first card's cache="},
        {"--vram-reserve-mib", "N", 0, "Inkling 2: the first card's reserve= in MiB"},

        {"", "", 0, "Serve mode (lamina sets these)"},
        {"--serve", "", C, "stay resident and take requests on stdin, as lamina sends them"},
        {"--vision", "", C, "--serve takes pictures too, the image encoder's rows beside a request's tokens"},
        {"--window-exact", "", 0,
         "Flash-Next, tests: each verify window row computed as in a window of one (no tensor-core products, each "
         "query's attention alone), so a row's arithmetic does not depend on the rows beside it (the lanes' parity test)"},
        {"--batch", "N", 0,
         "N sessions (2-8) decoding together in one verify window (--slots; lamina's parallel); on Qwen4-35B-A3B and "
         "Qwen3.8-Flash-Next each holds its own conversation and K/V"},
        {"--batch-read-share", "F", 0,
         "Qwen4-35B-A3B and Qwen3.8-Flash-Next: the lanes' share of the time while a prompt is read beside them "
         "(lamina's parallel_read_share; default 0.33; 0: they wait for the read)"},
        {"--tail-role-token", "ID", 0,
         "Flash-Next, Qwen3.6 and Qwen3.8-27B: a turn of this role right before the last one stays out of its "
         "checkpoint (lamina's effort_position end; default -1: off)"},
        {"--expert-profile-save", "P", 0,
         "Flash-Next, Hy4-flash and Inkling 2: what the run's routing learned, blended with the profile it started "
         "from, written to P at the end and between requests (lamina's expert_profile_save)"},
        {"--expert-profile-save-every", "MIN", 0,
         "minutes between those saves (Flash-Next 10, the others 1; 0: at the end only)"},

        {"", "", 0, "Generate mode, tests and measurements"},
        {"--tokens", "LIST", 0, "the prompt as comma-separated token ids"},
        {"--tokens-file", "PATH", 0, "the same from a file, commas or whitespace"},
        {"--max-new", "N", 0,
         "tokens to generate (Flash-Next: default 16; Qwen3.6 and Qwen3.8-27B: 64, --n too; Hy4-flash and Inkling 2: "
         "--n, 64)"},
        {"--stop-eos", "", 0, "Flash-Next: stop at an end-of-turn token (--serve always does)"},
        {"--eos-ids", "LIST", 0, "Flash-Next: the end-of-turn tokens instead of the model file's (with --stop-eos)"},
        {"--temperature", "F", 0, "Flash-Next and Inkling 2: sample at this temperature (default 0: greedy)"},
        {"--top-p", "F", 0, "Flash-Next and Inkling 2: top_p (default 1)"},
        {"--top-k", "N", 0, "Flash-Next and Inkling 2: top_k (default 20)"},
        {"--min-p", "F", 0, "Flash-Next and Inkling 2: min_p (default 0)"},
        {"--seed", "N", 0, "Flash-Next and Inkling 2: the sampler's seed (default 0; Flash-Next: from the clock)"},
        {"--spec-follow", "PATH", 0,
         "Flash-Next, Qwen3.6 and Qwen3.8-27B: emit this continuation (token ids) and keep the drafts that match "
         "it, so that settings and builds compare on one text"},
        {"--force", "IDS", 0,
         "Qwen3.6, Qwen3.8-27B, Hy4-flash and Inkling 2: run along these tokens instead of the model's picks"},
        {"--emb", "FILE", 0,
         "Qwen3.6, Qwen3.8-27B, Hy4-flash and Inkling 2: the prompt's pictures, a file of the image encoder's rows"},
        {"--dump-full-logits", "F", 0, "Qwen3.6, Qwen3.8-27B, Hy4-flash and Inkling 2: every row's logits to F"},
        {"--bench-pp", "N", 0, "Qwen3.6 and Qwen3.8-27B: a prompt of N tokens read and timed"},
        {"--bench-tg", "N", 0, "Qwen3.6 and Qwen3.8-27B: N tokens generated and timed"},
        {"--no-graph", "", 0,
         "Qwen3.6, Qwen3.8-27B (--no-token-graph too), Hy4-flash and Inkling 2: every kernel launched each step "
         "instead of its captured graph (slower)"},
        {"--expert-slots", "N", 0, "Qwen3.6 with experts in RAM: N experts a layer in VRAM"},
        {"--main-cells", "N", 0,
         "Inkling 2: the first card keeps N cells at most, so that cells reach the others early"},
        {"--spec-split", "", 0,
         "Flash-Next: a window's tokens in two groups, the GPU's work on one beside the CPU's on the other (the same "
         "output, ~7% slower)"},
        {"--disable-hit", "", 0,
         "Flash-Next: every routed expert computed by the CPU, the cache allocated (exact's reference)"},
        {"--no-prompt-offload", "", 0,
         "Flash-Next with a tier: the prompt path streams the experts the main GPU lacks to it instead of computing "
         "them on the first tier (--prompt-offload: always on the tier; default: by the GPUs' links)"},
        {"--dump-routing", "PATH", 0, "Flash-Next: the routed experts' ids and weights per layer and position"},
        {"--window-hashes", "PATH", 0,
         "Flash-Next: per verify window a hash of its final rows and its argmaxes: builds that do the same arithmetic "
         "write the same file (a fixed text through --spec-follow, --adapt-every 0; not --serve)"},
        {"--window-logits", "PATH", 0,
         "Flash-Next: per emitted token the 64 likeliest with their log-probabilities, for comparisons with "
         "llama.cpp (not --serve)"},
        {"--dump-draft-data", "DIR", 0,
         "Flash-Next, --serve: each request's positions for the draft layer's training (the final rows, the windows' "
         "64 likeliest tokens and drafts); prompts then read in batches whatever --feed-max"},
        {"--stats", "", 0, "Flash-Next: the time by stage at the end"},
        {"--window-profile", "", 0,
         "Flash-Next with --stats: the GPU time of each stage of the verify window (timestamps in the graph, ~2 us "
         "each)"},
        {"--prefill-profile", "", 0,
         "Flash-Next: the GPU time of each section of the batched prompt path (--serve: each batched part's)"},

        {"", "", 0, "Help"},
        {"-h, --help", "", C, "the options most runs set"},
        {"--help-all", "", C, "every option, then the deprecated spellings"},
        {"-v, --version", "", C, "the program's version"},
    };
    return table;
}

const std::vector<DeprecatedOption>& deprecated_options() {
    static const std::vector<DeprecatedOption> table = {
        {"--main-gpu", "GPU", "the first --gpu's card"},
        {"--second-gpu", "G[,G,G]", "the later --gpu's cards, or auto (-1: none)"},
        {"--tier-gpus", "G[,G,G]", "the later --gpu's cards, as --second-gpu"},
        {"--expert-cache", "N|auto", "the main GPU's cache= (N slots; 0: the profile's count)"},
        {"--vram-reserve-mib", "M", "the main GPU's reserve= in MiB"},
        {"--vram-pin-gib", "G", "the main GPU's vram-only= in GiB"},
        {"--second-gpu-pin-gib", "G", "the first tier's vram-only= in GiB"},
        {"--second-gpu-gib", "G[,..]", "each tier's cache= in GiB (0: auto)"},
        {"--second-gpu-reserve-mib", "R[,..]", "each tier's reserve= in MiB"},
        {"--second-gpu-prefetch-mb", "M[,..]", "each tier's prefetch= in MiB"},
        {"--second-gpu-clocks", "C[,..]", "each tier's clocks= (0: the driver's)"},
        {"--second-gpu-sleep-us", "T[,..]", "each tier's sleep= in microseconds (0: none)"},
        {"--second-gpu-clocks-hold", "S", "--clocks-hold in seconds"},
        {"--second-gpu-clocks-lead", "S", "--clocks-lead in seconds"},
        {"--second-gpu-min-mb", "M", "--tier-min in MiB"},
        {"--second-gpu-adapt", "", "--tier-adapt"},
        {"--no-second-gpu-adapt", "", "--no-tier-adapt"},
    };
    return table;
}

const DeprecatedOption* deprecated_option(const char* flag) {
    for (const DeprecatedOption& d : deprecated_options())
        if (std::strcmp(d.flag, flag) == 0) return &d;
    return nullptr;
}

std::string wrapped(std::string_view text, size_t indent, size_t width, size_t first_col) {
    std::string out, line;
    size_t col = first_col;
    for (size_t at = 0; at < text.size();) {
        const size_t sp = std::min(text.find(' ', at), text.size());
        const std::string_view w = text.substr(at, sp - at);
        at = sp + 1;
        if (w.empty()) continue;
        if (!line.empty() && col + 1 + w.size() > width) {
            out += line + "\n" + std::string(indent, ' ');
            line.clear();
            col = indent;
        }
        if (!line.empty()) {
            line += ' ';
            ++col;
        }
        line += w;
        col += w.size();
    }
    return out + line + "\n";
}

std::string help_line(std::string_view left, std::string_view help, size_t width, size_t col) {
    std::string l = "  " + std::string(left);
    if (l.size() + 1 > col) return l + "\n" + std::string(col, ' ') + wrapped(help, col, width, col);
    l += std::string(col - l.size(), ' ');
    return l + wrapped(help, col, width, l.size());
}

std::string options_help(unsigned lists, bool deprecated, size_t width, size_t col) {
    std::string out = wrapped("A model named in a description is the only one that accepts that option. Flash-Next "
                              "means Qwen3.8-Flash-Next; Qwen3.6 means Qwen3.6-35B-A3B; Inkling 2 means Inkling 2 "
                              "Mini.",
                              0, width, 0);
    const char* title = nullptr;
    for (const OptionHelp& o : engine_options()) {
        if (*o.flag == '\0') {
            title = o.help;
            continue;
        }
        if (lists != 0 && (o.lists & lists) == 0) continue;
        if (title != nullptr) {
            out += "\n" + wrapped(title, 0, width, 0);
            title = nullptr;
        }
        out += help_line(std::string(o.flag) + (*o.value ? " " : "") + o.value, o.help, width, col);
    }
    if (!deprecated) return out;
    out += "\n" + wrapped("Deprecated spellings are still accepted and reported with their replacements. New "
                          "configs should use --gpu card settings instead.",
                          0, width, 0);
    for (const DeprecatedOption& d : deprecated_options())
        out += help_line(std::string(d.flag) + (*d.value ? " " : "") + d.value, d.instead, width, col);
    return out;
}

}   // namespace lamina::program
