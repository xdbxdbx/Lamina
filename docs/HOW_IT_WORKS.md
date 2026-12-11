# How Lamina works

Qwen3.8-Flash-Next has 125 billion parameters, but each token passes through a small part of them: most of the model
is experts, and each token uses 10 of a layer's 512. Lamina keeps all of them in RAM, puts the ones the model uses most
on the GPUs, computes the rest on the CPU beside the GPUs, and checks several tokens in each pass of the model. This
page describes the parts; the options named here are in [PARAMETERS.md](PARAMETERS.md), the measured speeds in
[COMPARISON.md](COMPARISON.md). The figures were measured on the development PC with an RTX 3090 as the main GPU and an
RTX 5070 Ti and a second RTX 3090 as tiers, Ryzen 7 9700X, DDR5-5600.

## The model

- **48 layers**: 36 Gated DeltaNet layers, whose memory of the text is a fixed-size state, and 12 attention layers
  (every fourth), whose indexer scores the context and picks 2,048 of its tokens for each query to attend to.
- **The residual stream** is four streams of 2,560 values (hyper-connections), which each layer reads and writes
  through small learned mixes.
- **Experts**: each layer has 512 routed experts and a shared one. A router picks 10 routed experts for each token; the
  48 layers hold 24,576 of them, about 47 GiB in IQ3_S and 72 GiB in UD-Q4_K_XL.
- **Per-layer embeddings**: an extra input to the layers, from a table of 320 million rows (28.8 GB). Each token reads
  16 of its rows, picked by hashes of the token and the two before it.
- **An MTP layer**, trained with the model to predict the token after the next: Lamina's draft layer.

## Where the parts live

- **The main GPU** runs everything each token passes through: the DeltaNet and attention layers, the hyper-connection
  mixes, the routers, the shared experts, the output head, the draft layer, the K/V cache of the attention layers and
  the DeltaNet states. The rest of its VRAM holds experts: on a 24 GB GPU about 9,200 of IQ3_S's, 5,600 of UD-Q4_K_XL's.
- **Further GPUs** (the cards after the first in `"gpu"`) hold the next experts in line, about 6,600 of IQ3_S's on a 16 GB tier
  and 8,800 on a 24 GB one after it, and compute them in each pass beside the CPU.
- **RAM** holds every expert, in one pinned block per layer that the GPUs can copy from. The CPU computes the experts
  no GPU holds, where they lie: a pool of worker threads, one per physical core but the one that drives the GPUs, with
  AVX2 or AVX-512 kernels (ggml's and the engine's own).
- **The SSD** holds the per-layer embeddings. Each token's 16 rows are read past the OS file cache, as soon as the token
  is known, and arrive while the GPU runs the embedding and the first layer; rows read before stay in a small cache.

On the development PC, with all three GPUs, 87-98% of the routed experts the tokens use are on a GPU (UD-Q4_K_XL
on an edit 87%, IQ3_S on thinking text 98%); the CPU computes the rest, from under one to six experts a layer.

## Which experts the GPUs hold

Routing is uneven: some experts serve far more tokens than others, and a conversation favours its own. The engine
starts from a profile that ranks all 24,576 experts by how often the model routes to them
(`data/expert-profiles/qwen3.8-flash-next.bin`, built into the programs, or what this PC's runs learned:
[SETUP.md](SETUP.md#the-config)); the main GPU takes the top of the list and each tier the next.

While the model runs, the engine counts which experts the conversation routes to. Every round (`--adapt-every 1` in
the configs) each GPU's adaptive tier ranks the counts, older ones decayed, and replaces its least-used experts with
more-used ones it lacks, up to 96 an update. The copies go out while the GPU's link carries nothing else: between
layers for the main GPU, between passes for the tiers. A tier counts an expert that a later tier holds at half its use,
since moving it would only shift work from one GPU to another.

The first tier also gets the next layer's likely experts ahead of time: on a side branch of each layer, the next
layer's router runs on an estimate of its input, and while the RAM is idle the likeliest experts no GPU holds are
copied to that tier, up to 12 MiB a layer (to a tier whose link moves 20 GB/s or more).

## Generating: verify windows

Each step of generation is one pass of the whole model over a **verify window**: the last token and the drafts after
it, up to 4 tokens in the configs (`--spec 4`), up to 8 with prompt lookup. Each window size is a CUDA graph, captured
once. For each layer:

1. The main GPU runs the layer's mixer and its router, and writes the router's choices and the layer's input, in
   8-bit form, to host memory that the CPU and the GPUs all reach.
2. The host splits the routed experts: those the main GPU holds, each tier's, and the rest for the CPU pool.
3. All of them compute at once: the main GPU its experts, each tier its share (its rows are copied over to the main
   GPU when they are done), the CPU pool the rest, writing its rows to host memory.
4. The main GPU waits for the others' rows, adds them to its own and goes on with the next layer.

The main GPU waits for the host and the other devices by spinning on flags in host memory: its graph never stops, so
the hand-offs cost microseconds. It is also why nothing else may use that GPU: a display or another program makes the
driver share it in time slices, and a spin that loses its slice stalls the pass.

A tier after the first gets only these short shares, and a driver may slow its card between them until its rows come
late. A card's `clocks` lock a tier's clocks while the engine generates, `--clocks-hold` and `--clocks-lead` time
that lock around a request, and its `sleep` lets such a tier sleep while the CPU pool would not need it: its experts go to the tiers before it and the CPU, its lock is released, and it comes
back when the text turns heavy. Each is off unless a config sets it: the clocks are a card's own, and the sleep gives
up speed for power by an amount that is the model file's and the PC's ([examples/](../examples/README.md)).

After the last layer, the output head gives each token of the window its next-token distribution. The window's tokens
are accepted from the first while each draft is the token the model picks there (greedy: the likeliest; sampled: the
one drawn from the model's distribution), and the model's own token follows the last accepted draft. So a pass yields
one token or several, and every token is the one the model itself picks at its position. A pass over several tokens
takes far less time than as many passes over one: the weights are read once for all of them.

## Drafts

- **The draft layer** is the model's MTP layer, run on the last token's final state and its own output: it proposes up
  to 3 tokens, each kept while its probability under the draft layer stays at 0.5 or more (`--spec-min-p 0.5`). Its
  experts are 2-bit, it attends to the last 32,768 tokens, and its head covers a fixed subset of 40,525 tokens of the
  vocabulary (it never drafts the others), scored through a 2-bit copy and the best ones again exactly. Its dense part
  was trained further on this engine's own output, so its drafts are right more often. It is one GGUF file of its own
  ([eddoursul/Lamina-Qwen3.8-Flash-Next-MTP](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP)): no
  model file holds it, and the server takes it from beside the model.
- **A sampled request's drafts**: a position's token is drawn with a number that follows from the seed and the
  position alone, so the engine knows the number a draft will meet. The draft is still the layer's likeliest token,
  which passes when the model's likeliest token is the same and the number falls inside its share of the
  distribution; from the draft's probability, the number and the temperature the engine reckons that chance
  (`include/lamina/core/draft_pass.hpp`) and keeps the draft when it is at least what a draft at the floor has under
  an average number. A draft whose number has already lost it takes no place in the window, one a little under the
  floor stays when its number is small, and a greedy request keeps the plain floor.
- **Prompt lookup**: where the last 16 tokens of the text occurred before (`--spec-lookup 16`), up to 7 of the tokens
  that followed them there take the drafts' place. An answer that quotes its prompt, such as a file returned with an
  edit, then passes about 7.5 tokens a step.

On the development PC a greedy pass yields 2.0-2.4 tokens on thinking text, 3.8-4.1 on code and 7.5 on an edit;
sampled requests keep fewer drafts (thinking: 1.9-2.1).

## Reading a prompt

A prompt goes through the model in chunks of 16,384 tokens (`--prefill`), each chunk through all 48 layers before the
next. The dense layers run as matrix products on the main GPU, the experts through llama.cpp's quantized matrix
kernels: those the main GPU holds where they are; with a tier, the first tier computes the experts the main GPU lacks,
the chunk's input sent to it and the sums back in pieces of 2,048 tokens, so neither GPU waits for the other's whole
share. Without a tier, the main GPU streams them from RAM, ahead of use. In a chunk each expert serves about 320
tokens on average, so every expert is worth bringing to a GPU; the CPU computes none in a prompt. The buffers a chunk
needs borrow the expert caches' last slots, refilled after the prompt. Before the server reports ready, the engine
reads a throw-away part of 2,048 tokens this way and captures every verify window's graph: a GPU loads each kernel
at its first launch, which would otherwise slow the first request (`--no-warmup` skips the part).

Prompt transfers use each GPU's measured host-to-device bandwidth, including the main GPU on a single-GPU setup.
Copy pieces target 0.625 ms, bounded to 256 KiB–64 MiB (whole experts can exceed a piece). The copy-ahead budget
is bandwidth times two thirds of a dense-work window, capped by the experts needed and the cache slots
available to lend. The remaining third leaves headroom for competing transfers and avoids excessive cache borrowing.
An offload runner with two passes also reserves space to retain their shared experts: its first pass can stage
them into the unused area for the second to read. This reuse storage is independent of the copy-ahead time budget.
GPU timestamps calibrate that window once per prompt stage from its first run with chunks of at least 2,048 tokens;
the median excludes the stage's first two layers. The ordinary server warm-up calibrates the main stage. Until
calibration, the estimate is 6 microseconds per token; a failed bandwidth probe uses a conservative 1 GB/s estimate.
Calibration takes effect at the next buffer binding, leaving the current binding's buffers and copy budget unchanged.
Copy scheduling and expert order depend on the execution path, independently of bandwidth. Startup reports the
measured rates, piece sizes and calibrated windows; no hardware-specific switch is needed.

The matrix products pick a tile, a split count of K and an order of the tiles for each shape by a cost model of the
card they run on: its SMs, L2 cache and memory as the driver reports them, the blocks of each tile an SM holds at once
(the occupancy calculator's, its registers and shared memory counted), and the multiply-adds a clock its SMs issue,
which a probe counts in the SM's own clocks at the card's first product (a GeForce card sums FP32 at half the rate of
a professional card of the same generation). The rest of the model was fitted on an RTX 3090 and an RTX
5070 Ti: a card of compute capability 8.x takes the 3090's fit scaled to its own facts, 12.x the 5070 Ti's, another the
mean of both. Where the memory's reads bound a product (few outputs over many inputs), every candidate costs the same
by the model, and the one with the least work beside the reads is taken (a product of 4 outputs takes the narrowest
tile). Nothing in it is timed, so a card plans a shape the same way at every run; the log names what it read of each
card (`gemm: GPU ...`). A split count changes a product's rounding, so another card's products can differ in their
last bits.

A short new part of a prompt (`--feed-max`: up to 46 tokens with GPU tiers, on one GPU up to what its link makes
worth it) runs through verify windows instead, where the batched path's fixed cost would be the larger.

`--prompt-split L` runs a prompt of several chunks in two stages: the first tier runs each chunk's layers from L on
while the main GPU runs the next chunk's first layers. On the development PC it reads prompts of 32K-128K tokens
1.1-1.6x as fast, but its layer and its gain depend on the GPUs and their links, so it is off unless a config sets it.
With a second tier, `--prompt-split L,M` makes it three stages, that tier's GPU running the layers between (there
14-21% faster again at 64K-128K tokens for the smaller file, nothing for the larger); `--prompt-split-from N` sends a
part of N tokens or more that fits one chunk through the stages in two halves; `--prompt-tiers 2` has that tier
compute the experts it holds in prompts, where they otherwise stream to the first. Each is off unless a config sets
it, for the same reason.

## The context

The 12 attention layers keep keys and values for every token: in 8 bits (`--kv int8`, 3.1 GiB at 262,144 tokens), 8-bit
keys and 4-bit values (`k8v4`, 2.4 GiB) or 4 bits (`q4_0`, 1.7 GiB). The 4-bit formats rotate each head's values
(Walsh-Hadamard) before rounding them, and the attention kernels read every format as stored. With `--kv-grow` the
K/V takes VRAM only for the tokens the requests reach: the expert cache holds the rest and gives slots back as a
conversation grows. The DeltaNet layers' states have one size at any length.

The configs allow 262,144 tokens, the context the model was trained for; YaRN (`--rope-scaling yarn`) extends it.

## The prompt cache

A request continues from the longest start of its prompt that the engine still holds:

- **The live conversation**: a follow-up turn reads only its new tokens.
- **Checkpoints** of the sequence's fixed-size state (the DeltaNet states, the indexer's and the embeddings' recent
  history: 113 MiB each, in RAM), taken before the last turn of a prompt, at its end, along long prompts, before its
  last message (a client that sends that message again after each new turn, a subagent with another first message
  after one system prompt), where it leaves the request before and before the end of a last message that grows
  (subagents after one long start, a transcript appended to), and behind its last picture or video, where another
  question about it starts. Those inside the batched prompt path's part are taken inside its run (the steps that
  change that state split at the checkpoint's row, so the read pays for no run of its own). Each conversation owns
  its checkpoints, up to 16 by default; past that they thin out geometrically back from its
  end, its first one kept. The K/V is indexed by position, so going back to a checkpoint copies only the state: a
  client that rewrites its history d tokens back (an agent's last message, a regenerated answer, a trimmed tool
  output) reads about d to 2d of it again.
- **Conversations parked in RAM**: one that another request replaces moves to RAM with its K/V and its checkpoints
  (`--conversation-cache-mib`, 16 GiB by default, and never below `--ram-reserve-mib` of RAM available to the
  system, 6 GiB by default), and a request that continues it later takes it back - also where a client or a
  template renders its last turn another way than the engine wrote it (an answer without its reasoning): it comes
  back cut at the checkpoint before that turn. A request that
  shares only its start with it (subagents of one agent, sessions with one system prompt) borrows that start. A
  parked conversation leaves only whole, the least recently used first and never while it lends its start, so no
  other conversation can take its checkpoints.
- **Conversations parked on disk** (`--conversation-spill-dir`): one the RAM cannot hold, or evicts, goes to files in
  a folder of the engine's own: its K/V from the GPU through two pinned halves of 64 MiB in turns (one half's copy
  beside the other's write, so it is never whole in RAM), its checkpoints from their buffers, past the file cache. A
  request matches it as one in RAM and reads it back the same way, before its prompt (the embeddings' reads from the
  SSD during a request never wait behind it); the least recently used file goes first, within
  `--conversation-spill-mib`. A conversation taken back keeps its file while it is live, its checkpoints there until
  a request needs one, and its next park writes only the cells and checkpoints the file lacks.

The API reports how many prompt tokens were reused (`cached_tokens`, `cache_read_input_tokens`).

## Pictures

The image encoder is the engine's own code, a part of `lamina` (`src/vision`: the picture sized and resampled
as the model's reference processor does it, one vision transformer for every model's projector, each model's adapter;
its arithmetic is that of llama.cpp's multimodal library). On the CPU it is a graph on ggml, llama.cpp's tensor
library, that library's operation for operation; on a GPU the engine's own kernels: its matrix products, llama.cpp's
quantized products for a Q8_0 projector, and an attention kernel on the tensor cores. On a GPU it either keeps its
weights there or, as the presets have it (`lend`), holds nothing between pictures and borrows VRAM for each new one
from the engine, which runs in the same process, so the GPUs keep their VRAM for the model: between two requests the
engine hands it memory on that card. Flash-Next lends its expert cache's last slots there, the memory a prompt's
buffers borrow too, and copies the experts that were in them back afterwards; Hy4-flash lends chunks of its main
GPU's expert slots; the qwen35 path, which has no such cache, lends the two buffers a long prompt's experts are
streamed through (it runs so where the experts do not all fit the GPU; the buffers hold nothing between prompts),
else VRAM it leaves free, which its layer split keeps on the encoder's card. With batch slots, where requests run at
once, that engine lends beside the requests that are generating, which leave those buffers alone, and holds a prompt
that arrives meanwhile until the loan is back. The server
encodes each picture once, keeps its rows in a file and names a request's files to the engine, which reads them in
place and puts the rows in the prompt at their positions in the picture's grid.

## The server

`lamina` serves the OpenAI, Anthropic and Responses APIs and the web app, which is built into it. It renders
the model's chat template (from its GGUF, or the config's `chat_template_file`, with llama.cpp's Jinja engine) and tokenizes with the model's tokenizer (from
the GGUF too), and runs the engine on a thread of its own process: the engine takes prompts as token ids and writes
tokens as each pass accepts them, through in-process channels that carry the line protocol `lamina-engine --serve`
speaks on stdin and stdout. The server turns the tokens back into text, reasoning and tool calls, streamed.
Flash-Next runs one request at a time, the others wait, unless the config's `parallel` (2 to 8) gives it lanes:
N + 1 sessions, each a conversation of the prompt cache with a draft layer of its own (the weights shared), whose
requests decode together, a verify window holding each lane's token and, with `--batch-mtp`, its drafts. What is per
token runs once for all of them; each session's recurrent state, K/V and attention are its own. A request runs in the
session that holds the longest start of its conversation, else one that holds nothing, else the idle one used longest
ago, whose conversation is parked; a start that a decoding session holds is copied on the GPU. Its prompt is read in
place there while the lanes decode between its runs for a share of the time (`parallel_read_share`, a third by
default: after each run, half its time), and after its first token it decodes on there as a lane. A session keeps its
conversation after its request, which the next one continues where it is, so no conversation is held twice and every
session reaches the whole context. Without `--batch-mtp` a lane's draft layer reads none of what it generated, so
when that conversation goes on alone its drafts are weak until the layer has caught up; the text stays the same.
Each session's K/V grows with its own conversation, all of them inside one pool (`--kv-pool-tokens`, all lanes
together; by default what one stream can reach), each up to `--max-context`, so one lane can reach the whole context
in a pool smaller than all of them at once. When the pool is full, the idle conversations give way, the oldest first;
a new request the pool still cannot back is refused (503, `kv_pool_full`, with Retry-After) and nothing else changes.
When the GPU has no VRAM left for its K/V because another program holds it, the request is refused too (503,
`kv_no_vram`), but the idle conversations that gave way for it stay dropped, and the expert slots it took come back
only when the K/V next shrinks;
a request it cannot back further (a lane's window, a request's own windows) ends alone, as `"length"`
(`"truncated": true`), its conversation dropped and its K/V back to the others. When the engine
stops, the server starts it again.

## Exactness

The experts are computed with llama.cpp's arithmetic: ggml's CPU and CUDA kernels, and kernels of the engine's own
that sum in another order. So Lamina's next-token distributions match llama.cpp's about as closely as llama.cpp's CPU
and CUDA backends match each other ([COMPARISON.md](COMPARISON.md#agreement-with-llamacpp)). Where an expert is
computed changes the rounding a little, and the adaptive tiers move experts as their copies land, so two runs of one
greedy request can part at a near-tie. Runs repeat bitwise with `--adapt-every 0`, or with `--deterministic-adapt`
(each update settled before the next, a little slower); `--expert-math exact` (K-quant files) also makes the output
independent of where each expert is computed.

A verify window's row rounds by the window it is in: its projections take the int8 tensor cores from two rows on,
its attention splits a query's cells among fewer blocks the more queries the window holds, and the CPU pool's kernels
for an expert several rows share are not the ones for a row alone. So a Flash-Next lane's greedy text, which shares
its windows with other lanes, can part from the same request alone at a near tie, as two solo runs with different
drafts can. `tools/flash_lanes_gate.py --exact` requires them equal token for token under the test settings, which
pin each of those: `--window-exact` (every row computed as in a window of one: no tensor-core products, each query's
attention a launch of its own), `LAMINA_IQ_MT_MIN=1` (the CPU pool's kernels the same for one row as for several),
`--adapt-every 0`, `--pcie-frac 0`, no GPU tier, `--no-prefill-borrow` and `--no-kv-grow` (no expert changes place
while the runs go on), and passes at 2 and 8 lanes, with and without `--batch-mtp`.

## Qwen3.6-35B-A3B and Qwen3.8-27B

Qwen3.6-35B-A3B and Qwen3.8-27B, a dense model of the same family, run on a path of their own (`src/qwen35`), chosen
from the model file's header. It reads the GGUF as it is and drafts with the file's own MTP layer. With more cards
than one in `"gpu"` it splits the layers over the fewest GPUs that hold the whole model, each running its layers and handing the
activations to the next (a prompt's chunks overlap on the GPUs; where a later GPU is the slowest, the first chunks are
small and grow, so it starts sooner and never waits: the warm-up times a chunk on each); where none do, or on one GPU, Qwen3.6 keeps every expert that fits in VRAM and computes the
rest on the CPU, while the dense 27B needs GPUs that hold it (`--max-context auto`: the longest context they do). The prompt cache is the same one over this path's state: a checkpoint is the DeltaNet layers' states (64 MiB
for Qwen3.6, 151 MiB for the 27B), taken as a prompt's read passes it without ending a chunk there, a parked
conversation its attention layers' K and V besides; a prompt's end is kept with the logits, so the same request again
reads nothing. With the config's
`parallel` it runs several requests at once on one GPU, each in a session of its own: a session holds a conversation
with its checkpoints, a request runs in the session that holds its conversation (a new one in the session that
holds nothing, else the one used longest ago, whose conversation is parked, whatever its size, as on every engine;
with the prompt cache off, the same session, read afresh), and a conversation that shares its
start with one in another session copies that start's K and V from there on the GPU
([SETUP.md](SETUP.md#qwen36-35b-a3b-and-qwen38-27b)).
