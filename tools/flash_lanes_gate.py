"""flash_lanes_gate.py - the lanes gate for the Flash-Next path (Qwen4-35B-A3B, Qwen3.8-Flash-Next), over the serve
protocol: `lamina-engine --serve --batch N` driven as lamina's server drives it (one admission at a time). GPU.

  python tools/flash_lanes_gate.py --exe build/lamina-engine.exe --args "--native M.gguf --max-context 32768"
                                   [--lanes 2,8] [--mtp] [--exact [--no-cache]] [--n 128] [--long 6000] [--keys "..."]
                                   [--read 100000]

For each lane count N (a fresh engine each):
1. every prompt alone (GEN) on the engine -> solo tokens;
2. N prompts admitted one after the other (BGEN), then decoding together -> each lane's tokens equal its solo tokens;
3. a long prompt admitted into the last lane while the others decode (its chunks between their windows): every lane,
   the long one too, equal to alone;
   With --read N, the read share (the engine's --batch-read-share, a third by default): an N-token prompt read with no
   lane decoding, then another read beside a lane that decodes: the second takes at least 1.3 times as long, which
   proves the lane had its time between the read's runs (the share predicts 1.5), and the lane's rate beside it is at
   least 0.02 of its rate alone, which proves it was not stalled (a stall measured 0.006, the share 0.056-0.08);
4. the protocol's edges: BGEN max_new 1 ends at its admission (BADM 0); a BGEN into a busy slot is refused with
   "ERR BGEN"; BSTOP ends a lane with BDONE cancel; a prompt longer than the context is refused; an unrelated idle
   conversation kept from before the refusals continues where it was (they moved nothing); the stopped conversation
   sent again with its tokens continues in the session it decoded in, every cell it wrote reused, and equals the same
   request alone;
5. with --batch-mtp, where the lanes have rows for drafts: each lane's drafts accepted (its log line) at no less than
   3/4 of the share the same request's drafts have alone (a lane drafter's K/V copied wrong lowers it, which the tokens
   alone cannot show);
6. sessions: a new conversation that starts like a decoding lane's copies that start from that lane's session (the
   engine's log says so, at least half of it) and equals the same request alone; a lane reads a prompt that fills the context but for its answer and
   decodes to the context's end, all its tokens or a stop after two (no conversation is held twice: every session
   reaches the whole context); a reply ended by the pool, or at its admission, fails.
By default a lane's text can part from its text alone at a near tie, as two solo runs whose windows differ do: the
gate says where each lane first parts and does not fail on it.  --exact pins every source of that rounding and
requires the tokens bit for bit, lane against alone, with and without --batch-mtp (each lane count twice):
  --window-exact        every window row computed as alone: dp4a projections, each query's attention a launch
  LAMINA_IQ_MT_MIN=1    the CPU pool's i-quant kernels for an expert one row has as for one several share
  --adapt-every 0       no expert moves between the GPU and the CPU while the runs go on
  --pcie-frac 0         no window's misses read over PCIe by the GPU (a share chosen per window)
  --second-gpu -1       no GPU tier (its share of a window's experts is chosen per window)
  --no-prefill-borrow   no prompt borrows the expert cache's slots (their experts on the CPU meanwhile, and the
                        refill after it moves experts)
  --no-kv-grow          the K/V never takes the expert cache's slots (nor gives them back)
(--max-context then sizes every lane's whole K/V up front: keep it small.)  The prompt cache stays on, so the lanes
run with it: a request after the same prompt continues from a checkpoint of that prompt's own read, and reads the rest
as the first read did past it (the batched part and the windows part at the turn's checkpoint).  Where that does not
hold - a prompt with no turn to part at, read again from a checkpoint inside its batched part - the chunks past it can
round otherwise than one read; --no-cache adds --prompt-cache 0 (every prompt read from an empty sequence), which tells
that apart from a lane's own difference.
"""
from pathlib import Path
import argparse, re, shlex, sys, tempfile, time

sys.path.insert(0, str(Path(__file__).resolve().parent / "qwen35"))
from q36_harness import Eng, load_prompts  # noqa: E402  (the engine protocol's driver, shared with the qwen35 path)

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--args", default="")
ap.add_argument("--lanes", default="2,8")
ap.add_argument("--mtp", action="store_true", help="--batch-mtp: each lane drafts")
ap.add_argument("--exact", action="store_true", help="the pins above; lanes must equal alone bit for bit")
ap.add_argument("--no-cache", action="store_true", help="with --exact: --prompt-cache 0 too")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--long", type=int, default=6000)
ap.add_argument("--read", type=int, default=0,
                help="the read share's check: a prompt of this many tokens read beside a decoding lane (0: none; "
                "--max-context must hold it)")
ap.add_argument("--keys", default="")
ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "qwen35" / "parity_prompts.ids"))
ap.add_argument("--log", default=None, help="the engines' logs: <log>.<lanes>[m] (default: the system's temp folder)")
a = ap.parse_args()
prompts = load_prompts(a.prompts)
ok = True
EXACT_ARGS = ["--window-exact", "--adapt-every", "0", "--pcie-frac", "0", "--second-gpu", "-1", "--no-prefill-borrow",
              "--no-kv-grow"] + (["--prompt-cache", "0"] if a.no_cache else [])
LOG = a.log or str(Path(tempfile.gettempdir()) / "flash_lanes_gate.log")
W = 8   # a verify window's rows (kVerifyMaxT): with N lanes each has (W - N) / N rows for drafts at most
EXACT_ENV = {"LAMINA_IQ_MT_MIN": "1"}


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" - " + extra if extra else ""), flush=True)


def parts(x, y):
    return next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))


def parity(name, x, y):
    """A lane's tokens against alone: required with --exact, else where they first part said"""
    if a.exact:
        check(name, x == y, "" if x == y else "parts at token %d" % parts(x, y))
    else:
        print(("SAME " if x == y else "PARTS ") + name + ("" if x == y else " at token %d of %d" % (parts(x, y), len(y))),
              flush=True)


def log_from(path, at):
    """The engine's log past byte `at`, and its length"""
    with open(path, "rb") as f:
        f.seek(at)
        text = f.read().decode("utf-8", "replace")
    return text, at + len(text.encode("utf-8"))


def log_end(path):
    return Path(path).stat().st_size


def accepted(done):
    """A DONE line's drafts accepted and offered (serve_protocol.hpp's DoneField 6 and 7)"""
    f = done.split()
    return int(f[6]), int(f[7])


def reused(done):
    """A DONE line's prompt cells continued from the cache (DoneField 8)"""
    return int(done.split()[8])


# the read share's checks: the default share (a third) makes a read 1.5 times as long beside a decoding lane (1.41
# measured at 2 and 4 lanes); a lane stalled for the read made at most 0.006 of its rate alone, one given its share
# 0.056-0.08 (its windows slower than alone: the read lends the expert cache's slots away)
READ_SLOWER = 1.3
READ_FLOOR = 0.02


def lane_rate(eng, slot, stop):
    """BT lines of `slot` until stop(line) is true or the slot ends: (tokens per second, the line that ended it)"""
    t0, n = time.time(), 0
    while True:
        l = eng.line(600)
        if l is None:
            raise SystemExit("engine died")
        if l.startswith("BT %d " % slot):
            n += 1
        if stop(l, time.time() - t0) or l.startswith("BDONE %d " % slot) or l.startswith("ERR"):
            return n / max(1e-9, time.time() - t0), l


def decoded(lines, slot, max_new):
    """Whether a slot's reply really decoded: (ok, why) from its token lines and its BDONE (or DONE, ended at its
    admission): never the finish pool, "length" at all of max_new, "stop" after two tokens at least"""
    n = sum(1 for l in lines if l.startswith("T ") or l.startswith("BT %d " % slot))
    end = next((l for l in reversed(lines) if l.startswith("BDONE %d " % slot) or l.startswith("DONE")), "")
    fin = end.split()[3] if end.startswith("BDONE") else end.split()[5] if end.startswith("DONE") else ""
    ok = fin == "length" and n == max_new or fin == "stop" and n >= 2
    return ok, "%d tokens, finish %s (%s)" % (n, fin or "none", end or "no end")


def stop_slot(eng, slot, seen):
    """BSTOP `slot` unless its BDONE is among `seen`, then its BDONE"""
    if not any(l.startswith("BDONE %d " % slot) for l in seen):
        eng.send("BSTOP %d" % slot)
        until(eng, lambda l: l.startswith("BDONE %d " % slot))


def until(eng, pred):
    out = []
    while True:
        l = eng.line(600)
        if l is None:
            raise SystemExit("engine died")
        out.append(l)
        if pred(l):
            return out


runs = [(int(x), m) for x in a.lanes.split(",") if x for m in ([False, True] if a.exact else [a.mtp])]
for N, mtp in runs:
    args = shlex.split(a.args) + (EXACT_ARGS if a.exact else []) + ["--batch", str(N)] + (["--batch-mtp"] if mtp else [])
    print("== %d lanes%s%s" % (N, ", --batch-mtp" if mtp else "", ", exact" if a.exact else ""), flush=True)
    log = "%s.%d%s" % (LOG, N, "m" if mtp else "")
    eng = Eng(a.exe, args, env=EXACT_ENV if a.exact else None, log=log)
    check("lanes %d: INFO batch_slots" % N, eng.info.get("batch_slots") == str(N), str(eng.info.get("batch_slots")))
    S = min(N, len(prompts))
    alone = [eng.solo(prompts[i % len(prompts)], a.n, a.keys) for i in range(S)]
    solo = [x[0] for x in alone]
    # 2. N lanes together
    at = log_end(log)
    r = eng.batch([{"ids": prompts[i % len(prompts)], "n": a.n, "slot": i, "keys": a.keys} for i in range(S)])
    for i in range(S):
        parity("lanes %d: slot %d against alone" % (N, i), r["tokens"][i], solo[i])
    # 5. the lanes' drafts against the same requests' alone
    if mtp and N < W:
        text, _ = log_from(log, at)
        lane_acc = {int(m.group(1)): (int(m.group(2)), int(m.group(3))) for m in
                    re.finditer(r"lamina batch: slot (\d+) \(session \d+\):.*drafts accepted (\d+) of (\d+)", text)}
        for i in range(S):
            sa, so = accepted(alone[i][1])
            la, lo = lane_acc.get(i, (0, 0))
            rate_alone = sa / so if so else 0.0
            rate_lane = la / lo if lo else 0.0
            check("lanes %d: slot %d's drafts accepted as alone" % (N, i), lo > 0 and rate_lane >= 0.75 * rate_alone,
                  "lane %d of %d, alone %d of %d" % (la, lo, sa, so))
    print("lanes %d: window phase %d tokens in %.2fs = %.1f tok/s aggregate" % (N, r["tail_tokens"], r["tail_s"],
                                                                               r["tail_tok_s"]), flush=True)
    # 3. a long prompt admitted while the others decode
    if a.long and S >= 2:
        filler = []
        while len(filler) < a.long:
            for p in prompts:
                filler += p[3:-8] if len(p) > 12 else p
        longids = filler[:a.long] + prompts[1][-8:]
        long_solo = eng.solo(longids, 48, a.keys)[0]
        solo2 = [eng.solo(prompts[i], a.n * 2, a.keys)[0] for i in range(S - 1)]
        rr = eng.batch([{"ids": prompts[i], "n": a.n * 2, "slot": i, "keys": a.keys} for i in range(S - 1)] +
                       [{"ids": longids, "n": 48, "slot": S - 1, "keys": a.keys}])
        print("lanes %d: admissions at %s s" % (N, ["%.2f" % t for t in rr["admit_stamps"]]), flush=True)
        for i in range(S - 1):
            parity("lanes %d: slot %d decoding beside a %d-token prompt's read" % (N, i, len(longids)), rr["tokens"][i],
                   solo2[i])
        parity("lanes %d: the %d-token prompt read beside decoding lanes" % (N, len(longids)), rr["tokens"][S - 1],
               long_solo)
    # 3b. the read share (--batch-read-share): a long prompt read with no lane decoding, then another of its length
    #     read beside a decoding lane; the second read takes at least READ_SLOWER as long (the lanes had their share of
    #     the time between its runs), and the lane's rate beside it is at least READ_FLOOR of its rate alone (it was
    #     not stalled for the read)
    if a.read and S >= 2:
        def read_filler(first):   # a prompt of a.read tokens, the prompts' text from prompts[first] on (no start shared)
            out = []
            while len(out) < a.read:
                for p in prompts[first:] + prompts[:first]:
                    out += p[3:-8] if len(p) > 12 else p
            return out[:a.read] + prompts[1][-8:]

        def read_s(ids):   # BGEN max_new 1: the read, its first token, BADM 1 0; lane 0's tokens meanwhile
            t0 = time.time()
            eng.send("BGEN 1 1 " + ",".join(map(str, ids)))
            rate, end = lane_rate(eng, 0, lambda l, s: l.startswith("BADM 1 "))
            return time.time() - t0, rate, end

        alone_s, _, _ = read_s(read_filler(0))
        # the lane's prompt: a prompt and its own answer's start said over and over, which the model goes on repeating
        # (an answer ends within seconds; both measurements need the lane writing)
        keep = max(range(S), key=lambda i: len(solo[i]))
        eng.send("BGEN 0 16384 " + ",".join(map(str, prompts[keep] + solo[keep][:96] * 12)))
        until(eng, lambda l: l.startswith("BADM") or l.startswith("ERR"))
        rate0, end = lane_rate(eng, 0, lambda l, s: s >= 5.0)
        beside_s, beside, end2 = read_s(read_filler(len(prompts) // 2))
        whole = end.startswith("BT") and end2.startswith("BADM 1 ")
        why = "" if whole else "; the lane ended: " + (end2 if end.startswith("BT") else end)
        check("lanes %d: a %d-token read leaves a decoding lane its share of the time" % (N, a.read),
              whole and beside_s >= READ_SLOWER * alone_s,
              "%.1f s beside the lane, %.1f s alone (x%.2f, at least x%.2f)%s" %
              (beside_s, alone_s, beside_s / max(1e-9, alone_s), READ_SLOWER, why))
        check("lanes %d: a lane decodes while a %d-token prompt is read" % (N, a.read),
              whole and beside >= READ_FLOOR * rate0,
              "%.1f t/s beside the read, %.1f alone (at least %.1f)%s" % (beside, rate0, READ_FLOOR * rate0, why))
        if not (end.startswith("BDONE 0 ") or end2.startswith("BDONE 0 ")):
            eng.send("BSTOP 0")
            until(eng, lambda l: l.startswith("BDONE 0"))
    # 4. edges
    eng.send("BGEN 0 1 " + ",".join(map(str, prompts[0])))
    seen = until(eng, lambda l: l.startswith("BADM") or l.startswith("ERR"))
    check("lanes %d: BGEN max_new 1 ends at its admission" % N, seen[-1] == "BADM 0 0", seen[-1])
    # an unrelated idle conversation, before the refusals: it must survive them (read before the lane starts: a GEN
    # beside it would leave the lane's BT lines unread here)
    idle_ids = prompts[3 % len(prompts)]
    idle_out = eng.solo(idle_ids, 16, a.keys)[0]
    eng.send("BGEN 0 400 " + ",".join(map(str, prompts[1])))
    seen = until(eng, lambda l: l.startswith("BADM") or l.startswith("ERR"))
    check("lanes %d: BGEN continues in its lane" % N, seen[-1] == "BADM 0 1", seen[-1])
    first = [int(l.split()[1]) for l in seen if l.startswith("T ")]
    bts = []
    while len(bts) < 8:
        l = eng.line()
        if l.startswith("BT 0 "):
            bts.append(int(l.split()[2]))
    eng.send("BGEN 0 5 " + ",".join(map(str, prompts[2])))
    seen = until(eng, lambda l: l.startswith("ERR") or l.startswith("BADM"))
    bts += [int(l.split()[2]) for l in seen if l.startswith("BT 0 ")]
    check("lanes %d: a BGEN into a busy slot is refused" % N, seen[-1].startswith("ERR BGEN"), seen[-1])
    eng.send("BSTOP 0")
    seen = until(eng, lambda l: l.startswith("BDONE 0"))
    bts += [int(l.split()[2]) for l in seen if l.startswith("BT 0 ")]
    check("lanes %d: BSTOP ends the lane" % N, seen[-1].split()[3] == "cancel", seen[-1])
    out = first + bts
    context = int(eng.info.get("context", "0"))
    eng.send("GEN 8 " + ",".join(map(str, (prompts[0] * (context // max(1, len(prompts[0])) + 2))[:context + 16])))
    seen = until(eng, lambda l: l.startswith("ERR") or l.startswith("DONE"))
    check("lanes %d: a prompt longer than the context is refused" % N, seen[-1].startswith("ERR"), seen[-1])
    back = idle_ids + idle_out
    done = eng.solo(back, 8, a.keys)[1]
    check("lanes %d: the refusals moved nothing: an unrelated idle conversation continues where it was" % N,
          reused(done) == len(back) - 1, "%d of %d cells reused" % (reused(done), len(back)))
    # the stopped conversation again, with what it generated: it continues in the session it decoded in, every cell
    # it wrote reused (all but its last token, which no window read), whether or not the lanes draft; the refusals
    # above moved nothing; its tokens are the request's alone
    ids = prompts[1] + out
    more, done = eng.solo(ids, 64, a.keys)[:2]
    check("lanes %d: the stopped conversation continues in its lane" % N, reused(done) == len(ids) - 1,
          "%d of %d cells reused" % (reused(done), len(ids)))
    whole = eng.solo(prompts[1], len(out) + 64, a.keys)[0]
    parity("lanes %d: a stopped lane's conversation continued, against it alone" % N, out + more, whole)
    # 6. sessions: a sibling of a decoding lane's conversation copies its start from that lane's session; a lane
    #    reaches the whole context
    if a.long and S >= 2:
        base = filler[:a.long][::-1]   # (a start no session holds yet: only the lane will)
        sib = base + prompts[2][-8:]
        at = log_end(log)
        eng.send("BGEN 0 4096 " + ",".join(map(str, base + prompts[1][-8:])))
        lines = until(eng, lambda l: l.startswith("BADM") or l.startswith("ERR"))
        eng.send("BGEN 1 32 " + ",".join(map(str, sib)))
        seen = until(eng, lambda l: l.startswith("BADM 1") or l.startswith("ERR"))
        lines += seen
        done = next((l for l in seen if l.startswith("DONE")), "")
        toks = [int(l.split()[1]) for l in seen if l.startswith("T ")]
        if seen[-1] == "BADM 1 1":
            more_lines = until(eng, lambda l: l.startswith("BDONE 1"))
            lines += more_lines
            toks += [int(l.split()[2]) for l in more_lines if l.startswith("BT 1 ")]
        # the engine's log says where each request started: the sibling's start copied from the lane's session
        text, _ = log_from(log, at)
        lane_s = re.findall(r"slot 0 decodes in session (\d+)", text)
        copied = re.search(r"prompt cache: session \d+: copied from session %s, (\d+) cells" % lane_s[-1],
                           text) if lane_s else None
        check("lanes %d: a new conversation copies the start a decoding lane holds" % N,
              copied is not None and int(copied.group(1)) >= len(base) // 2 and done != "" and
              reused(done) == int(copied.group(1)) and seen[-1] == "BADM 1 1" and len(toks) >= 2,
              "%s cells copied from the lane's session, %s of %d reused" %
              (copied.group(1) if copied else "no", reused(done) if done else "none", len(sib)))
        stop_slot(eng, 0, lines)
        sib_solo = eng.solo(sib, 32, a.keys)[0]   # (alone after: before, it would have been its own start)
        parity("lanes %d: a conversation started from a decoding lane's cells, against it alone" % N, toks, sib_solo)
        room = 48
        full = (filler * (context // max(1, len(filler)) + 2))[:context - room] if context else []
        if full:
            eng.send("BGEN 0 4096 " + ",".join(map(str, prompts[0])))
            lines = until(eng, lambda l: l.startswith("BADM") or l.startswith("ERR"))
            eng.send("BGEN 1 %d " % (room - 8) + ",".join(map(str, full)))   # (8: the engine keeps them)
            seen = until(eng, lambda l: l.startswith("BDONE 1") or l.startswith("BADM 1 0") or l.startswith("ERR"))
            good, why = decoded(seen, 1, room - 8)
            check("lanes %d: a lane reads a %d-token prompt and decodes to the context's end" % (N, len(full)),
                  good and not seen[-1].startswith("ERR"), why)
            stop_slot(eng, 0, lines + seen)
    eng.close()

print("GATE", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
