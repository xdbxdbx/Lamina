"""flash_lanes_gate.py - the lanes gate for the Flash-Next path (Qwen4-35B-A3B, Qwen3.8-Flash-Next), over the serve
protocol: `lamina-engine --serve --batch N` driven as lamina's server drives it (one admission at a time). GPU.

  python tools/flash_lanes_gate.py --exe build/lamina-engine.exe --args "--native M.gguf --max-context 32768"
                                   [--lanes 2,8] [--mtp] [--exact [--no-cache]] [--n 128] [--long 6000] [--keys "..."]

For each lane count N (a fresh engine each):
1. every prompt alone (GEN) on the engine -> solo tokens;
2. N prompts admitted one after the other (BGEN), then decoding together -> each lane's tokens equal its solo tokens;
3. a long prompt admitted into the last lane while the others decode (its chunks between their windows): every lane,
   the long one too, equal to alone;
4. the protocol's edges: BGEN max_new 1 ends at its admission (BADM 0); a BGEN into a busy slot is refused with
   "ERR BGEN"; BSTOP ends a lane with BDONE cancel; the stopped conversation sent again with its tokens continues
   from the lane that holds it (the engine's log says so: not read again) with --batch-mtp or an engine without the
   draft layer, else is read again through the prompt cache, and equals the same request alone;
5. with --batch-mtp, where the lanes have rows for drafts: each lane's drafts accepted (its log line) at no less than
   3/4 of the share the same request's drafts have alone (a lane drafter's K/V copied wrong lowers it, which the tokens
   alone cannot show).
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
import argparse, re, shlex, sys, tempfile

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
                    re.finditer(r"lamina batch: slot (\d+) \(lane \d+\):.*drafts accepted (\d+) of (\d+)", text)}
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
    # 4. edges
    eng.send("BGEN 0 1 " + ",".join(map(str, prompts[0])))
    seen = until(eng, lambda l: l.startswith("BADM") or l.startswith("ERR"))
    check("lanes %d: BGEN max_new 1 ends at its admission" % N, seen[-1] == "BADM 0 0", seen[-1])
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
    # the stopped conversation again, with what it generated: it comes back from its lane where the lanes draft or the
    # engine has no draft layer (the engine's log says "lane N's conversation continues here"), else it is read again
    # through the prompt cache (the draft layer's K/V holds nothing of a lane's own cells); its tokens are the
    # request's alone either way
    drafting = re.search(r"draft layer loaded", log_from(log, 0)[0]) is not None
    at = log_end(log)
    more = eng.solo(prompts[1] + out, 64, a.keys)[0]
    text, _ = log_from(log, at)
    back = re.search(r"lane \d+'s conversation continues here", text) is not None
    if mtp or not drafting:
        check("lanes %d: the stopped conversation continues from its lane, not read again" % N, back)
    else:
        check("lanes %d: the stopped conversation is read again (the lanes do not draft, the engine does)" % N,
              not back and re.search(r"%d prompt tokens \(\d+ reused\)" % len(prompts[1] + out), text) is not None)
    whole = eng.solo(prompts[1], len(out) + 64, a.keys)[0]
    parity("lanes %d: a stopped lane's conversation continued, against it alone" % N, out + more, whole)
    eng.close()

print("GATE", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
