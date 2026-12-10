"""flash_lanes_gate.py - the lanes gate for the Flash-Next path (Qwen4-35B-A3B, Qwen3.8-Flash-Next), over the serve
protocol: `lamina-engine --serve --batch N` driven as lamina's server drives it (one admission at a time). GPU.

  python tools/flash_lanes_gate.py --exe build/lamina-engine.exe --args "--native M.gguf --max-context 32768"
                                   [--lanes 2,8] [--mtp] [--exact] [--n 128] [--long 6000] [--keys "..."]

For each lane count N (a fresh engine each):
1. every prompt alone (GEN) on the engine -> solo tokens;
2. N prompts admitted one after the other (BGEN), then decoding together -> each lane's tokens equal its solo tokens;
3. a long prompt admitted into the last lane while the others decode (its chunks between their windows): every lane,
   the long one too, equal to alone;
4. the protocol's edges: BGEN max_new 1 ends at its admission (BADM 0); a BGEN into a busy slot is refused with
   "ERR BGEN"; BSTOP ends a lane with BDONE cancel; the stopped conversation admitted again with its tokens continues
   from the lane that holds it and equals the same request alone.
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
  --prompt-cache 0      every prompt read the same way, from an empty sequence
(--max-context then sizes every lane's whole K/V up front: keep it small.)
"""
from pathlib import Path
import argparse, shlex, sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "qwen35"))
from q36_harness import Eng, load_prompts  # noqa: E402  (the engine protocol's driver, shared with the qwen35 path)

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--args", default="")
ap.add_argument("--lanes", default="2,8")
ap.add_argument("--mtp", action="store_true", help="--batch-mtp: each lane drafts")
ap.add_argument("--exact", action="store_true", help="the pins above; lanes must equal alone bit for bit")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--long", type=int, default=6000)
ap.add_argument("--keys", default="")
ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "qwen35" / "parity_prompts.ids"))
ap.add_argument("--log", default=None)
a = ap.parse_args()
prompts = load_prompts(a.prompts)
ok = True
EXACT_ARGS = ["--window-exact", "--adapt-every", "0", "--pcie-frac", "0", "--second-gpu", "-1", "--no-prefill-borrow",
              "--no-kv-grow", "--prompt-cache", "0"]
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
    eng = Eng(a.exe, args, env=EXACT_ENV if a.exact else None,
              log=("%s.%d%s" % (a.log, N, "m" if mtp else "")) if a.log else None)
    check("lanes %d: INFO batch_slots" % N, eng.info.get("batch_slots") == str(N), str(eng.info.get("batch_slots")))
    S = min(N, len(prompts))
    solo = [eng.solo(prompts[i % len(prompts)], a.n, a.keys)[0] for i in range(S)]
    # 2. N lanes together
    r = eng.batch([{"ids": prompts[i % len(prompts)], "n": a.n, "slot": i, "keys": a.keys} for i in range(S)])
    for i in range(S):
        parity("lanes %d: slot %d against alone" % (N, i), r["tokens"][i], solo[i])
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
    # the stopped conversation again, with what it generated: it continues from its lane (the engine's log says
    # "lane N's conversation continues here"), and its tokens are the request's alone
    more = eng.solo(prompts[1] + out, 64, a.keys)[0]
    whole = eng.solo(prompts[1], len(out) + 64, a.keys)[0]
    parity("lanes %d: a stopped lane's conversation continued, against it alone" % N, out + more, whole)
    eng.close()

print("GATE", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
