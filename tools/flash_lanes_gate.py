"""flash_lanes_gate.py - the lanes gate for the Flash-Next path (Qwen4-35B-A3B, Qwen3.8-Flash-Next), over the serve
protocol: `lamina-engine --serve --batch N` driven as lamina's server drives it (one admission at a time). GPU.

  python tools/flash_lanes_gate.py --exe build/lamina-engine.exe --args "--native M.gguf --max-context 32768"
                                   [--lanes 2,8] [--mtp] [--n 128] [--long 6000] [--keys "temperature=0.7 seed=3"]

For each lane count N (a fresh engine each):
1. every prompt alone (GEN) on the engine -> solo tokens;
2. N prompts admitted one after the other (BGEN), then decoding together -> each lane's tokens equal its solo tokens;
3. a long prompt admitted into the last lane while the others decode (its chunks between their windows): every lane,
   the long one too, equal to alone;
4. the protocol's edges: BGEN max_new 1 ends at its admission (BADM 0); a BGEN into a busy slot is refused with
   "ERR BGEN"; BSTOP ends a lane with BDONE cancel; the stopped conversation admitted again with its tokens continues
   from the lane that holds it and equals the same request alone.
Greedy parity is exact where no near-tie parts a lane's rows from the solo window's (the verify window's projections
round by its row count: verify.hpp); a difference names the slot and the token where it parts.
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
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--long", type=int, default=6000)
ap.add_argument("--keys", default="")
ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "qwen35" / "parity_prompts.ids"))
ap.add_argument("--log", default=None)
a = ap.parse_args()
prompts = load_prompts(a.prompts)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" - " + extra if extra else ""), flush=True)


def parts(x, y):
    return next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))


def until(eng, pred):
    out = []
    while True:
        l = eng.line(600)
        if l is None:
            raise SystemExit("engine died")
        out.append(l)
        if pred(l):
            return out


for N in [int(x) for x in a.lanes.split(",") if x]:
    args = shlex.split(a.args) + ["--batch", str(N)] + (["--batch-mtp"] if a.mtp else [])
    eng = Eng(a.exe, args, log=(a.log + ".%d" % N) if a.log else None)
    check("lanes %d: INFO batch_slots" % N, eng.info.get("batch_slots") == str(N), str(eng.info.get("batch_slots")))
    S = min(N, len(prompts))
    solo = [eng.solo(prompts[i % len(prompts)], a.n, a.keys)[0] for i in range(S)]
    # 2. N lanes together
    r = eng.batch([{"ids": prompts[i % len(prompts)], "n": a.n, "slot": i, "keys": a.keys} for i in range(S)])
    for i in range(S):
        x, y = r["tokens"][i], solo[i]
        check("lanes %d: slot %d equals alone" % (N, i), x == y, "" if x == y else "parts at token %d" % parts(x, y))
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
        same = [rr["tokens"][i] == solo2[i] for i in range(S - 1)] + [rr["tokens"][S - 1] == long_solo]
        check("lanes %d: a %d-token prompt read beside %d decoding lanes" % (N, len(longids), S - 1), all(same),
              "admissions at %s s" % ["%.2f" % t for t in rr["admit_stamps"]])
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
    check("lanes %d: a stopped lane's conversation continued equals it alone" % N, out + more == whole,
          "" if out + more == whole else "parts at token %d" % parts(out + more, whole))
    eng.close()

print("GATE", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
