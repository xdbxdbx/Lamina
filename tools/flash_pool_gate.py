"""flash_pool_gate.py - the elastic K/V pool's gate for the Flash-Next path's lanes (Qwen4-35B-A3B, Qwen3.8-Flash-Next),
over the serve protocol: `lamina-engine --serve --batch N --kv-pool-tokens C --max-context C`, a pool of one context,
driven as lamina's server drives it (one admission at a time). GPU.

  python tools/flash_pool_gate.py --exe build/lamina-engine.exe --args "--native M.gguf" [--ctx 32768] [--log pool.log]
  python tools/flash_pool_gate.py --exe build/lamina-engine.exe --args "--native M.gguf" --wide 8 --ctx 524288

With a pool of one context (--ctx, 2 lanes):
1. an idle lane's conversation gives way first: a lane's conversation kept after its request, then a request that
   needs most of the pool is read (the engine's log: "gives way, parked") and answers;
2. a full pool refuses a new request: a lane decodes a prompt of 0.6 of the context, a second prompt that long is
   answered `ERR kv_pool_full: ...`, and the first lane goes on decoding (BT lines after the ERR, its BDONE);
3. a lane the pool cannot back ends alone: two lanes of 0.45 of the context each decode on, one ends with BDONE ...
   pool and the other goes on past it;
4. the engine still serves: a short request alone answers.
With --wide N (no --kv-pool-tokens): N lanes at --ctx start (READY at that context, INFO batch_slots=N, the engine's log
"the K/V pool") and decode N short prompts together - 8 lanes at 524,288 on Qwen4 fit in the pool of one context.
"""
from pathlib import Path
import argparse, shlex, sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "qwen35"))
from q36_harness import Eng, load_prompts  # noqa: E402  (the engine protocol's driver, shared with the qwen35 path)

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--args", default="")
ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--wide", type=int, default=0, help="N lanes at --ctx with the default pool instead")
ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "qwen35" / "parity_prompts.ids"))
ap.add_argument("--log", default=str(Path("flash_pool_gate.log").resolve()))
a = ap.parse_args()
prompts = load_prompts(a.prompts)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" - " + extra if extra else ""), flush=True)


def long_prompt(n, salt):
    """`n` tokens of the prompts' text, starting `salt` tokens in (two of them share no start)"""
    filler = []
    while len(filler) < n + salt:
        for p in prompts:
            filler += p[3:-8] if len(p) > 12 else p
    return filler[salt:salt + n - 8] + prompts[1][-8:]


def until(eng, pred, seen=None):
    out = []
    while True:
        line = eng.line(1800)
        if line is None:
            raise SystemExit("engine died")
        out.append(line)
        if seen is not None:
            seen.append(line)
        if pred(line):
            return out


def log_text():
    return Path(a.log).read_text(errors="replace") if Path(a.log).exists() else ""


if a.wide:
    eng = Eng(a.exe, shlex.split(a.args) + ["--max-context", str(a.ctx), "--batch", str(a.wide)], log=a.log)
    check("wide: READY at the context", eng.ready.split()[1] == str(a.ctx), eng.ready)
    check("wide: INFO batch_slots", eng.info.get("batch_slots") == str(a.wide), str(eng.info.get("batch_slots")))
    check("wide: the K/V pool said", "the K/V pool:" in log_text())
    r = eng.batch([{"ids": prompts[i % len(prompts)], "n": 64, "slot": i} for i in range(a.wide)])
    check("wide: %d lanes decode together" % a.wide, all(len(t) > 0 for t in r["tokens"]),
          "%.1f tok/s aggregate" % r["tail_tok_s"])
    eng.close()
    print("GATE", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)

C = a.ctx
eng = Eng(a.exe, shlex.split(a.args) + ["--max-context", str(C), "--batch", "2", "--kv-pool-tokens", str(C)],
          log=a.log)
check("the pool of one context said", "--kv-pool-tokens" in log_text())

# 1. an idle lane's conversation gives way first
r = eng.batch([{"ids": long_prompt(C // 4, 0), "n": 32, "slot": 0}])
check("1: a lane's request ends, its conversation kept", len(r["tokens"][0]) > 0)
toks, done, _, _ = eng.solo(long_prompt(C * 7 // 8, 977), 16)
check("1: a request of 7/8 of the context answers", len(toks) > 0, done)
check("1: the idle lane's conversation gave way, parked", "gives way, parked" in log_text())

# 2. a full pool refuses a new request; the decoding lane goes on
lane0 = long_prompt(C * 6 // 10, 31)
eng.send("BGEN 0 %d %s" % (C // 4, ",".join(map(str, lane0))))
seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
check("2: a prompt of 0.6 of the context decodes in lane 0", seen[-1] == "BADM 0 1", seen[-1])
eng.send("BGEN 1 64 " + ",".join(map(str, long_prompt(C * 6 // 10, 4091))))
seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
check("2: a second one is refused kv_pool_full", seen[-1].startswith("ERR kv_pool_full"), seen[-1])
after = until(eng, lambda x: x.startswith("BT 0 ") or x.startswith("BDONE 0"))
check("2: lane 0 decodes on after the refusal", after[-1].startswith("BT 0 "), after[-1])
eng.send("BSTOP 0")
until(eng, lambda x: x.startswith("BDONE 0"))

# 3. a lane the pool cannot back ends alone; the other goes on
reqs = [{"ids": long_prompt(C * 45 // 100, 17 + 1301 * i), "n": C // 2, "slot": i} for i in range(2)]
for i, q in enumerate(reqs):
    eng.send("BGEN %d %d %s" % (i, q["n"], ",".join(map(str, q["ids"]))))
    seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
    check("3: lane %d admitted" % i, seen[-1] == "BADM %d 1" % i, seen[-1])
ends = {}   # slot -> its finish; "on": it decoded past the other's end (then stopped here)
while len(ends) < 2:
    line = eng.line(1800)
    if line is None:
        raise SystemExit("engine died")
    f = line.split()
    if line.startswith("BDONE "):
        ends[int(f[1])] = f[3]
    elif line.startswith("BT ") and ends and int(f[1]) not in ends:
        eng.send("BSTOP " + f[1])
        until(eng, lambda x, s=f[1]: x.startswith("BDONE " + s + " "))
        ends[int(f[1])] = "on"
check("3: one lane ends with finish pool, the other goes on past it", sorted(ends.values()) == ["on", "pool"],
      str(ends))

# 4. still serving
toks, done, _, _ = eng.solo(prompts[0], 16)
check("4: a request alone answers", len(toks) > 0, done)
eng.close()
print("GATE", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
