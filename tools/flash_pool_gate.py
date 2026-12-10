"""flash_pool_gate.py - the elastic K/V pool's gate for the Flash-Next path's lanes (Qwen4-35B-A3B, Qwen3.8-Flash-Next),
over the serve protocol: `lamina-engine --serve --batch 2 --kv-pool-tokens C --max-context C`, a pool of one context,
driven as lamina's server drives it (one admission at a time). GPU.

  python tools/flash_pool_gate.py --exe build/lamina-engine.exe --args "--native M.gguf" [--ctx 32768] [--mtp] [--exact]
  python tools/flash_pool_gate.py --exe build/lamina-engine.exe --args "--native M.gguf" --wide 8 --ctx 524288

Every engine runs with the experts' places pinned (--adapt-every 0, --pcie-frac 0, --second-gpu -1,
--no-prefill-borrow, LAMINA_IQ_MT_MIN=1) and LAMINA_KV_GROW_FLOOR (the K/V grows into new VRAM only, the expert cache
left whole); each request checked for its tokens is run again alone on an engine without lanes.  A lane's window rows
round by the rows beside them (flash_lanes_gate.py), so by default the gate says where a request's tokens first part
from alone and does not fail on it; --exact adds --window-exact (each row computed as alone) and requires them bit for
bit.  With a pool of one context (--ctx), it requires:
1. an idle lane's conversation gives way: a lane's conversation of a quarter of the context kept after its request, a
   request of 7/8 of it is read (the engine's log: "is dropped") and its tokens are the same request's alone;
2. a lane's next turn past half the pool is not refused: a lane's conversation of 0.6 of the context, then its next
   turn comes back with its K/V (the log: "continues here with its K/V"); both turns' tokens are theirs alone; with
   --mtp (--batch-mtp) the next turn's drafts accepted, of those offered, are at least 3/4 of the same request's alone
   (flash_lanes_gate.py's bar: a drafter's K/V moved wrong lowers it, which the tokens alone cannot show);
3. a full pool refuses a new request: a lane decodes a prompt of 0.6 of the context, a second prompt that long is
   answered `ERR kv_pool_full: ...`, and the first lane goes on decoding (BT lines after the ERR);
4. a lane the pool cannot back ends alone: two lanes of 0.45 of the context each decode on, one ends with BDONE ...
   pool and the other goes on past it;
5. the engine still serves: a short request alone answers.
With --wide N (no --kv-pool-tokens): N lanes at --ctx must start (READY at that context, INFO batch_slots=N, the log's
"the K/V pool") and decode N short prompts together.
"""
from pathlib import Path
import argparse, re, shlex, sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "qwen35"))
from q36_harness import Eng, load_prompts  # noqa: E402  (the engine protocol's driver, shared with the qwen35 path)

PINS = ["--adapt-every", "0", "--pcie-frac", "0", "--second-gpu", "-1", "--no-prefill-borrow"]
ENV = {"LAMINA_IQ_MT_MIN": "1", "LAMINA_KV_GROW_FLOOR": "1000000000"}

ap = argparse.ArgumentParser()
ap.add_argument("--exe", required=True)
ap.add_argument("--args", default="")
ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--mtp", action="store_true", help="--batch-mtp: each lane drafts")
ap.add_argument("--exact", action="store_true", help="--window-exact: the tokens must equal alone bit for bit")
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


def parts(x, y):
    return next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))


def long_prompt(n, salt):
    """`n` tokens of the prompts' text, starting `salt` tokens in (two of them share no start)"""
    filler = []
    while len(filler) < n + salt:
        for p in prompts:
            filler += p[3:-8] if len(p) > 12 else p
    return filler[salt:salt + n - 8] + prompts[1][-8:]


def until(eng, pred):
    out = []
    while True:
        line = eng.line(1800)
        if line is None:
            raise SystemExit("engine died")
        out.append(line)
        if pred(line):
            return out


def log_text(path):
    return Path(path).read_text(errors="replace") if Path(path).exists() else ""


def base_args():
    return shlex.split(a.args) + PINS + (["--window-exact"] if a.exact else []) + ["--max-context", str(a.ctx)]


if a.wide:
    eng = Eng(a.exe, base_args() + ["--batch", str(a.wide)], env=ENV, log=a.log)
    check("wide: READY at the context", eng.ready.split()[1] == str(a.ctx), eng.ready)
    check("wide: INFO batch_slots", eng.info.get("batch_slots") == str(a.wide), str(eng.info.get("batch_slots")))
    check("wide: the K/V pool said", "the K/V pool:" in log_text(a.log))
    r = eng.batch([{"ids": prompts[i % len(prompts)], "n": 64, "slot": i} for i in range(a.wide)])
    check("wide: %d lanes decode together" % a.wide, all(len(t) > 0 for t in r["tokens"]),
          "%.1f tok/s aggregate" % r["tail_tok_s"])
    eng.close()
    print("GATE", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)

C = a.ctx
lane_args = base_args() + ["--batch", "2", "--kv-pool-tokens", str(C)] + (["--batch-mtp"] if a.mtp else [])
eng = Eng(a.exe, lane_args, env=ENV, log=a.log)
check("the pool of one context said", "--kv-pool-tokens" in log_text(a.log))
same = []   # (name, ids, n, the tokens with lanes): each run again alone below

# 1. an idle lane's conversation gives way
r = eng.batch([{"ids": long_prompt(C // 4, 0), "n": 32, "slot": 0}])
check("1: a lane's request ends, its conversation kept", len(r["tokens"][0]) > 0)
big = long_prompt(C * 7 // 8, 977)
toks, done, _, _ = eng.solo(big, 16)
check("1: a request of 7/8 of the context answers", len(toks) > 0, done)
check("1: the idle lane's conversation gave way", "is dropped" in log_text(a.log))
same.append(("1: the request read after a give-way", big, 16, toks))

# 2. a lane's next turn past half the pool comes back with its K/V
turn1 = long_prompt(C * 6 // 10, 31)
r = eng.batch([{"ids": turn1, "n": 32, "slot": 0}])
out1 = r["tokens"][0]
same.append(("2: a lane's first turn of 0.6 of the context", turn1, 32, out1))
turn2 = turn1 + out1 + prompts[2][-8:]
eng.send("BGEN 0 32 " + ",".join(map(str, turn2)))
seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
check("2: its next turn is admitted, not refused", seen[-1] == "BADM 0 1", seen[-1])
out2 = [int(x.split()[1]) for x in seen if x.startswith("T ")]
if seen[-1] == "BADM 0 1":
    rest = until(eng, lambda x: x.startswith("BDONE 0"))
    out2 += [int(x.split()[2]) for x in rest if x.startswith("BT 0 ")]
check("2: it came back with its K/V", "continues here with its K/V" in log_text(a.log))
same.append(("2: the lane's next turn", turn2, 32, out2))
lane_rates = re.findall(r"slot 0 \(lane \d+\): .*drafts accepted (\d+) of (\d+)", log_text(a.log))

# 3. a full pool refuses a new request; the decoding lane goes on
lane0 = long_prompt(C * 6 // 10, 2203)
eng.send("BGEN 0 %d %s" % (C // 4, ",".join(map(str, lane0))))
seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
check("3: a prompt of 0.6 of the context decodes in lane 0", seen[-1] == "BADM 0 1", seen[-1])
eng.send("BGEN 1 64 " + ",".join(map(str, long_prompt(C * 6 // 10, 4091))))
seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
check("3: a second one is refused kv_pool_full", seen[-1].startswith("ERR kv_pool_full"), seen[-1])
after = until(eng, lambda x: x.startswith("BT 0 ") or x.startswith("BDONE 0"))
check("3: lane 0 decodes on after the refusal", after[-1].startswith("BT 0 "), after[-1])
eng.send("BSTOP 0")
until(eng, lambda x: x.startswith("BDONE 0"))

# 4. a lane the pool cannot back ends alone; the other goes on
for i in range(2):
    ids = long_prompt(C * 45 // 100, 17 + 1301 * i)
    eng.send("BGEN %d %d %s" % (i, C // 2, ",".join(map(str, ids))))
    seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
    check("4: lane %d admitted" % i, seen[-1] == "BADM %d 1" % i, seen[-1])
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
check("4: one lane ends with finish pool, the other goes on past it", sorted(ends.values()) == ["on", "pool"],
      str(ends))

# 5. still serving
toks, done, _, _ = eng.solo(prompts[0], 16)
check("5: a request alone answers", len(toks) > 0, done)
eng.close()

# the same requests alone, on an engine without lanes under the same pins
solo = Eng(a.exe, base_args(), env=ENV, log=a.log + ".solo")
for name, ids, n, got in same:
    want, done, _, _ = solo.solo(ids, n)
    if a.exact:
        check(name + ": its tokens are its own alone", got == want,
              "" if got == want else "parts at token %d" % parts(got, want))
    else:
        print("NOTE %s: %s" % (name, "equal to alone" if got == want else "parts from alone at token %d" %
                               parts(got, want)), flush=True)
    if a.mtp and name.startswith("2: the lane's next turn"):
        f = done.split()
        solo_rate = int(f[6]) / max(1, int(f[7]))
        lane_rate = int(lane_rates[-1][0]) / max(1, int(lane_rates[-1][1])) if lane_rates else 0.0
        check("2: --batch-mtp: the next turn's drafts accepted, against alone", lane_rate >= 0.75 * solo_rate,
              "lane %.3f, alone %.3f" % (lane_rate, solo_rate))
solo.close()
print("GATE", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
