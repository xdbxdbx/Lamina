"""flash_pool_gate.py - the elastic K/V pool's gate for the Flash-Next path's lanes (Qwen4-35B-A3B, Qwen3.8-Flash-Next),
over the serve protocol: `lamina-engine --serve --batch 2 --kv-pool-tokens C --max-context C`, a pool of one context,
driven as lamina's server drives it (one admission at a time). GPU.

  python tools/flash_pool_gate.py --exe build/lamina-engine.exe --args "--native M.gguf" [--ctx 32768] [--mtp] [--exact]
  python tools/flash_pool_gate.py --exe build/lamina-engine.exe --args "--native M.gguf --kv int8 --expert-cache 5500" \
                                   --wide 8 --ctx 524288

Every engine runs with the experts' places pinned (--adapt-every 0, --pcie-frac 0, --second-gpu -1,
--no-prefill-borrow, LAMINA_IQ_MT_MIN=1) and LAMINA_KV_GROW_FLOOR (the K/V grows into new VRAM only, the expert cache
left whole: give it an --expert-cache that leaves VRAM, such as 9000 slots on a 24 GB card for Qwen4-35B-A3B
IQ4_XS); each request checked for its tokens is run again alone on an engine without lanes.  A lane's window rows
round by the rows beside them (flash_lanes_gate.py), so by default the gate says where a request's tokens first part
from alone and does not fail on it; --exact adds --window-exact (each row computed as alone) and requires them bit for
bit.  With a pool of one context (--ctx: --kv-pool-tokens is the whole pool, all sessions together, and --max-context
each one's own limit), it requires:
1. an idle conversation gives way before a refusal: a lane's conversation of a quarter of the context kept after its
   request, a request of 7/8 of it is read (the engine's log: "gives way") and its tokens are the same request's alone;
2. a lane's next turn past half the pool is not refused: a lane's conversation of 0.6 of the context, then its next
   turn is admitted and continues in its session, every cell of its first turn reused; both turns' tokens are theirs
   alone; with --mtp (--batch-mtp) the next turn's drafts accepted, of those offered, are at least 3/4 of the same
   request's alone (flash_lanes_gate.py's bar: a drafter's K/V wrong lowers it, which the tokens alone cannot show);
3. a full pool refuses a new request and changes nothing: a lane decodes a prompt of 0.6 of the context, a second
   prompt that long is answered `ERR kv_pool_full: ...`, nothing gives way for it (the log), the first lane goes on
   decoding (BT lines after the ERR), and its next turn continues every cell it wrote;
4. a lane the pool cannot back ends alone: a lane of 0.45 of the context decodes, a second takes the longest prompt
   the pool admits beside it (from 0.6 of the context down, 0.02 a refusal, each refusal changing nothing), the two
   decode on (one that ends at its answer's end sends its next turn, up to 6), one ends with BDONE ... pool and the
   other goes on past it;
5. the engine still serves: a short request alone answers;
6. one lane reaches the whole --max-context inside a pool smaller than the lanes' contexts together: a prompt of the
   context less 48 tokens is read in a lane and decodes to the context's end (BDONE, never ERR nor pool).
With --pool P (more than --ctx; two lanes, --kv-pool-tokens P) the pool's whole is P tokens, not one context: each
lane admitted with most of a context beside the other, both decoding at once, a third request refused while they hold
the pool (nothing gives way), and read once they are idle; each lane leaves itself room to decode on through
the checks.
With --wide N (no --kv-pool-tokens; --unpinned: without the pins and the K/V floor, whose room is the VRAM free beside
the expert cache): N lanes at --ctx must start (READY at that context, INFO batch_slots=N, the log's
"the K/V pool") and decode N short prompts together.  Each session reserves addresses for the whole context: on a 4090
under Windows, 6 or more lanes of FP16 K/V at 524,288 left about 15.5 GiB less VRAM free at the start (4 did not);
INT8's half the addresses did not.
"""
from pathlib import Path
import argparse, re, shlex, sys, time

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
ap.add_argument("--pool", type=int, default=0,
                help="a pool of this many tokens, more than one context (2 lanes), its own checks instead")
ap.add_argument("--unpinned", action="store_true", help="--wide without the pins (the K/V floor's room is the VRAM's)")
ap.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "qwen35" / "parity_prompts.ids"))
ap.add_argument("--log", default=str(Path("flash_pool_gate.log").resolve()))
a = ap.parse_args()
if a.unpinned and not a.wide:
    raise SystemExit("--unpinned is --wide's alone: the pool's checks need the pins")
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


def reused(done):
    """A DONE line's prompt cells continued from the cache (DoneField 8)"""
    return int(done.split()[8])


def decoded(lines, slot, max_new):
    """Whether a reply really decoded: (ok, why) from its token lines and its end (BDONE, or DONE where it ended at its
    admission or ran alone): never the finish pool, "length" at all of max_new, "stop" after two tokens at least"""
    n = sum(1 for x in lines if x.startswith("T ") or x.startswith("BT %d " % slot))
    end = next((x for x in reversed(lines) if x.startswith("BDONE %d " % slot) or x.startswith("DONE")), "")
    fin = end.split()[3] if end.startswith("BDONE") else end.split()[5] if end.startswith("DONE") else ""
    ok = (fin == "length" and n == max_new) or (fin == "stop" and n >= 2)
    return ok, "%d tokens, finish %s (%s)" % (n, fin or "none", end or "no end")


def stop_slot(eng, slot, seen):
    """BSTOP `slot` unless its BDONE is among `seen`: the lines read up to its BDONE"""
    if any(x.startswith("BDONE %d " % slot) for x in seen):
        return []
    eng.send("BSTOP %d" % slot)
    return until(eng, lambda x: x.startswith("BDONE %d " % slot))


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
    pins = [] if a.unpinned else PINS + (["--window-exact"] if a.exact else [])
    return shlex.split(a.args) + pins + ["--max-context", str(a.ctx)]


if a.wide:
    eng = Eng(a.exe, base_args() + ["--batch", str(a.wide)], env=None if a.unpinned else ENV, log=a.log)
    check("wide: READY at the context", eng.ready.split()[1] == str(a.ctx), eng.ready)
    check("wide: INFO batch_slots", eng.info.get("batch_slots") == str(a.wide), str(eng.info.get("batch_slots")))
    check("wide: the K/V pool said", "the K/V pool:" in log_text(a.log))
    # each lane is admitted with room to decode on while the others are; once the last is, every lane must decode
    # (a BT line each) before any ends, then they are stopped
    lines = []
    for i in range(a.wide):
        eng.send("BGEN %d 512 %s" % (i, ",".join(map(str, prompts[i % len(prompts)]))))
        seen = until(eng, lambda x, i=i: x.startswith("BADM %d" % i) or x.startswith("ERR"))
        lines += seen
        check("wide: lane %d admitted beside the others" % i, seen[-1] == "BADM %d 1" % i, seen[-1])
    live = set()

    def every(x):
        if x.startswith("BT "):
            live.add(int(x.split()[1]))
        return len(live) == a.wide or x.startswith("BDONE") or x.startswith("ERR")

    t0 = time.time()
    tail = until(eng, every)
    lines += tail
    ended = [x for x in lines if x.startswith("BDONE")]
    check("wide: %d lanes decode together" % a.wide, len(live) == a.wide and not ended,
          "%d decoded after the last admission, %d tokens in %.1f s; %s" %
          (len(live), len(tail), time.time() - t0, ended[0] if ended else "none ended"))
    for i in range(a.wide):
        lines += stop_slot(eng, i, lines)
    eng.close()
    print("GATE", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)

if a.pool:
    # a pool of more than one context: two lanes each hold most of a context at once, which one context's pool could
    # not; a third request while they decode is refused and nothing gives way; once they end it is read
    C, P = a.ctx, a.pool
    if P <= C:
        raise SystemExit("--pool must be more than --ctx")
    # Each lane's conversation leaves it room in its half of the pool for `room` tokens more, and asks for that many:
    # it decodes on (never ended by the pool, nor by its own limit for that long) while the third request is sent
    # and refused; it is stopped once the checks are made.
    room = 4096
    each = min(C - room - 512, P // 2 - room - 512)
    if 2 * each <= C:
        raise SystemExit("--pool %d: two lanes would hold %d tokens, not more than one context (%d): a larger --pool "
                         "or --ctx" % (P, 2 * each, C))
    eng = Eng(a.exe, base_args() + ["--batch", "2", "--kv-pool-tokens", str(P)] + (["--batch-mtp"] if a.mtp else []),
              env=ENV, log=a.log)
    check("pool %d: said" % P, "--kv-pool-tokens" in log_text(a.log))
    lines = []
    for i in range(2):
        eng.send("BGEN %d %d %s" % (i, room, ",".join(map(str, long_prompt(each, 701 + 3313 * i)))))
        seen = until(eng, lambda x: x.startswith("BADM %d" % i) or x.startswith("ERR"))
        lines += seen
        check("pool %d: lane %d admitted with %d tokens beside the other" % (P, i, each), seen[-1] == "BADM %d 1" % i,
              seen[-1])
    at = len(log_text(a.log))
    third = long_prompt(C // 2, 9001)
    eng.send("GEN 8 " + ",".join(map(str, third)))   # (at once: both lanes decode)
    seen = until(eng, lambda x: x.startswith("DONE") or x.startswith("ERR"))
    lines += seen
    lines += until(eng, lambda x: x.startswith("BT 1 ") or x.startswith("BDONE"))
    lines += until(eng, lambda x: x.startswith("BT 0 ") or x.startswith("BDONE"))
    ended = [x for x in lines if x.startswith("BDONE")]
    check("pool %d: both lanes decode together, %d tokens held (more than one context)" % (P, 2 * each),
          not ended and any(x.startswith("BT 0 ") for x in lines) and any(x.startswith("BT 1 ") for x in lines),
          "a lane ended first: %s" % ended[0] if ended else "")
    check("pool %d: a third request while both decode is refused kv_pool_full" % P,
          seen[-1].startswith("ERR kv_pool_full"), seen[-1])
    check("pool %d: nothing gave way for it" % P, "gives way" not in log_text(a.log)[at:])
    for i in range(2):
        lines += stop_slot(eng, i, lines)
    toks, done, _, _ = eng.solo(third, 8)
    check("pool %d: with the lanes idle, the third request is read (their conversations give way)" % P,
          len(toks) >= 2 and done.split()[5] != "pool", done)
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
check("1: the idle conversation gave way", "gives way" in log_text(a.log))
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
done2 = next((x for x in seen if x.startswith("DONE")), "")
check("2: it continues in its session", done2 != "" and reused(done2) >= len(turn1) + len(out1) - 1,
      "%s of %d cells reused" % (reused(done2) if done2 else "none", len(turn1) + len(out1)))
if seen[-1] == "BADM 0 1":
    rest = until(eng, lambda x: x.startswith("BDONE 0"))
    out2 += [int(x.split()[2]) for x in rest if x.startswith("BT 0 ")]
same.append(("2: the lane's next turn", turn2, 32, out2))
lane_rates = re.findall(r"slot 0 \(session \d+\): .*drafts accepted (\d+) of (\d+)", log_text(a.log))

# 3. a full pool refuses a new request; the decoding lane goes on.  An unrelated small conversation, idle, kept from
# before: it survives the refusal
idle_ids = prompts[3 % len(prompts)]
idle_out = eng.solo(idle_ids, 16)[0]
lane0 = long_prompt(C * 6 // 10, 2203)
eng.send("BGEN 0 %d %s" % (C // 4, ",".join(map(str, lane0))))
seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
check("3: a prompt of 0.6 of the context decodes in lane 0", seen[-1] == "BADM 0 1", seen[-1])
lane0_out = [int(x.split()[1]) for x in seen if x.startswith("T ")]
at = len(log_text(a.log))
eng.send("BGEN 1 64 " + ",".join(map(str, long_prompt(C * 6 // 10, 4091))))
seen = until(eng, lambda x: x.startswith("BADM") or x.startswith("ERR"))
lane0_out += [int(x.split()[2]) for x in seen if x.startswith("BT 0 ")]
check("3: a second one is refused kv_pool_full", seen[-1].startswith("ERR kv_pool_full"), seen[-1])
check("3: nothing gave way for the refused request", "gives way" not in log_text(a.log)[at:])
after = until(eng, lambda x: x.startswith("BT 0 ") or x.startswith("BDONE 0"))
lane0_out += [int(x.split()[2]) for x in after if x.startswith("BT 0 ")]
check("3: lane 0 decodes on after the refusal", after[-1].startswith("BT 0 "), after[-1])
eng.send("BSTOP 0")
lane0_out += [int(x.split()[2]) for x in until(eng, lambda x: x.startswith("BDONE 0")) if x.startswith("BT 0 ")]
turn = lane0 + lane0_out
toks, done, _, _ = eng.solo(turn, 8)
check("3: lane 0's next turn continues every cell it wrote", reused(done) == len(turn) - 1,
      "%d of %d cells reused" % (reused(done), len(turn)))
back = idle_ids + idle_out
done = eng.solo(back, 8)[1]
check("3: an unrelated idle conversation survived the refusal", reused(done) == len(back) - 1,
      "%d of %d cells reused" % (reused(done), len(back)))

# 4. a lane the pool cannot back ends alone; the other goes on.  A lane that ends at its answer's end first sends its
# next turn (up to 6), so the two keep growing until the pool is full
conv = {0: long_prompt(C * 45 // 100, 17), 1: []}
got, turns, ends = {0: [], 1: []}, {0: 0, 1: 0}, []   # ends: (slot, finish) as they come


def on_line(line):
    f = line.split()
    if line.startswith("BT "):
        got[int(f[1])].append(int(f[2]))
    elif line.startswith("BDONE "):
        ends.append((int(f[1]), f[3]))


def admit(i):
    """slot i's conversation admitted (the other lane's lines read meanwhile): its BADM or ERR line"""
    got[i] = []
    eng.send("BGEN %d %d %s" % (i, C - 16 - len(conv[i]), ",".join(map(str, conv[i]))))   # (to the context's end)
    while True:
        line = eng.line(1800)
        if line is None:
            raise SystemExit("engine died")
        if line.startswith("T "):
            got[i].append(int(line.split()[1]))
        elif line.startswith("BADM") or line.startswith("ERR"):
            return line
        else:
            on_line(line)


r = admit(0)
check("4: lane 0 admitted", r == "BADM 0 1", r)
for pct in range(60, 18, -2):   # lane 1 the longest prompt the pool takes beside it (a refusal changes nothing)
    conv[1] = long_prompt(C * pct // 100, 1318)
    r = admit(1)
    if not r.startswith("ERR kv_pool_full"):
        break
check("4: lane 1 admitted at the longest prompt the pool takes (%d%% of the context)" % pct, r == "BADM 1 1", r)
pooled, outcome = None, None
while outcome is None:
    while ends and outcome is None:
        j, fin = ends.pop(0)
        if fin == "pool" and pooled is None:
            pooled = j
        elif pooled is not None:
            outcome = "slot %d ended %s after slot %d's pool, without decoding past it" % (j, fin, pooled)
        elif turns[j] >= 6:
            outcome = "no lane ended with pool in 6 turns each"
        else:   # its next turn
            conv[j] = conv[j] + got[j] + prompts[2][-8:]
            turns[j] += 1
            r = admit(j)
            if r != "BADM %d 1" % j:
                outcome = "slot %d's turn %d not admitted: %s" % (j, turns[j] + 1, r)
    if outcome is not None:
        break
    line = eng.line(1800)
    if line is None:
        raise SystemExit("engine died")
    on_line(line)
    if pooled is not None and line.startswith("BT %d " % (1 - pooled)):   # the other decodes past it: stopped here
        eng.send("BSTOP %d" % (1 - pooled))
        until(eng, lambda x: x.startswith("BDONE %d " % (1 - pooled)))
        outcome = "ok"
check("4: one lane ends with finish pool, the other goes on past it", outcome == "ok",
      "%s (turns %s)" % (outcome, turns))

# 5. still serving
toks, done, _, _ = eng.solo(prompts[0], 16)
check("5: a request alone answers", len(toks) > 0, done)

# 6. one lane reaches the whole context in a pool of one context (the idle sessions' conversations give way)
full = long_prompt(C - 48, 5003)
eng.send("BGEN 1 40 " + ",".join(map(str, full)))   # (8: the engine keeps them)
seen = until(eng, lambda x: x.startswith("BDONE 1") or x.startswith("BADM 1 0") or x.startswith("ERR"))
good, why = decoded(seen, 1, 40)
check("6: a lane reads %d tokens and decodes to the context's end in the pool" % len(full),
      good and not any(x.startswith("DONE") and x.split()[5] == "pool" for x in seen), why)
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
