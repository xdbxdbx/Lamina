"""lamina's HTTP behavior on the scripted (mock) engine, against the recorded answers in http_golden.json.

The requests cover the OpenAI, Anthropic and Responses APIs (streamed and not, tools, structured output, thinking
budgets, stop strings, the guards), the errors, the security checks (Host, Origin, API keys) and the endpoints the web
app and the Monitor read; each API answers each of the scripts once, a server a script. An answer is recorded as its
status and headers on one line, then its body's bytes (a line each streamed event), the ids, timestamps, timings and
this PC's readings masked: a change of a key's order, of a number's form or of a header shows. The answers were
recorded from lamina once it answered as the Python server it was ported from did, request by request.

    set LAMINA_TEST_GGUF=<a Qwen3.8-Flash-Next GGUF (its first shard), or its metadata alone (tools/gguf_header.py)>
    python -m unittest discover -s tests/server            (from the clone's folder; skipped without the variable)
    python tests/server/test_http.py --record               writes http_golden.json from the server as it is now
    python tests/server/test_http.py --ab OLD NEW           two servers' answers compared (OLD, NEW: lamina binaries)
"""
import difflib
import json
import os
import re
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from json.decoder import scanstring
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
GOLDEN = HERE / "http_golden.json"


def server_exe() -> Path:
    exe = os.environ.get("LAMINA_SERVER")
    if exe:
        return Path(exe)
    return ROOT / "build" / ("lamina.exe" if os.name == "nt" else "lamina")


SCRIPTS = [
    "Let me think about it.</think>\n\nHello there, this is the answer.",
    "Checking the weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>",
    "</think>\n\n{\"name\": \"Ada\", \"age\": 36}",
    "Short thought.</think>\n\nOne. Two. STOP here. Three.",
    "Plain answer without thinking markers.",
    "Thinking.</think>\n\nThe file says: <think> is a tag and </tool_call> too.",
    "Thinking.</think>\n\n" + " a" * 300,
    "Two calls.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n"
    "</tool_call>\n<tool_call>\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>",
]

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}},
         {"type": "function", "function": {"name": "get_time", "description": "Time in a zone",
                                           "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}}}]
A_TOOLS = [{"name": "get_weather", "description": "Weather of a city",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
R_TOOLS = [{"type": "function", "name": "get_weather", "description": "Weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def msgs(text="Hi"):
    return [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": text}]


def chat(**kw):
    return {"model": "m", "messages": msgs(), **kw}


# each API streamed and not, on a server of one script (a phase a script: s0, s1, ...)
SCRIPT_CASES = [("chat", "POST", "/v1/chat/completions", chat(tools=TOOLS), {}),
                ("chat-stream", "POST", "/v1/chat/completions", chat(tools=TOOLS, stream=True), {}),
                ("messages", "POST", "/v1/messages", {"model": "m", "max_tokens": 200, "system": "Be brief.",
                                                      "messages": [{"role": "user", "content": "Hi"}], "tools": A_TOOLS}, {}),
                ("messages-stream", "POST", "/v1/messages", {"model": "m", "max_tokens": 200, "stream": True,
                                                             "messages": [{"role": "user", "content": "Hi"}], "tools": A_TOOLS}, {}),
                ("responses", "POST", "/v1/responses", {"model": "m", "input": "Hi", "tools": R_TOOLS}, {}),
                ("responses-stream", "POST", "/v1/responses", {"model": "m", "input": "Hi", "stream": True, "tools": R_TOOLS}, {})]

CASES = []   # (name, method, path, body or None, headers), on a server that takes the scripts in turn


def case(name, method, path, body=None, headers=None):
    CASES.append((name, method, path, body, headers or {}))


# every request the engine answers takes the next script (by position)
case("chat-stop", "POST", "/v1/chat/completions", chat(stop=["STOP"]))
case("chat-json", "POST", "/v1/chat/completions", chat(response_format={"type": "json_object"}))
case("chat-max-tokens", "POST", "/v1/chat/completions", chat(max_tokens=3))
case("chat-no-think", "POST", "/v1/chat/completions", chat(chat_template_kwargs={"enable_thinking": False}))
case("chat-effort", "POST", "/v1/chat/completions", chat(reasoning_effort="low"))
case("chat-forced", "POST", "/v1/chat/completions", chat(tools=TOOLS, tool_choice={"type": "function",
                                                                                      "function": {"name": "get_weather"}}))
case("chat-required", "POST", "/v1/chat/completions", chat(tools=TOOLS, tool_choice="required"))
case("chat-history", "POST", "/v1/chat/completions", {"model": "m", "messages": msgs() + [
    {"role": "assistant", "content": "Hello", "reasoning_content": "thinking"},
    {"role": "user", "content": "And now?"}]})
case("chat-tool-result", "POST", "/v1/chat/completions", {"model": "m", "tools": TOOLS, "messages": msgs() + [
    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}]})
case("count-tokens", "POST", "/v1/messages/count_tokens", {"model": "m", "messages": [{"role": "user", "content": "Hi"}]})
case("chat-budget", "POST", "/v1/chat/completions", chat(reasoning_budget_tokens=3))
case("chat-budget-stream", "POST", "/v1/chat/completions", chat(reasoning_budget_tokens=2, stream=True))
case("chat-answer-room", "POST", "/v1/chat/completions", chat(max_tokens=1024))
case("chat-small-max", "POST", "/v1/chat/completions", chat(max_tokens=12))
case("messages-budget", "POST", "/v1/messages", {"model": "m", "max_tokens": 300, "thinking": {"type": "enabled", "budget_tokens": 4},
                                                  "messages": [{"role": "user", "content": "Hi"}]})
case("messages-stop", "POST", "/v1/messages", {"model": "m", "max_tokens": 300, "stop_sequences": ["Two"],
                                                "messages": [{"role": "user", "content": "Hi"}]})
case("messages-no-think", "POST", "/v1/messages", {"model": "m", "max_tokens": 300, "thinking": {"type": "disabled"},
                                                    "messages": [{"role": "user", "content": "Hi"}]})
case("chat-stop-stream", "POST", "/v1/chat/completions", chat(stop="Two", stream=True))
case("chat-seed-temp", "POST", "/v1/chat/completions", chat(temperature=0.5, top_p=0.9, top_k=10, seed=7, presence_penalty=0.5))
case("chat-image-no-vision", "POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})
case("chat-video-no-vision", "POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What happens?"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}]})
case("responses-video-no-vision", "POST", "/v1/responses", {"model": "m", "input": [{"role": "user", "content": [
    {"type": "input_text", "text": "What happens?"}, {"type": "input_video", "video_url": "data:video/mp4;base64,AAAA"}]}]})
case("chat-lamina-prefix", "POST", "/v1/chat/completions", {**chat(), "lamina_prefix": {"messages": 1}})
case("chat-lamina-prefix-bad", "POST", "/v1/chat/completions", {**chat(), "lamina_prefix": {"messages": 0}})
case("responses-json", "POST", "/v1/responses", {"model": "m", "input": "Give JSON", "text": {"format": {"type": "json_object"}}})
case("chat-json-schema", "POST", "/v1/chat/completions", chat(response_format={"type": "json_schema", "json_schema": {
    "name": "p", "schema": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                            "required": ["name", "age"]}}}))
# errors (no script used)
case("bad-json", "POST", "/v1/chat/completions", "{not json")
case("not-object", "POST", "/v1/chat/completions", "[1, 2]")
case("too-deep", "POST", "/v1/chat/completions", "[" * 1001 + "]" * 1001)   # past Python's recursion limit
case("deep", "POST", "/v1/chat/completions", '{"model": "m", "messages": ' + "[" * 998 + "]" * 998 + "}")
case("bad-messages", "POST", "/v1/chat/completions", {"model": "m", "messages": 5})
case("bad-temperature", "POST", "/v1/chat/completions", chat(temperature="hot"))
case("bad-stop", "POST", "/v1/chat/completions", chat(stop=5))
case("bad-effort", "POST", "/v1/chat/completions", chat(reasoning_effort="extreme"))
case("bad-budget", "POST", "/v1/chat/completions", chat(reasoning_budget_tokens=-3))
case("bad-tool-choice", "POST", "/v1/chat/completions", chat(tools=TOOLS, tool_choice={"type": "function",
                                                                                          "function": {"name": "nope"}}))
case("bad-logit-bias", "POST", "/v1/chat/completions", chat(logit_bias={"x": 1}))
case("too-long", "POST", "/v1/chat/completions", chat(max_tokens=10 ** 7, fit_max_tokens=False))
case("responses-retrieve", "POST", "/v1/responses/resp_x", {"model": "m"})
case("images-off", "POST", "/v1/images/generations", {"prompt": "a cat"})
case("unknown-post", "POST", "/v1/unknown", {"x": 1})
case("form-page", "POST", "/v1/chat/completions", chat(), {"Origin": "https://evil.example.com", "Content-Type": "text/plain"})
case("rebinding", "GET", "/health", None, {"Host": "evil.example.com"})
case("health", "GET", "/health")
case("models", "GET", "/v1/models")
case("models2", "GET", "/models")
case("props", "GET", "/props")
case("props-bad", "GET", "/props?model=nope")
case("slots", "GET", "/slots")
case("status", "GET", "/status")
case("settings", "GET", "/settings")
case("mcp", "GET", "/mcp")
case("config", "GET", "/config")
case("unknown-get", "GET", "/nope")
case("settings-post-foreign", "POST", "/settings", {"defaults": {"temperature": 0.5}},
     {"Origin": "https://evil.example.com"})
case("settings-post-bad", "POST", "/settings", {"x": 1})
case("settings-post", "POST", "/settings", {"defaults": {"temperature": 0.5, "top_k": 30}})
case("settings-after", "GET", "/settings")
case("chat-shared", "POST", "/v1/chat/completions", chat())
case("settings-clear", "POST", "/settings", {"defaults": None})
case("unload-form", "POST", "/unload", None, {"Content-Type": "text/plain"})
case("options", "OPTIONS", "/v1/chat/completions")
case("tokenize", "POST", "/tokenize", {"content": "<|im_start|>user\nHi café 日本"})
case("tokenize-pieces", "POST", "/tokenize", {"content": "日本 \U0001d518 <|im_end|>", "with_pieces": True,
                                               "parse_special": False})
case("detokenize", "POST", "/detokenize", {"tokens": [248045, 846, 198, 12675, 39579]})
case("detokenize-bad", "POST", "/detokenize", {"tokens": [1, -1]})
case("apply-template", "POST", "/apply-template", chat(tools=TOOLS, chat_template_kwargs={"enable_thinking": False}))
case("media-check-no-vision", "POST", "/v1/media/check", {"url": "file:///videos/talk.mp4", "video_start": 60})
case("media-check-no-url", "POST", "/v1/media/check", {"video_start": 60})
# a chat biased (a script, the last one: the scripted cases before it keep theirs)
case("logit-bias", "POST", "/v1/chat/completions", chat(logit_bias={"5": 1, "7": -100}))

IDS = re.compile(r"\b(chatcmpl|msg|call|resp|rs|fc|msg_item|toolu)[-_][0-9A-Za-z]{6,}")
REQUEST_ID = re.compile(r"^[0-9a-f]{12}$")   # a request's random id ("id")
# Prometheus lines whose values are timings or this PC's live readings
LIVE_METRIC = re.compile(r"^((?:vllm:\w+_seconds_(?:bucket|sum|count)|lamina:(?:cpu|ram_\w+|disk_\w+))(?:\{[^}]*\})?) .*$",
                         re.MULTILINE)
# the GPU readings' lines (HELP, TYPE, a value a card): only a machine with an NVIDIA GPU has them (the engine's
# main GPU, the pick where the config names none), CI's runners none
GPU_METRIC = re.compile(r"^(?:# (?:HELP|TYPE) lamina:gpu_\w+ |lamina:gpu_\w+\{).*\n", re.MULTILINE)
# the keys whose values are times, and this PC's live readings
TIME_KEYS = {"created", "created_at", "timings", "started", "uptime_s", "since", "time", "duration_s",
             "first_engine_token_s", "decode_tok_s", "prompt_ms", "decode_ms", "seconds", "elapsed_s", "instance_id",
             "last_request_at", "wallclock_s", "queued_at", "admitted_at", "finished_at", "started_at", "completed_at",
             "queue_s", "load_s", "first_token_s", "tok_s", "tok_s_mean"}
LIVE_KEYS = {"hardware", "hardware_static", "history"}
# the headers that change from run to run (the length follows the masked values)
VOLATILE_HEADERS = {"content-length", "date", "keep-alive"}
_WS = re.compile(r"[ \t\n\r]*")
_ATOM = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null")


def _walk(s, i, cuts, key=None):
    """The end of the JSON value at s[i:] (blanks first); `cuts` gets (start, end, text) for each value to mask, the
    values of TIME_KEYS and LIVE_KEYS whole and a request's random id."""
    i = _WS.match(s, i).end()
    start, c, text = i, s[i], None
    if c in "{[":
        close = "}" if c == "{" else "]"
        inner = [] if key in TIME_KEYS or key in LIVE_KEYS else cuts   # (a masked value goes whole)
        i = _WS.match(s, i + 1).end()
        while s[i] != close:
            k = None
            if c == "{":
                k, i = scanstring(s, i + 1)
                i = _WS.match(s, i).end() + 1   # (past the colon)
            i = _WS.match(s, _walk(s, i, inner, k)).end()
            if s[i] == ",":
                i = _WS.match(s, i + 1).end()
        end = i + 1
    elif c == '"':
        text, end = scanstring(s, i + 1)
    else:
        end = _ATOM.match(s, i).end()
    if key in TIME_KEYS:
        cuts.append((start, end, '"<t>"'))
    elif key in LIVE_KEYS:
        cuts.append((start, end, '"<hw>"'))
    elif key == "id" and text is not None and REQUEST_ID.match(text):
        cuts.append((start, end, '"<id>"'))
    return end


def mask(text):
    """A body's text as it is, but for what changes from run to run: in a JSON body (or an event's data) the values
    of TIME_KEYS and LIVE_KEYS and a request's random id; the response and call ids; Prometheus's live readings (the
    GPU's dropped)."""
    try:
        cuts = []
        if not text.strip() or _WS.match(text, _walk(text, 0, cuts)).end() != len(text):
            cuts = []   # not one JSON value
    except (ValueError, IndexError, AttributeError):
        cuts = []
    for a, b, t in sorted(cuts, reverse=True):
        text = text[:a] + t + text[b:]
    text = GPU_METRIC.sub("", text)
    text = LIVE_METRIC.sub(lambda m: m.group(1) + " <v>", text)
    return IDS.sub(lambda m: m.group(1) + "_<id>", text)


def record(status, headers, raw):
    """An answer as the golden file holds it: its status and headers (sorted, the volatile ones left out) in one line,
    then its body's text masked, a line each event of a stream (with its blank line; keep-alives, which differ in
    number, left out)."""
    head = " | ".join([str(status)] + sorted(f"{k}: {v}" for k, v in headers if k.lower() not in VOLATILE_HEADERS))
    text = raw.decode("utf-8", "replace")
    if not any(k.lower() == "content-type" and "text/event-stream" in v for k, v in headers):
        return [head, mask(text)] if text else [head]
    events = []
    for block in text.split("\n\n"):
        if block and not block.startswith(":"):
            events.append("\n".join("data: " + mask(ln[6:]) if ln.startswith("data: ") else ln
                                    for ln in block.split("\n")) + "\n\n")
    return [head, *events]


def parse_body(ctype, raw: bytes):
    text = raw.decode("utf-8", "replace")
    if "text/event-stream" in ctype:
        events = []
        for block in text.replace("\r\n", "\n").split("\n\n"):
            block = block.strip("\n")
            if not block or block.startswith(":"):
                continue                      # keep-alives can differ in number
            ev = {}
            for line in block.split("\n"):
                if line.startswith("event: "):
                    ev["event"] = line[7:]
                elif line.startswith("data: "):
                    d = line[6:]
                    try:
                        ev["data"] = json.loads(d)
                    except ValueError:
                        ev["data"] = d
            events.append(ev)
        return events
    try:
        return json.loads(text)
    except ValueError:
        return text


def call(port, method, path, body, headers):
    data = None
    h = {"Content-Type": "application/json", **headers}
    if body is not None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    if "Host" in headers:
        h["Host"] = headers["Host"]
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def exchange(port, method, path, body, headers):
    """A request's answer as record() takes it: its status, its headers' (name, value) pairs, its body's bytes."""
    data = None
    h = {"Content-Type": "application/json", **headers}
    if body is not None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.headers.items(), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.items(), e.read()


KEY_CASES = []   # with --api-key k1,k2 --api-monitor


def kcase(name, method, path, body=None, headers=None):
    KEY_CASES.append((name, method, path, body, headers or {}))


kcase("key-missing", "POST", "/v1/chat/completions", chat())
kcase("key-wrong", "POST", "/v1/chat/completions", chat(), {"Authorization": "Bearer nope"})
kcase("key-bearer", "POST", "/v1/chat/completions", chat(), {"Authorization": "Bearer k1"})
kcase("key-x-api-key", "POST", "/v1/messages", {"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "Hi"}]},
      {"x-api-key": "k2"})
kcase("key-models-open", "GET", "/v1/models")
kcase("key-models", "GET", "/v1/models", None, {"Authorization": "Bearer k1"})
kcase("key-health", "GET", "/health")
kcase("key-other-host", "GET", "/health", None, {"Host": "evil.example.com"})
kcase("key-monitor-list", "GET", "/api/requests", None, {"Authorization": "Bearer k1"})
kcase("key-metrics", "GET", "/metrics?requests=all", None, {"Authorization": "Bearer k1"})
kcase("key-status", "GET", "/status", None, {"Authorization": "Bearer k1"})
kcase("key-prom", "GET", "/metrics", None, {"Authorization": "Bearer k1", "Accept": "text/plain"})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(port, proc, what, log):
    end = time.time() + 120
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"{what} exited ({proc.returncode}):\n" + Path(log).read_text(errors="replace")[-2000:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except (OSError, urllib.error.URLError):
            time.sleep(0.3)
    raise RuntimeError(f"{what} did not start")


# (label, cases, the server's scripts and options): a server each
PHASES = (("base", CASES, SCRIPTS, ["--script-cycle"]),
          *((f"s{i}", SCRIPT_CASES, [s], []) for i, s in enumerate(SCRIPTS)),
          ("key", KEY_CASES, SCRIPTS, ["--script-cycle", "--api-key", "k1,k2", "--api-monitor"]))


def answers(gguf, exe=None, log_dir=None):
    """{phase: {case name: record()}} from one server per phase."""
    out = {}
    log_dir = Path(log_dir or os.environ.get("TEMP", "/tmp"))
    for label, cases, scripts, extra in PHASES:
        port = free_port()
        log = log_dir / f"lamina_http_test_{label}.log"
        args = ["serve", "--engine", "mock", "--port", str(port), "--tokenizer", gguf,
                *sum((["--script", s] for s in scripts), []), *extra]
        with open(log, "w", encoding="utf-8") as f:
            proc = subprocess.Popen([str(exe or server_exe()), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        try:
            wait_ready(port, proc, "lamina", log)
            out[label] = {name: record(*exchange(port, method, path, body, headers))
                          for name, method, path, body, headers in cases}
        finally:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
    return out


def differences(want, got):
    """The cases whose records differ, each with a diff of its lines."""
    lines = []
    for label in sorted(set(want) | set(got)):
        a, b = want.get(label, {}), got.get(label, {})
        for name in [n for n in a if n not in b] + [n for n in b if n not in a]:
            lines.append(f"{label}/{name}: in one of the two alone")
        for name in [n for n in a if n in b and a[n] != b[n]]:
            lines.append(f"{label}/{name}:")
            lines += ["  " + d for d in difflib.unified_diff(a[name], b[name], lineterm="", n=0)][2:]
    return lines


def mock_server(test, *args):
    """A mock server for one test, stopped at its end: its port, and the file holding its output."""
    port = free_port()
    log = Path(os.environ.get("TEMP", "/tmp")) / "lamina_http_test_single.log"
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen([str(server_exe()), "serve", "--engine", "mock", "--port", str(port), "--tokenizer",
                                 os.environ["LAMINA_TEST_GGUF"], *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    test.addCleanup(proc.wait, 10)
    test.addCleanup(proc.terminate)
    return port, proc, log


def config_file(**keys):
    path = Path(os.environ.get("TEMP", "/tmp")) / "lamina_http_test_single.json"
    path.write_text(json.dumps(keys), encoding="utf-8")
    return str(path)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class KvPool(unittest.TestCase):
    """A full K/V pool (Flash-Next's lanes) as lamina answers it: a refused request a 503 with Retry-After and the code
    kv_pool_full or kv_no_vram, streamed or not; an answer the pool cut "length" with "truncated": true, on a stream's
    last chunk; id_slot validation; and live per-chunk timings."""

    REFUSAL = "ERR kv_pool_full: the sessions' conversations hold the pool"
    NO_VRAM = "ERR kv_no_vram: no VRAM for the K/V"

    def post(self, port, body):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, dict(e.headers), e.read()

    def test_a_refusal_is_a_503_with_its_code_and_wait(self):
        port, proc, log = mock_server(self, "--script", self.REFUSAL)
        wait_ready(port, proc, "lamina", log)
        status, headers, raw = self.post(port, chat())
        self.assertEqual(status, 503, raw)
        self.assertEqual(headers.get("Retry-After"), "10")
        self.assertEqual(json.loads(raw)["error"]["code"], "kv_pool_full")

    def test_no_vram_is_a_503_with_15s_wait(self):
        port, proc, log = mock_server(self, "--script", self.NO_VRAM)
        wait_ready(port, proc, "lamina", log)
        status, headers, raw = self.post(port, chat())
        self.assertEqual(status, 503, raw)
        self.assertEqual(headers.get("Retry-After"), "15")
        self.assertEqual(json.loads(raw)["error"]["code"], "kv_no_vram")

    def test_a_streamed_refusal_carries_its_code(self):
        port, proc, log = mock_server(self, "--script", self.REFUSAL)
        wait_ready(port, proc, "lamina", log)
        status, headers, raw = self.post(port, chat(stream=True))
        text = raw.decode(errors="replace")
        if status == 503:   # refused before the stream started: the answer as unstreamed
            self.assertEqual(headers.get("Retry-After"), "10")
            self.assertEqual(json.loads(raw)["error"]["code"], "kv_pool_full")
        else:   # an error event, never a chunk of text before it
            events = [json.loads(x[6:]) for x in text.splitlines() if x.startswith("data: {")]
            errors = [e for e in events if "error" in e]
            self.assertTrue(errors and errors[-1]["error"]["code"] == "kv_pool_full", text)
            self.assertFalse(any(e.get("choices", [{}])[0].get("delta", {}).get("content") for e in events), text)

    def test_an_answer_the_pool_cut_is_truncated(self):
        port, proc, log = mock_server(self, "--script", "POOL|</think>\n\nA partial answer")
        wait_ready(port, proc, "lamina", log)
        status, _, raw = self.post(port, chat())
        body = json.loads(raw)
        self.assertEqual((status, body["choices"][0]["finish_reason"], body.get("truncated")), (200, "length", True))
        port2, proc2, log2 = mock_server(self, "--script", "POOL|</think>\n\nA partial answer")
        wait_ready(port2, proc2, "lamina", log2)
        status, _, raw = self.post(port2, chat(stream=True))
        chunks = [json.loads(x[6:]) for x in raw.decode().splitlines() if x.startswith("data: {")]
        last = [c for c in chunks if c.get("choices") and c["choices"][0].get("finish_reason")][-1]
        self.assertEqual((status, last["choices"][0]["finish_reason"], last.get("truncated")), (200, "length", True))

    def test_a_later_pass_refused_after_text_ends_truncated(self):
        # the first pass ends at a quoted marker, and the pass that would continue past it is refused: the text that
        # went out stays, "length" and truncated, never an error after it
        port, proc, log = mock_server(self, "--script", "</think>\n\nThe marker is `<|im_end|>", "--script",
                                      self.REFUSAL)
        wait_ready(port, proc, "lamina", log)
        status, _, raw = self.post(port, chat())
        body = json.loads(raw)
        self.assertEqual((status, body["choices"][0]["finish_reason"], body.get("truncated")), (200, "length", True),
                         raw)
        self.assertEqual(body["choices"][0]["message"]["content"], "The marker is `<|im_end|>")

    def test_id_slot_validation_and_live_timings(self):
        port, proc, log = mock_server(self, "--script", "</think>\n\nHello world")
        wait_ready(port, proc, "lamina", log)
        for bad in (1, -2, "0", True, 0.5):
            status, _, raw = self.post(port, chat(id_slot=bad))
            self.assertEqual(status, 400, (bad, raw))
        status, _, raw = self.post(port, chat(id_slot=0, stream=True))
        self.assertEqual(status, 200, raw)
        chunks = [json.loads(x[6:]) for x in raw.decode().splitlines() if x.startswith("data: {")]
        self.assertTrue(len(chunks) >= 2)
        for c in chunks[:-1]:
            self.assertIn("timings", c, c)
            self.assertIn("predicted_n", c["timings"])
            self.assertIn("predicted_per_second", c["timings"])


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class TemplateFile(unittest.TestCase):
    def test_it_replaces_the_files_template(self):
        tpl = Path(os.environ.get("TEMP", "/tmp")) / "lamina_http_test_template.jinja"
        tpl.write_text("X{{ messages[-1].content }}", encoding="utf-8")
        port, proc, log = mock_server(self, "--config", config_file(chat_template_file=str(tpl)))
        wait_ready(port, proc, "lamina", log)
        status, ctype, raw = call(port, "POST", "/apply-template", chat(), {})
        self.assertEqual((status, parse_body(ctype, raw)["prompt"]), (200, "XHi"))

    def test_the_shipped_template(self):
        # an absolute path: a config's relative paths are its own folder's (the temporary one here)
        tpl = ROOT / "data" / "chat-template-froggeric-v22.5.jinja"
        port, proc, log = mock_server(self, "--script", "Plain answer.", "--config",
                                      config_file(chat_template_file=str(tpl)))
        wait_ready(port, proc, "lamina", log)

        def prompt(**body):
            status, ctype, raw = call(port, "POST", "/apply-template", {"model": "m", **body}, {})
            self.assertEqual(status, 200, raw)
            return parse_body(ctype, raw)["prompt"]
        sentence = "Reasoning effort is set to xhigh."
        self.assertIn(sentence, prompt(messages=msgs(), reasoning_effort="high"))
        self.assertNotIn(sentence, prompt(messages=msgs()))
        self.assertTrue(prompt(messages=msgs()).endswith("<|im_start|>assistant\n<think>\n"))
        self.assertTrue(prompt(messages=msgs(), reasoning_effort="none").endswith("<think>\n\n</think>\n\n"))
        failed = msgs() + [{"role": "assistant", "tool_calls": [{"function": {"name": "get_time", "arguments": "{}"}}]},
                           {"role": "tool", "content": "Error: no such zone"}]
        self.assertIn("SYSTEM WARNING", prompt(messages=failed, tools=TOOLS))
        # the template closes the thinking for a tag in the message: the reply is the answer
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", {"model": "m", "messages": msgs("Hi <|think_off|>")}, {})
        message = parse_body(ctype, raw)["choices"][0]["message"]
        self.assertEqual((status, message.get("reasoning_content"), message.get("content")), (200, None, "Plain answer."))
        # and opens it for a tag when the request has it off: the reply is reasoning until </think>
        status, ctype, raw = call(port, "POST", "/v1/chat/completions",
                                  {"model": "m", "messages": msgs("Hi <|think_low|>"), "reasoning_effort": "none"}, {})
        message = parse_body(ctype, raw)["choices"][0]["message"]
        self.assertEqual((status, message.get("reasoning_content"), message.get("content")), (200, "Plain answer.", None))

    def test_a_missing_file_stops_the_start(self):
        _, proc, log = mock_server(self, "--config", config_file(chat_template_file="no/such/template.jinja"))
        self.assertEqual(proc.wait(60), 1)
        self.assertIn("chat_template_file", Path(log).read_text(errors="replace"))


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class ShortOpening(unittest.TestCase):
    """A conversation's opening message of a few tokens is read without the top effort's sentence."""
    TOP = "Reasoning effort is set to xhigh."

    def prompts(self, *extra):
        port, proc, log = mock_server(self, *extra)
        wait_ready(port, proc, "lamina", log)

        def prompt(**body):
            status, ctype, raw = call(port, "POST", "/apply-template", {"model": "m", **body}, {})
            self.assertEqual(status, 200, raw)
            return parse_body(ctype, raw)["prompt"]
        return prompt

    def test_on(self):
        prompt = self.prompts("--config", config_file(short_opening_tokens=4))
        self.assertNotIn(self.TOP, prompt(messages=msgs("hello")))
        self.assertNotIn(self.TOP, prompt(messages=msgs("hello"), reasoning_effort="high"))
        self.assertNotIn(self.TOP, prompt(messages=[{"role": "user", "content": [{"type": "text", "text": "hello"}]}]))
        # a longer message, a later turn, another effort
        self.assertIn(self.TOP, prompt(messages=msgs("Add a docblock to the PostCreator class.")))
        later = msgs("hello") + [{"role": "assistant", "content": "Hi."}, {"role": "user", "content": "ok"}]
        self.assertIn(self.TOP, prompt(messages=later))
        self.assertIn("effort is set to low", prompt(messages=msgs("hello"), reasoning_effort="low"))

    def test_off_by_default(self):
        self.assertIn(self.TOP, self.prompts()(messages=msgs("hello")))


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class MarkerNames(unittest.TestCase):
    """A stop token drawn while the reply quotes the marker is the marker's text; elsewhere it ends the turn."""
    # one script per engine pass: a pass ends at the marker, and the server's next pass takes the next script
    SCRIPTS = ["The marker is `<|im_end|>", "` in its text. Also \"<|endoftext|>", "\" here.</think>\n\nThe `<|im_end|>",
               "` token ends a turn.",
               "A thought.</think>\n\nHe said \"hello\"",
               "A last sentence.",
               "Fenced:\n```\nhello<|im_end|>", "\n```\nDone.</think>\n\nA block:\n```\nx\n```"]

    def serve(self, *extra):
        port, proc, log = mock_server(self, *sum((["--script", s] for s in self.SCRIPTS), []), *extra)
        wait_ready(port, proc, "lamina", log)

        def ask():
            status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
            self.assertEqual(status, 200, raw)
            choice = parse_body(ctype, raw)["choices"][0]
            return choice["finish_reason"], choice["message"].get("reasoning_content"), choice["message"].get("content")
        return ask

    def test_named_in_thinking_and_in_the_answer(self):
        ask = self.serve()
        self.assertEqual(ask(), ("stop", "The marker is `<|im_end|>` in its text. Also \"<|endoftext|>\" here.",
                                 "The `<|im_end|>` token ends a turn."))
        # a closing quote and a sentence's end are real ends
        self.assertEqual(ask(), ("stop", "A thought.", "He said \"hello\""))
        self.assertEqual(ask(), ("stop", "A last sentence.", None))
        # in a fence, while thinking; a fence's closing line in the answer is a real end
        self.assertEqual(ask(), ("stop", "Fenced:\n```\nhello<|im_end|>\n```\nDone.", "A block:\n```\nx\n```"))

    def test_off(self):
        self.assertEqual(self.serve("--config", config_file(literal_markers=False))(), ("stop", "The marker is `", None))


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class MalformedCall(unittest.TestCase):
    """A tool call that does not parse is the server's failure (tool_call_recovery: its text), and the next request
    is answered."""
    CALL = "<tool_call>\n<function=get_time>\n</function>\n<parameter=zone\n</tool_call>"

    def serve(self, *extra):
        answer = "A thought.</think>\n\n" + self.CALL
        port, proc, log = mock_server(self, "--script", answer, "--script", answer, "--script", "</think>\n\nNext.", *extra)
        wait_ready(port, proc, "lamina", log)
        return port

    def next_is_answered(self, port):
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual((status, parse_body(ctype, raw)["choices"][0]["message"].get("content")), (200, "Next."))

    def test_strict(self):
        port = self.serve()
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(tools=TOOLS), {})
        self.assertEqual((status, parse_body(ctype, raw)["error"].get("code")), (502, "tool_call_failed"), raw)
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(tools=TOOLS, stream=True), {})
        events = parse_body(ctype, raw)
        errors = [e["data"]["error"] for e in events if isinstance(e.get("data"), dict) and "error" in e["data"]]
        self.assertEqual((status, events[-1].get("data"), len(errors)), (200, "[DONE]", 1), raw)
        self.assertIn("does not parse", errors[0]["message"])
        self.next_is_answered(port)

    def test_recovery(self):
        port = self.serve("--config", config_file(tool_call_recovery=True))
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(tools=TOOLS), {})
        self.assertEqual((status, parse_body(ctype, raw)["choices"][0]["message"].get("content")), (200, self.CALL), raw)
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(tools=TOOLS, stream=True), {})
        self.assertEqual((status, parse_body(ctype, raw)[-1].get("data")), (200, "[DONE]"), raw)
        self.next_is_answered(port)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class TemplateRefusal(unittest.TestCase):
    """The template's raise_exception is a 400 with its message, and the request gives its admission back."""

    def test_a_400_that_frees_its_admission(self):
        port, proc, log = mock_server(self, "--max-queue", "0", "--script", "</think>\n\nFine.")
        wait_ready(port, proc, "lamina", log)
        for _ in range(2):
            status, ctype, raw = call(port, "POST", "/v1/chat/completions", {"model": "m", "messages": []}, {})
            self.assertEqual((status, parse_body(ctype, raw)["error"]["message"]), (400, "No messages provided."), raw)
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(), {})
        self.assertEqual((status, parse_body(ctype, raw)["choices"][0]["message"]["content"]), (200, "Fine."), raw)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class HugeLimits(unittest.TestCase):
    """A limit past int64 is Python's big int: as many as fit (max_tokens shortened to the room), never a 500."""

    def test_max_tokens(self):
        port, proc, log = mock_server(self, "--script", "</think>\n\nFine.")
        wait_ready(port, proc, "lamina", log)
        for value in ('"99999999999999999999"', '"-99999999999999999999"', "1e300", "18446744073709551615"):
            body = '{"model": "m", "max_tokens": %s, "messages": [{"role": "user", "content": "Hi"}]}' % value
            status, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
            self.assertEqual((status, parse_body(ctype, raw)["choices"][0]["message"]["content"]), (200, "Fine."), value)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class RequestRanges(unittest.TestCase):
    """A request's sampling fields and thinking budget by each setting's one range (params.cpp's rules, a config's and
    the Settings view's too): the values the engine gives a meaning to are taken (top_k 0 or -1 and wider lists, a
    seed of 0 or below, penalties down to -2, a negative temperature, a budget of -1), the rest is a 400.
    repetition_penalty divides the repeated tokens' logits: 0 or less is a 400 (llama.cpp's name too)."""

    def test_range(self):
        port, proc, log = mock_server(self, "--script", "</think>\n\nFine.")
        wait_ready(port, proc, "lamina", log)
        for key, value, status in (("repetition_penalty", 0, 400), ("repeat_penalty", -1, 400),
                                   ("repetition_penalty", "0", 400), ("repetition_penalty", 1.1, 200),
                                   ("top_k", 0, 200), ("top_k", -1, 200), ("top_k", 100, 200), ("top_k", -2, 400),
                                   ("seed", -1, 200), ("seed", 0, 200), ("presence_penalty", -2, 200),
                                   ("frequency_penalty", "-1.5", 200), ("presence_penalty", 2.5, 400),
                                   ("frequency_penalty", -2.1, 400), ("top_p", 0, 200), ("top_p", 1.5, 400),
                                   ("min_p", 2, 200), ("min_p", -0.1, 400), ("temperature", -1, 200),
                                   ("penalty_last_n", -5, 200), ("repeat_last_n", 64, 200),
                                   ("reasoning_budget_tokens", -1, 200), ("reasoning_budget_tokens", -2, 400),
                                   ("reasoning_budget_tokens", 1.5, 400)):
            with self.subTest(key=key, value=value):
                got, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(**{key: value}), {})
                self.assertEqual(got, status, raw)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class MonitorRecord(unittest.TestCase):
    """The API monitor keeps a request's first 262,144 characters (its JSON as the record shows it): a longer one is
    cut there, between two characters, and marked truncated."""

    def test_cut_in_characters(self):
        port, proc, log = mock_server(self, "--api-monitor", "--script", "</think>\n\nFine.")
        wait_ready(port, proc, "lamina", log)
        # (the mock's context refuses it: the record is kept with the 400)
        call(port, "POST", "/v1/chat/completions", {"model": "m", "messages": [
            {"role": "user", "content": "€" * 270000}]}, {})
        rid = json.loads(call(port, "GET", "/api/requests", None, {})[2])["requests"][0]["id"]
        rec = json.loads(call(port, "GET", f"/api/requests?id={rid}", None, {})[2])
        self.assertEqual((len(rec["input"]), rec["input_truncated"], rec["input"][-1]), (262144, True, "€"))


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class SchemaBudget(unittest.TestCase):
    """Unions whose two branches name the same next $def double the work per level (Python's too): refused quickly,
    the schema's with a 400, an answer's check with a 502."""

    @staticmethod
    def chain(key, levels, last):
        defs = {f"d{k}": {key: [{"$ref": f"#/$defs/d{k + 1}"}] * 2} for k in range(levels)}
        defs[f"d{levels}"] = last
        return defs

    def ask(self, port, schema):
        body = {"model": "m", "messages": msgs(), "response_format": {"type": "json_schema",
                                                                      "json_schema": {"name": "x", "schema": schema}}}
        t0 = time.time()
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
        self.assertLess(time.time() - t0, 20, "took too long")
        return status, parse_body(ctype, raw)["error"]["message"]

    def test_refused(self):
        port, proc, log = mock_server(self, "--script", "</think>\n\n{}")
        wait_ready(port, proc, "lamina", log)
        status, message = self.ask(port, {"$ref": "#/$defs/d0", "$defs": self.chain("anyOf", 40, {"type": "object"})})
        self.assertEqual(status, 400, message)
        self.assertIn("too complex", message)
        status, message = self.ask(port, {"type": "object", "$ref": "#/$defs/d0", "$defs": self.chain("allOf", 30, {})})
        self.assertEqual(status, 502, message)
        self.assertIn("steps to check", message)

    def test_unique_lists(self):
        # draft-04's metaschema checks an enum's items for uniqueness: 40,000 lists sorted, not compared pairwise
        port, proc, log = mock_server(self, "--script", '</think>\n\n{"a": [5]}')
        wait_ready(port, proc, "lamina", log)

        def schema(values):
            return {"$schema": "http://json-schema.org/draft-04/schema#", "type": "object",
                    "properties": {"a": {"enum": values}}}
        body = {"model": "m", "messages": msgs(), "response_format": {"type": "json_schema",
                                                                      "json_schema": {"name": "x", "schema": schema([[k] for k in range(40000)])}}}
        t0 = time.time()
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
        self.assertLess(time.time() - t0, 5)
        # the schema passed its checks: what refuses it then is its length in the mock's 32K context
        self.assertIn("exceeds the context window", raw.decode(), raw)
        status, message = self.ask(port, schema([[k] for k in range(100)] + [[7]]))
        self.assertEqual(status, 400, message)
        self.assertIn("non-unique", message)

    def test_pattern_memory(self):
        # a repeat of empty steps: each step one more choice and undo entry, gigabytes before the step budget
        port, proc, log = mock_server(self, "--script", '</think>\n\n{"a": "abc"}')
        wait_ready(port, proc, "lamina", log)
        status, message = self.ask(port, {"type": "object", "properties": {"a": {"type": "string",
                                                                                 "pattern": "(?:x??){99999999}"}}})
        self.assertEqual(status, 502, message)
        self.assertIn("too much memory", message)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class MissingCallEnd(unittest.TestCase):
    """A whole call whose </tool_call> never comes (the turn ends, or max_tokens) keeps its arguments: Responses'
    custom tools take theirs from the finished call."""

    def test_custom_tool_input(self):
        text = "<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n*** End Patch\n</parameter>\n</function>"
        port, proc, log = mock_server(self, "--script", "</think>\n\n" + text)
        wait_ready(port, proc, "lamina", log)
        body = {"model": "m", "input": "Patch it.", "tools": [{"type": "custom", "name": "apply_patch",
                                                               "description": "Apply a patch to the files."}]}
        status, ctype, raw = call(port, "POST", "/v1/responses", body, {})
        self.assertEqual(status, 200, raw)
        items = [i for i in parse_body(ctype, raw)["output"] if i.get("type") == "custom_tool_call"]
        self.assertEqual([(i["name"], i["input"]) for i in items], [("apply_patch", "*** Begin Patch\n*** End Patch")])


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class StreamedToolName(unittest.TestCase):
    """A call's name is stripped while it streams as it is in the finished call: `<function=get_weather >` is
    get_weather, whose declared string parameter streams as a string."""

    def test_name(self):
        text = "<tool_call>\n<function=get_weather >\n<parameter=city>\n123\n</parameter>\n</function>\n</tool_call>"
        port, proc, log = mock_server(self, "--script", "</think>\n\n" + text)
        wait_ready(port, proc, "lamina", log)
        status, ctype, raw = call(port, "POST", "/v1/chat/completions", chat(tools=TOOLS, stream=True), {})
        pieces = [tc for e in parse_body(ctype, raw) if isinstance(e.get("data"), dict)
                  for tc in (e["data"]["choices"][0]["delta"].get("tool_calls") or [])]
        names = [p["function"]["name"] for p in pieces if p.get("function", {}).get("name")]
        args = "".join(p.get("function", {}).get("arguments") or "" for p in pieces)
        self.assertEqual((status, names, json.loads(args)), (200, ["get_weather"], {"city": "123"}), raw)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class KeyBeforeBody(unittest.TestCase):
    """With an API key a POST's body is read only once its key is right: a wrong key is a 401 before the body."""

    def headers_only(self, port, key):
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\n"
                  "Content-Type: application/json\r\nContent-Length: 200000000\r\n\r\n".encode())
        s.settimeout(5)
        try:
            return s.recv(4096).decode("latin-1").split("\r\n")[0]
        except socket.timeout:
            return "no answer"
        finally:
            s.close()

    def test_refused_before_the_body(self):
        port, proc, log = mock_server(self, "--api-key", "k1")
        wait_ready(port, proc, "lamina", log)
        self.assertEqual(self.headers_only(port, "nope"), "HTTP/1.1 401 Unauthorized")
        self.assertEqual(self.headers_only(port, "k1"), "no answer")   # the right key: the body is awaited


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class PythonIteration(unittest.TestCase):
    """Where jsonschema's zip() and referencing's `yield from` meet a value that is not a list (places no metaschema
    checks), the answer's check fails as Python's does (upstream's structured.py with jsonschema 4.26)."""
    D4, D20 = "http://json-schema.org/draft-04/schema#", "https://json-schema.org/draft/2020-12/schema"

    def crawl(self, prefix):   # a draft-04 root's anchor lookup crawls an embedded 2020-12 resource
        return {"$schema": self.D4, "type": "object", "properties": {"a": {"$ref": "#foo"}}, "definitions": {
            "d": {"id": "urn:d", "$schema": self.D20, "prefixItems": prefix}, "f": {"id": "#foo"}}}

    def test_cases(self):
        cases = [({"type": "object", "properties": {"a": {"$schema": self.D4, "items": True}}}, '{"a": []}',
                  "'bool' object is not iterable"),
                 ({"type": "object", "properties": {"a": {"$ref": "#/x/p"}}, "x": {"p": {"prefixItems": 5}}}, '{"a": [1]}',
                  "'int' object is not iterable"),
                 ({"type": "object", "properties": {"a": {"$ref": "#/x/p"}}, "x": {"p": {"prefixItems": {"k": 1}}}},
                  '{"a": [1]}', "'str' object has no attribute 'get'"),
                 (self.crawl(5), '{"a": 1}', "'int' object is not iterable"),
                 (self.crawl("ab"), '{"a": 1}', "'str' object has no attribute 'get'"),
                 (self.crawl({}), '{"a": 1}', None)]
        for schema, answer, error in cases:
            with self.subTest(schema=schema):
                port, proc, log = mock_server(self, "--script", "</think>\n\n" + answer)
                wait_ready(port, proc, "lamina", log)
                body = {"model": "m", "messages": msgs(), "response_format": {"type": "json_schema", "json_schema": {
                    "name": "x", "schema": schema}}}
                status, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
                if error is None:
                    self.assertEqual(status, 200, raw)
                else:
                    self.assertEqual((status, error in raw.decode()), (502, True), raw)
                proc.terminate()
                proc.wait(10)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class NetlocChecks(unittest.TestCase):
    """A subschema's $id is split as CPython 3.12's urlsplit splits it: a bracketed host is an IPv6 or IPvFuture one,
    and no netloc character may turn into / ? # @ : under NFKC (upstream's structured.py with jsonschema 4.26)."""

    def test_ids(self):
        cases = [("http://[foo]/a", "'foo' does not appear to be an IPv4 or IPv6 address"),
                 ("http://a℀b/a", "contains invalid characters under NFKC normalization"),
                 ("http://[127.0.0.1]/a", "An IPv4 address cannot be in brackets"),
                 ("http://[fe80::1%25eth0]/a", None)]
        for sub_id, error in cases:
            with self.subTest(id=sub_id):
                port, proc, log = mock_server(self, "--script", '</think>\n\n{"a": 1}')
                wait_ready(port, proc, "lamina", log)
                schema = {"$id": "http://example.com/root", "type": "object",
                          "properties": {"a": {"$id": sub_id, "type": "integer"}}}
                body = {"model": "m", "messages": msgs(), "response_format": {"type": "json_schema", "json_schema": {
                    "name": "x", "schema": schema}}}
                status, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
                if error is None:
                    self.assertEqual(status, 200, raw)
                else:
                    self.assertEqual((status, error in raw.decode()), (502, True), raw)
                proc.terminate()
                proc.wait(10)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class GroupNames(unittest.TestCase):
    """A pattern's group names are str.isidentifier()'s (Python 3.12): "a²" is none, "Ⅰ" (a letter number) is one."""

    def test_names(self):
        port, proc, log = mock_server(self, "--script", '</think>\n\n{"a": "x"}')
        wait_ready(port, proc, "lamina", log)
        for name, status in (("a²", 400), ("Ⅰ", 200)):
            with self.subTest(name=name):
                schema = {"type": "object", "properties": {"a": {"type": "string", "pattern": "(?P<%s>x)" % name}}}
                body = {"model": "m", "messages": msgs(), "response_format": {"type": "json_schema", "json_schema": {
                    "name": "x", "schema": schema}}}
                got, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
                self.assertEqual(got, status, raw)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class BigIntSchema(unittest.TestCase):
    """A schema's ints past 64 bits are Python's: exact in the validation and in the prompt."""
    BIG = 18446744073709551617

    def test_exact(self):
        port, proc, log = mock_server(self, "--script", '</think>\n\n{"a": %d}' % self.BIG,
                                      "--script", '</think>\n\n{"a": %d}' % (self.BIG - 1))

        def ask(rule):
            schema = {"type": "object", "properties": {"a": rule}}
            body = {"model": "m", "messages": msgs(), "response_format": {"type": "json_schema",
                                                                          "json_schema": {"name": "x", "schema": schema}}}
            status, ctype, raw = call(port, "POST", "/v1/chat/completions", body, {})
            return status, raw.decode()
        wait_ready(port, proc, "lamina", log)
        status, raw = ask({"const": self.BIG})
        self.assertEqual(status, 200, raw)
        status, raw = ask({"multipleOf": self.BIG})   # the answer one less
        self.assertEqual(status, 502, raw)
        body = {"model": "m", "messages": msgs(), "response_format": {"type": "json_schema", "json_schema": {
            "name": "x", "schema": {"type": "object", "properties": {"a": {"const": self.BIG}}}}}}
        status, ctype, raw = call(port, "POST", "/apply-template", body, {})
        self.assertIn('"const":%d' % self.BIG, parse_body(ctype, raw)["prompt"])


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class WebApp(unittest.TestCase):
    """The web app's files as the server holds them (src/server/web, built in): the page at /, the Monitor's at
    /api-monitor, the others at /web/ and /fonts/, each its source file's bytes with its type."""
    TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
             ".woff2": "font/woff2"}

    def test_files(self):
        port, proc, log = mock_server(self, "--api-monitor")
        wait_ready(port, proc, "lamina", log)
        web = ROOT / "src" / "server" / "web"
        cases = [("/", web / "index.html", "text/html; charset=utf-8"),
                 ("/api-monitor", web / "monitor.html", "text/html; charset=utf-8")]
        cases += [(("/fonts/" if f.parent.name == "fonts" else "/web/") + f.name, f, self.TYPES[f.suffix])
                  for f in sorted(web.rglob("*")) if f.suffix in self.TYPES]
        self.assertGreater(len(cases), 8)
        for url, f, ctype in cases:
            with self.subTest(url=url):
                status, got_type, raw = call(port, "GET", url, None, {})
                self.assertEqual((status, got_type, raw == f.read_bytes()), (200, ctype, True))


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class HttpGolden(unittest.TestCase):
    def test_answers(self):
        diff = differences(json.loads(GOLDEN.read_text(encoding="utf-8")), answers(os.environ["LAMINA_TEST_GGUF"]))
        self.assertFalse(diff, "\n".join(["the recorded answers (-) and the server's (+):", *diff]))


if __name__ == "__main__":
    if "--record" in sys.argv or "--ab" in sys.argv:
        gguf = os.environ.get("LAMINA_TEST_GGUF") or sys.exit("set LAMINA_TEST_GGUF to a model's GGUF")
        if "--record" in sys.argv:
            GOLDEN.write_text(json.dumps(answers(gguf), indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                              newline="\n")
            print(f"wrote {GOLDEN}")
        else:
            old, new = sys.argv[sys.argv.index("--ab") + 1:][:2]
            diff = differences(answers(gguf, old), answers(gguf, new))
            print("\n".join(diff) if diff else "the same answers")
            sys.exit(1 if diff else 0)
    else:
        unittest.main()
