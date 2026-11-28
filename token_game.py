#!/usr/bin/env python3
"""Guess the tokens: a slow loop game for a local llama-server.

You write a prompt, (optionally) write your own version first, and guess how
many tokens the model will write. Then a duck walks a spiral, one step per
token, toward a flag at your guess. Your music speeds up and slows down with
the model. Every run is APPENDED to a provenance log. Nothing is overwritten.

Needs only Python 3 (no packages) and a running llama-server.

Run:  python3 token_game_2026-11-27_1240.py --music ~/Music/some-song.mp3
Then open http://127.0.0.1:8765 in a browser.
"""
import argparse
import datetime as dt
import hashlib
import json
import mimetypes
import os
import pathlib
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "token-game 2026-11-27_1240"
CFG = None          # filled in by main()
LOG_LOCK = threading.Lock()

mimetypes.add_type("audio/mp4", ".m4a")
mimetypes.add_type("audio/ogg", ".opus")
mimetypes.add_type("audio/flac", ".flac")


def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest() if s else None


# ---------------------------------------------------------------- model hash
class ModelHasher:
    """Hashes the model file once, in the background, and caches the result
    so a 5 GB file is only read the first time."""

    def __init__(self, cache_file):
        self.cache_file = cache_file
        self.lock = threading.Lock()
        self.busy = set()
        try:
            self.cache = json.loads(cache_file.read_text())
        except Exception:
            self.cache = {}

    def get(self, path):
        if not path or not os.path.isfile(path):
            return None
        st = os.stat(path)
        key = f"{path}|{st.st_size}|{int(st.st_mtime)}"
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            if key not in self.busy:
                self.busy.add(key)
                threading.Thread(target=self._hash, args=(path, key),
                                 daemon=True).start()
        return None

    def _hash(self, path, key):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        with self.lock:
            self.cache[key] = h.hexdigest()
            self.busy.discard(key)
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self.cache, indent=1))


# ------------------------------------------------------------- GPU energy
class PowerSampler(threading.Thread):
    """Samples whole-GPU power draw with nvidia-smi while a run is going."""

    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.halt = threading.Event()
        self.samples = []
        self.available = shutil.which("nvidia-smi") is not None

    def read_watts(self):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2).stdout
        vals = []
        for x in out.split():
            try:
                vals.append(float(x))
            except ValueError:
                pass          # "[N/A]" on some laptop GPUs
        return sum(vals) if vals else None

    def run(self):
        if not self.available:
            return
        while not self.halt.is_set():
            try:
                w = self.read_watts()
                if w is not None:
                    self.samples.append((time.monotonic(), w))
            except Exception:
                pass
            self.halt.wait(self.interval)

    def finish(self):
        self.halt.set()
        self.join(timeout=3)
        if len(self.samples) < 2:
            return None, None
        joules = 0.0
        for (t0, w0), (t1, w1) in zip(self.samples, self.samples[1:]):
            joules += (w0 + w1) / 2 * (t1 - t0)
        mean_w = sum(w for _, w in self.samples) / len(self.samples)
        return round(joules / 3600, 6), round(mean_w, 1)


# ------------------------------------------------------------- llama-server
def llama_props():
    """Asks llama-server which model it has loaded."""
    info = {"reachable": False, "model_path": None, "model_name": None}
    try:
        with urllib.request.urlopen(CFG.llama + "/props", timeout=3) as r:
            props = json.loads(r.read())
        info["reachable"] = True
        info["model_path"] = props.get("model_path")
    except Exception:
        pass
    if not info["model_path"]:
        try:
            with urllib.request.urlopen(CFG.llama + "/v1/models", timeout=3) as r:
                data = json.loads(r.read()).get("data") or []
            info["reachable"] = True
            if data:
                info["model_path"] = data[0].get("id")
        except Exception:
            pass
    if info["model_path"]:
        info["model_name"] = os.path.basename(info["model_path"])
    return info


# ------------------------------------------------------------- provenance log
def log_path():
    return CFG.vault / "provenance" / "token-game.jsonl"


def append_record(rec):
    p = log_path()
    with LOG_LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:     # append only
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_history(limit=300):
    p = log_path()
    rows = []
    if not p.exists():
        return rows
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("kind") != "token-game-run":
                continue
            rows.append({"started": r.get("started"),
                         "guess": r.get("guess"),
                         "tokens": r.get("tokens_written"),
                         "tps": r.get("tokens_per_second"),
                         "status": r.get("status")})
    return rows[-limit:]


def baseline_tps(rows):
    vals = [r["tps"] for r in rows if r.get("status") == "finished" and r.get("tps")]
    vals = vals[-20:]
    return round(sum(vals) / len(vals), 2) if vals else None


# ------------------------------------------------------------- web server
class Handler(BaseHTTPRequestHandler):
    server_version = "TokenGame/1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s  %s\n" % (self.log_date_time_string(), fmt % args))

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---- GET
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/info":
            info = llama_props()
            rows = read_history()
            self.send_json({"llama": CFG.llama,
                            "reachable": info["reachable"],
                            "model": info["model_name"],
                            "music": bool(CFG.music),
                            "music_name": CFG.music.name if CFG.music else None,
                            "baseline_tps": baseline_tps(rows),
                            "log": str(log_path())})
        elif path == "/api/history":
            self.send_json(read_history())
        elif path == "/music":
            self.serve_music()
        else:
            self.send_json({"error": "not found"}, 404)

    def serve_music(self):
        p = CFG.music
        if not p or not p.is_file():
            self.send_json({"error": "no music file"}, 404)
            return
        size = p.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].strip().partition("-")
            if a:
                start = int(a)
                end = int(b) if b else size - 1
            else:
                start = max(0, size - int(b))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type",
                         mimetypes.guess_type(str(p))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        try:
            with open(p, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---- POST
    def do_POST(self):
        if self.path.split("?")[0] == "/api/run":
            self.run_game()
        else:
            self.send_json({"error": "not found"}, 404)

    def run_game(self):
        received_at = now_iso()
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self.send_json({"error": "bad request"}, 400)
            return
        prompt = (req.get("prompt") or "").strip()
        guess = req.get("guess")
        if not prompt or not isinstance(guess, (int, float)) or guess < 1:
            self.send_json({"error": "Write a prompt and a guess first."}, 400)
            return
        guess = int(round(guess))
        human_first = (req.get("human_first") or "").strip()

        info = llama_props()
        seed = random.randint(0, 2**31 - 1)
        settings = {"stream": True, "stream_options": {"include_usage": True},
                    "seed": seed, "max_tokens": CFG.max_tokens}
        body = dict(settings, messages=[{"role": "user", "content": prompt}])
        upstream = urllib.request.Request(
            CFG.llama + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})

        sampler = PowerSampler()
        sampler.start()
        started = now_iso()
        t0 = time.monotonic()
        try:
            resp = urllib.request.urlopen(upstream, timeout=CFG.timeout)
        except Exception as e:
            sampler.finish()
            self.send_json({"error": f"Could not reach llama-server at "
                                     f"{CFG.llama}. Is it running? ({e})"}, 502)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        answer, thinking = [], []
        steps, usage, timings = 0, None, None
        status, error, browser_open = "finished", None, True
        first_token_s = None
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    delta = ch.get("delta") or {}
                    for field, bucket, is_thinking in (
                            ("reasoning_content", thinking, True),
                            ("content", answer, False)):
                        piece = delta.get(field)
                        if not piece:
                            continue
                        bucket.append(piece)
                        steps += 1
                        if first_token_s is None:
                            first_token_s = time.monotonic() - t0
                        if browser_open:
                            msg = {"t": piece}
                            if is_thinking:
                                msg["r"] = 1
                            try:
                                self.wfile.write(
                                    ("data: " + json.dumps(msg) + "\n\n").encode())
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                browser_open = False
                if not browser_open:
                    status = "stopped: browser closed"
                    break
        except Exception as e:
            status, error = "error", str(e)
        finally:
            resp.close()

        seconds = round(time.monotonic() - t0, 3)
        ended = now_iso()
        energy_wh, mean_w = sampler.finish()

        if usage and usage.get("completion_tokens"):
            tokens, source = usage["completion_tokens"], "llama-server usage"
        elif timings and timings.get("predicted_n"):
            tokens, source = timings["predicted_n"], "llama-server timings"
        else:
            tokens, source = steps, "counted stream pieces"
        prompt_tokens = ((usage or {}).get("prompt_tokens")
                         or (timings or {}).get("prompt_n"))
        if timings and timings.get("predicted_per_second"):
            tps = round(timings["predicted_per_second"], 2)
        else:
            gen_time = seconds - (first_token_s or 0)
            tps = round(tokens / gen_time, 2) if gen_time > 0 else None

        answer_text, thinking_text = "".join(answer), "".join(thinking)
        rec = {
            "kind": "token-game-run",
            "id": str(uuid.uuid4()),
            "program": VERSION,
            "status": status,
            "error": error,
            "received_at": received_at,
            "started": started,
            "ended": ended,
            "seconds": seconds,
            "seconds_to_first_token": round(first_token_s, 3) if first_token_s else None,
            "authors": {"prompt": "human", "human_first": "human",
                        "guess": "human", "output": "model"},
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
            "human_first": human_first or None,
            "human_first_sha256": sha256_text(human_first),
            "human_first_written_at": req.get("human_first_at"),
            "guess": guess,
            "guess_written_at": req.get("guess_at"),
            "tokens_written": tokens,
            "tokens_source": source,
            "prompt_tokens": prompt_tokens,
            "tokens_per_second": tps,
            "guess_error_ratio": round(guess / tokens, 4) if tokens else None,
            "output": answer_text,
            "output_sha256": sha256_text(answer_text),
            "thinking": thinking_text or None,
            "thinking_sha256": sha256_text(thinking_text),
            "model_path": info["model_path"],
            "model_sha256": CFG.hasher.get(info["model_path"]),
            "llama_server": CFG.llama,
            "settings": settings,
            "gpu_energy_wh": energy_wh,
            "gpu_mean_watts": mean_w,
            "gpu_energy_note": "whole GPU power draw during the run, "
                               "sampled every 0.5 s with nvidia-smi",
            "music": CFG.music.name if CFG.music else None,
        }
        append_record(rec)

        if browser_open:
            done = {"done": True, "id": rec["id"], "status": status,
                    "error": error, "guess": guess, "tokens": tokens,
                    "seconds": seconds, "tps": tps, "wh": energy_wh}
            try:
                self.wfile.write(("data: " + json.dumps(done) + "\n\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass


# ------------------------------------------------------------- the page
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Guess the tokens</title>
<style>
  :root { --bg:#160d21; --panel:#211433; --line:#5b3d86; --accent:#b48cff;
          --soft:#7d5bb3; --text:#f4eefc; --dim:#b9a9cf; }
  * { box-sizing: border-box; }
  html, body { height:100%; margin:0; overflow:hidden; }
  body { background:var(--bg); color:var(--text);
         font: 14px/1.4 "Noto Sans", system-ui, sans-serif; }
  main { display:grid; grid-template-columns: minmax(260px, 340px) 1fr minmax(260px, 380px);
         gap:16px; padding:14px; height:100vh; }
  section { display:flex; flex-direction:column; min-height:0; min-width:0; }
  @media (max-width: 1050px) {
    main { grid-template-columns: minmax(240px, 320px) 1fr; grid-template-rows: 1fr auto; }
    #right { grid-column: 1 / 3; max-height: 32vh; }
  }
  h1 { margin:0; font-size:22px; color:var(--accent); }
  .sub { color:var(--dim); margin:0 0 6px; font-size:13px; }
  label { display:block; margin:8px 0 4px; font-weight:600; }
  .hint { font-weight:400; color:var(--dim); font-size:12px; }
  textarea, input[type=number] {
    width:100%; background:var(--panel); color:var(--text);
    border:1px solid var(--line); border-radius:8px; padding:8px; font:inherit; }
  textarea { flex:1; min-height:50px; resize:none; }
  .grow { flex:1; display:flex; flex-direction:column; min-height:0; }
  input[type=number] { width:130px; font-size:18px; padding:6px 8px; }
  .row { display:flex; align-items:center; gap:12px; flex-wrap:wrap; margin-top:10px; }
  button { background:var(--accent); color:#1a0f29; border:0; border-radius:8px;
           padding:8px 22px; font:600 16px "Noto Sans", sans-serif; cursor:pointer; }
  button:disabled { background:#4a3a63; color:#8f80a6; cursor:default; }
  .check { display:flex; align-items:center; gap:6px; color:var(--dim); font-size:13px; }
  #status { color:var(--dim); margin-top:8px; min-height:20px; font-variant-numeric: tabular-nums; }
  #result { font-size:16px; min-height:24px; margin-bottom:8px; }
  #out { flex:1; min-height:0; white-space:pre-wrap; background:var(--panel);
         border:1px solid var(--line); border-radius:8px; padding:10px; overflow:auto; }
  #spiralwrap { flex:1; min-height:0; display:flex; align-items:center; justify-content:center; }
  canvas { display:block; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
  #calib { width:100%; height:min(20vh, 170px); margin-top:10px; flex:none; }
  .meta { color:var(--dim); font-size:12px; margin-top:6px; overflow-wrap:anywhere; }
  .err { color:#ff9fb2; }
</style>
</head>
<body>
<main>
  <section id="left">
    <h1>Guess the tokens</h1>
    <p class="sub">A slow loop game. Guess first, then watch.</p>

    <div class="grow">
      <label for="prompt">Your prompt</label>
      <textarea id="prompt" placeholder="What do you want the model to do?"></textarea>
    </div>
    <div class="grow">
      <label for="mine">Your own version first
        <span class="hint">(optional, timestamped before the model starts)</span></label>
      <textarea id="mine" placeholder="Write it your way before you see the model's."></textarea>
    </div>

    <label for="guess">Your guess: how many tokens?</label>
    <input id="guess" type="number" min="1" step="1" placeholder="300">

    <div class="row">
      <button id="go" disabled>Run</button>
      <span class="check" id="musicbox"><input type="checkbox" id="musicon" checked>
        <label for="musicon" style="margin:0;font-weight:400">Music follows the model</label></span>
    </div>
    <div id="status"></div>
  </section>

  <section id="middle">
    <div id="spiralwrap"><canvas id="spiral" width="1080" height="1080"></canvas></div>
    <canvas id="calib" width="1080" height="230"></canvas>
  </section>

  <section id="right">
    <div id="result"></div>
    <div id="out"></div>
    <div class="meta" id="meta"></div>
  </section>
</main>
<audio id="music" loop preload="auto"></audio>

<script>
const $ = id => document.getElementById(id);
const TURNS = 5;
let history = [];
let baseline = 15;          // tokens per second that plays the music at normal speed
let run = null;             // the current run
let shown = 0;              // the duck's position, eased toward run.n
let viewMax = 400;          // how many tokens the spiral holds, eased
let rate = 1;               // music speed
let humanFirstAt = null, guessAt = null;
let hasMusic = false;

// ---------------------------------------------------------------- setup
async function loadInfo() {
  try {
    const info = await (await fetch('/api/info')).json();
    hasMusic = info.music;
    if (hasMusic) { $('music').src = '/music'; }
    else { $('musicbox').style.display = 'none'; }
    if (info.baseline_tps) baseline = info.baseline_tps;
    const model = info.reachable
      ? (info.model || 'a model')
      : '<span class="err">not reachable at ' + info.llama + '</span>';
    $('meta').innerHTML = 'llama-server: ' + model +
      (hasMusic ? ' &nbsp;|&nbsp; music: ' + info.music_name : '') +
      ' &nbsp;|&nbsp; normal music speed at ' + baseline + ' tokens per second' +
      '<br>log: ' + info.log;
  } catch (e) {
    $('meta').innerHTML = '<span class="err">Could not talk to the game server.</span>';
  }
}
async function loadHistory() {
  try { history = await (await fetch('/api/history')).json(); } catch (e) { history = []; }
}

function updateButton() {
  const busy = run && !run.done;
  $('go').disabled = busy || !$('prompt').value.trim() || !(Number($('guess').value) >= 1);
}
$('prompt').addEventListener('input', updateButton);
$('guess').addEventListener('input', () => { guessAt = new Date().toISOString(); updateButton(); });
$('mine').addEventListener('input', () => { humanFirstAt = new Date().toISOString(); });

// ---------------------------------------------------------------- a run
$('go').addEventListener('click', async () => {
  const guess = Math.round(Number($('guess').value));
  run = { guess, n: 0, times: [], start: performance.now(), done: false, text: '' };
  shown = 0;
  $('out').textContent = '';
  $('result').textContent = '';
  updateButton();

  const audio = $('music');
  if (hasMusic && $('musicon').checked) {
    audio.volume = 1; audio.currentTime = 0; rate = 0.5; audio.playbackRate = rate;
    audio.play().catch(() => {});
  }

  let res;
  try {
    res = await fetch('/api/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: $('prompt').value, guess,
        human_first: $('mine').value, human_first_at: humanFirstAt, guess_at: guessAt })
    });
  } catch (e) { return fail('Could not reach the game server.'); }
  if (!res.ok) {
    let msg = 'Error ' + res.status;
    try { msg = (await res.json()).error || msg; } catch (e) {}
    return fail(msg);
  }

  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
      if (!chunk.startsWith('data:')) continue;
      let ev; try { ev = JSON.parse(chunk.slice(5)); } catch (e) { continue; }
      if (ev.t !== undefined) {
        run.n++; run.times.push(performance.now());
        if (!ev.r) { run.text += ev.t; $('out').textContent = run.text;
                     $('out').scrollTop = $('out').scrollHeight; }
      }
      if (ev.done) finish(ev);
    }
  }
  if (!run.done) fail('The run ended early.');
});

function fail(msg) {
  if (run) run.done = true;
  $('result').innerHTML = '<span class="err">' + msg + '</span>';
  stopMusic(); updateButton();
}

async function finish(ev) {
  run.done = true;
  run.n = ev.tokens;
  const diff = ev.tokens - ev.guess;
  const pct = ev.tokens ? Math.round(Math.abs(diff) / ev.tokens * 100) : 0;
  const verdict = diff === 0 ? 'Exactly right!'
    : diff > 0 ? 'You were ' + pct + '% under.' : 'You were ' + pct + '% over.';
  let line = 'You guessed ' + ev.guess + '. It wrote ' + ev.tokens + ' tokens in ' +
    ev.seconds.toFixed(1) + ' s';
  if (ev.tps) line += ' (' + ev.tps.toFixed(1) + ' per second)';
  if (ev.wh != null) line += ', about ' + (ev.wh * 1000).toFixed(1) + ' mWh of GPU energy';
  $('result').textContent = line + '. ' + verdict;
  if (ev.status !== 'finished') $('result').textContent += ' (' + ev.status + ')';
  stopMusic(); updateButton();
  await loadHistory();
}

function stopMusic() {
  const a = $('music');
  if (a.paused) return;
  const fade = setInterval(() => {
    a.volume = Math.max(0, a.volume - 0.05);
    if (a.volume <= 0) { clearInterval(fade); a.pause(); a.volume = 1; }
  }, 60);
}

function currentTps() {
  if (!run || run.done) return 0;
  const now = performance.now();
  const win = Math.min(1500, Math.max(300, now - run.start));
  let k = 0;
  for (let j = run.times.length - 1; j >= 0 && now - run.times[j] < win; j--) k++;
  return k / (win / 1000);
}

// ---------------------------------------------------------------- drawing
const sp = $('spiral'), g = sp.getContext('2d');
const W = sp.width, H = sp.height, R = 470;

function pos(i, maxN) {
  const f = Math.sqrt(Math.max(0, i) / maxN);
  const th = f * TURNS * 2 * Math.PI - Math.PI / 2;
  const r = 24 + f * R;
  return [W / 2 + r * Math.cos(th), H / 2 + r * Math.sin(th)];
}

function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  for (const m of [1, 2, 5, 10]) if (m * p >= x) return m * p;
  return 10 * p;
}

function drawDuck(x, y, facingLeft, bob) {
  g.save();
  g.translate(x, y + bob);
  if (facingLeft) g.scale(-1, 1);
  g.scale(1.6, 1.6);
  g.fillStyle = '#ffd84a';
  g.beginPath(); g.ellipse(0, 0, 13, 9, 0, 0, Math.PI * 2); g.fill();       // body
  g.beginPath(); g.moveTo(-12, -2); g.lineTo(-19, -7); g.lineTo(-11, 3); g.fill(); // tail
  g.beginPath(); g.arc(9, -10, 7, 0, Math.PI * 2); g.fill();                // head
  g.fillStyle = '#ff9a3c';
  g.beginPath(); g.moveTo(15, -11); g.lineTo(22, -9); g.lineTo(15, -7); g.fill(); // beak
  g.fillStyle = '#1a0f29';
  g.beginPath(); g.arc(11, -12, 1.4, 0, Math.PI * 2); g.fill();             // eye
  g.fillStyle = '#f0c232';
  g.beginPath(); g.ellipse(-2, 0, 7, 4, -0.3, 0, Math.PI * 2); g.fill();    // wing
  g.restore();
}

function drawSpiral(t) {
  const target = run ? Math.max(run.guess * 1.25, run.n * 1.1 + 10) : 400;
  viewMax += (target - viewMax) * 0.08;
  if (run) shown += (run.n - shown) * 0.25;

  g.clearRect(0, 0, W, H);

  // the whole path
  g.lineCap = 'round';
  g.strokeStyle = '#3b2857'; g.lineWidth = 6;
  g.beginPath();
  for (let k = 0; k <= 800; k++) {
    const [x, y] = pos(viewMax * k / 800, viewMax);
    k ? g.lineTo(x, y) : g.moveTo(x, y);
  }
  g.stroke();

  // number marks
  const step = niceStep(viewMax / 7);
  g.fillStyle = '#7d6a99'; g.font = '22px Noto Sans, sans-serif';
  for (let m = step; m < viewMax; m += step) {
    const [x, y] = pos(m, viewMax);
    g.beginPath(); g.arc(x, y, 5, 0, Math.PI * 2); g.fill();
    g.fillText(m, x + 9, y - 9);
  }

  // where the duck has walked
  if (run && shown > 0.5) {
    g.strokeStyle = '#b48cff'; g.lineWidth = 8;
    g.beginPath();
    const steps = Math.max(2, Math.round(800 * shown / viewMax));
    for (let k = 0; k <= steps; k++) {
      const [x, y] = pos(shown * k / steps, viewMax);
      k ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.stroke();
  }

  // the guess flag
  if (run) {
    const [fx, fy] = pos(run.guess, viewMax);
    g.strokeStyle = '#ffffff'; g.lineWidth = 4;
    g.beginPath(); g.moveTo(fx, fy); g.lineTo(fx, fy - 56); g.stroke();
    g.fillStyle = '#ffffff';
    g.beginPath(); g.moveTo(fx, fy - 56); g.lineTo(fx + 40, fy - 45); g.lineTo(fx, fy - 34); g.fill();
    g.font = '600 24px Noto Sans, sans-serif';
    g.fillText('your guess: ' + run.guess, fx + 8, fy - 64);
  }

  // the duck
  const n = run ? shown : 0;
  const [dx, dy] = pos(n, viewMax);
  const [nx] = pos(n + viewMax / 400, viewMax);
  const walking = run && !run.done;
  drawDuck(dx, dy - 14, nx < dx, walking ? Math.sin(t / 1000 * 12 * rate) * 4 : 0);

  // the count in the middle
  g.textAlign = 'center';
  g.fillStyle = '#ffffff'; g.font = '700 72px Noto Sans, sans-serif';
  g.fillText(run ? Math.round(shown) : 0, W / 2, H / 2 + 24);
  g.fillStyle = '#b9a9cf'; g.font = '24px Noto Sans, sans-serif';
  g.fillText('tokens', W / 2, H / 2 + 58);
  g.textAlign = 'start';
}

const cb = $('calib'), c = cb.getContext('2d');
function drawCalib() {
  const CW = cb.width, CH = cb.height, L = 200, Rm = 30, T = 44, B = 22;
  c.clearRect(0, 0, CW, CH);
  const rows = history.filter(r => r.status === 'finished' && r.guess && r.tokens);
  const midY = T + (CH - T - B) / 2;
  const yOf = e => midY - Math.max(-2, Math.min(2, e)) / 2 * (CH - T - B) / 2;

  c.fillStyle = '#b9a9cf'; c.font = '22px Noto Sans, sans-serif';
  c.fillText('guessed too high', 14, yOf(1.6) + 8);
  c.fillText('spot on', 14, midY + 8);
  c.fillText('guessed too low', 14, yOf(-1.6) + 8);
  c.strokeStyle = '#5b3d86'; c.lineWidth = 2;
  c.beginPath(); c.moveTo(L, midY); c.lineTo(CW - Rm, midY); c.stroke();

  if (!rows.length) {
    c.fillText('Your guesses will show up here.', L, T - 8);
    return;
  }
  const xOf = i => rows.length === 1 ? (L + CW - Rm) / 2
                                     : L + i * (CW - Rm - L) / (rows.length - 1);
  c.strokeStyle = '#7d5bb3'; c.lineWidth = 3;
  c.beginPath();
  rows.forEach((r, i) => { const x = xOf(i), y = yOf(Math.log2(r.guess / r.tokens));
                           i ? c.lineTo(x, y) : c.moveTo(x, y); });
  c.stroke();
  c.fillStyle = '#ffffff';
  rows.forEach((r, i) => { c.beginPath();
    c.arc(xOf(i), yOf(Math.log2(r.guess / r.tokens)), 7, 0, Math.PI * 2); c.fill(); });

  const last = rows.slice(-10);
  const meanAbs = last.reduce((s, r) => s + Math.abs(Math.log2(r.guess / r.tokens)), 0) / last.length;
  const typical = Math.round((Math.pow(2, meanAbs) - 1) * 100);
  c.fillStyle = '#f4eefc'; c.font = '600 24px Noto Sans, sans-serif';
  c.fillText(rows.length + ' runs. Last ' + last.length + ': typically off by ' + typical + '%', L, T - 8);
}

// ---------------------------------------------------------------- loop
function frame(t) {
  // music follows the model's speed
  if (run && !run.done && hasMusic && !$('music').paused) {
    const target = run.n === 0 ? 0.5 : Math.max(0.5, Math.min(2, currentTps() / baseline));
    rate += (target - rate) * 0.05;
    $('music').playbackRate = rate;
  }
  drawSpiral(t);
  drawCalib();
  if (run && !run.done) {
    $('status').textContent = run.n + ' tokens so far, ' + currentTps().toFixed(1) +
      ' per second' + (hasMusic && $('musicon').checked ? ', music at ' + rate.toFixed(2) + 'x' : '');
  } else if (!run) {
    $('status').textContent = 'Waiting for your guess.';
  } else {
    $('status').textContent = 'Done. Change the prompt or the guess and run again.';
  }
  requestAnimationFrame(frame);
}

function fitSpiral() {
  const wrap = $('spiralwrap');
  const size = Math.floor(Math.min(wrap.clientWidth, wrap.clientHeight)) - 2;
  sp.style.width = size + 'px';
  sp.style.height = size + 'px';
  // keep the chart's text the same size whatever its shape
  const cw = Math.round(cb.clientWidth * cb.height / Math.max(1, cb.clientHeight));
  if (cw > 0 && cw !== cb.width) cb.width = cw;
}
const ro = new ResizeObserver(fitSpiral);
ro.observe($('spiralwrap'));
ro.observe(cb);
fitSpiral();

loadInfo();
loadHistory();
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def main():
    global CFG
    ap = argparse.ArgumentParser(description="Guess the tokens: a slow loop game.")
    ap.add_argument("--llama", default="http://127.0.0.1:8080",
                    help="address of llama-server (default http://127.0.0.1:8080)")
    ap.add_argument("--port", type=int, default=8765,
                    help="port for this game's page (default 8765)")
    ap.add_argument("--music", default=None,
                    help="an audio file to play while the model writes")
    ap.add_argument("--vault", default="~/AI Vault",
                    help="vault folder; the log goes in <vault>/provenance/")
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="most tokens the model may write in one run")
    ap.add_argument("--timeout", type=int, default=600,
                    help="seconds to wait for llama-server")
    ap.add_argument("--no-browser", action="store_true",
                    help="do not open the page automatically")
    CFG = ap.parse_args()
    CFG.llama = CFG.llama.rstrip("/")
    CFG.vault = pathlib.Path(CFG.vault).expanduser()
    if CFG.music:
        CFG.music = pathlib.Path(CFG.music).expanduser()
        if not CFG.music.is_file():
            sys.exit(f"Music file not found: {CFG.music}")
    CFG.hasher = ModelHasher(pathlib.Path("~/.cache/token-game/model-sha256.json")
                             .expanduser())

    info = llama_props()
    if info["model_path"]:
        CFG.hasher.get(info["model_path"])   # start hashing the model now

    url = f"http://127.0.0.1:{CFG.port}"
    print(f"Guess the tokens is running at {url}")
    print(f"llama-server: {CFG.llama} "
          f"({'found ' + (info['model_name'] or 'a model') if info['reachable'] else 'NOT reachable yet'})")
    print(f"Provenance log: {log_path()}")
    print("Press Ctrl+C here to stop.")
    server = ThreadingHTTPServer(("127.0.0.1", CFG.port), Handler)
    if not CFG.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
