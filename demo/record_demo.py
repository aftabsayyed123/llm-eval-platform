"""Records the platform demo video: real evaluation of SupportPilot, a quality gate catching a bad release,
the comparison report, live questions in SupportPilot, the live health check, and the Grafana dashboard.

Before running:  SupportPilot is up (cd ../supportpilot && docker compose up -d), this platform's stack is up
                 (docker compose up -d), and .env has TARGET_URL / TARGET_API_KEY / EVALKIT_API_KEY / GRAFANA_PASSWORD.
One-time setup:  pip install playwright imageio-ffmpeg       (uses your installed Google Chrome)
Run:             python demo/record_demo.py --pace 1.3       → demo/output/evalkit_demo.mp4 + demo/output/timeline.txt

The commands in the video are really executed (one real SupportPilot evaluation: about $0.10 of OpenAI usage).
Simulated background traffic is sent under the app name "supportpilot-simulated", so the dashboard has a few
minutes of history; real SupportPilot traffic shows as "supportpilot".
"""
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

W, H = 1600, 900
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo" / "output"
API = "http://127.0.0.1:8003"
SUPPORTPILOT_UI = "http://127.0.0.1:8000/demo/"
GRAFANA = "http://127.0.0.1:3000"

QUESTIONS = ["My order hasn't shipped yet. Can I still change the delivery address?",
             "My parcel has not arrived after 8 business days. What can I do?",
             "Do you sell laptops?"]

TERMINAL = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Terminal</title><style>
body{margin:0;background:#0d1117;color:#c9d1d9;font:17px/1.5 ui-monospace,Menlo,monospace}
#bar{background:#161b22;padding:10px 16px;color:#8b949e;font:14px system-ui;border-bottom:1px solid #30363d}
#t{padding:18px 26px 140px;white-space:pre-wrap}
.cmd{color:#7ee787}.cmd:before{content:"$ ";color:#8b949e}.pass{color:#3fb950;font-weight:700}
.fail{color:#ff7b72;font-weight:700}.note{color:#d2a8ff}.dim{color:#8b949e}
</style></head><body><div id="bar">llm-eval-platform — terminal</div><div id="t"></div><script>
window.addLine=(text,cls)=>{const d=document.createElement('div');d.textContent=text;if(cls)d.className=cls;
document.getElementById('t').appendChild(d);window.scrollTo(0,document.body.scrollHeight);return d;};
window.clearTerm=()=>{document.getElementById('t').replaceChildren();};
window.spin=(label)=>{const d=addLine('','dim');const s=Date.now();const f='⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏';let i=0;
 const h=setInterval(()=>{d.textContent=f[i++%10]+' '+label+'  '+((Date.now()-s)/1000).toFixed(0)+'s';},120);
 window.stopSpin=()=>{clearInterval(h);d.remove();};};
</script></body></html>"""

# Visible cursor, caption bar, highlight rings and title cards, injected into every page of the recording.
OVERLAY = """
(() => {
  if (window.top !== window || window.__demo) return;
  window.__demo = true;
  const CSS = `
    #demo-cursor{position:fixed;width:22px;height:22px;border-radius:50%;background:rgba(43,89,195,.35);
      border:2px solid #2b59c3;pointer-events:none;z-index:2147483647;transform:translate(-50%,-50%);left:50%;top:50%}
    #demo-caption{position:fixed;left:50%;bottom:28px;transform:translateX(-50%);max-width:78%;padding:12px 22px;
      border-radius:12px;background:rgba(17,24,39,.9);color:#fff;font:600 22px/1.35 system-ui,sans-serif;
      text-align:center;z-index:2147483646;pointer-events:none;opacity:0;transition:opacity .3s}
    .demo-ring{position:fixed;border:3px solid #f79009;border-radius:10px;box-shadow:0 0 0 6px rgba(247,144,9,.25);
      pointer-events:none;z-index:2147483645;transition:opacity .3s}
    #demo-card{position:fixed;inset:0;background:#111827;color:#fff;display:flex;flex-direction:column;
      align-items:center;justify-content:center;gap:18px;z-index:2147483647;font-family:system-ui,sans-serif;text-align:center}
    #demo-card h1{font-size:54px;margin:0;padding:0 40px} #demo-card p{font-size:26px;line-height:1.6;margin:0;color:#c7d2fe;white-space:pre-line}`;
  const ensure = () => {
    if (!document.body) return null;
    if (!document.getElementById('demo-style')) {
      const style = document.createElement('style'); style.id = 'demo-style'; style.textContent = CSS;
      (document.head || document.body).appendChild(style);
      const cursor = document.createElement('div'); cursor.id = 'demo-cursor'; document.body.appendChild(cursor);
      const caption = document.createElement('div'); caption.id = 'demo-caption'; document.body.appendChild(caption);
    }
    return true;
  };
  document.addEventListener('DOMContentLoaded', ensure);
  addEventListener('mousemove', e => { if (!ensure()) return; const c = document.getElementById('demo-cursor');
    c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  window.__caption = text => { if (!ensure()) return; const c = document.getElementById('demo-caption');
    c.textContent = text; c.style.opacity = text ? 1 : 0; };
  window.__ring = (selector, ms) => {
    ensure();
    const target = document.querySelector(selector);
    if (!target) return;
    target.scrollIntoView({block: 'center', behavior: 'smooth'});
    setTimeout(() => {
      const r = target.getBoundingClientRect(), ring = document.createElement('div');
      ring.className = 'demo-ring';
      Object.assign(ring.style, {left: r.left - 6 + 'px', top: r.top - 6 + 'px', width: r.width + 12 + 'px', height: r.height + 12 + 'px'});
      document.body.appendChild(ring);
      setTimeout(() => { ring.style.opacity = 0; setTimeout(() => ring.remove(), 400); }, ms);
    }, 400);
  };
  window.__card = (title, sub) => {
    ensure();
    let card = document.getElementById('demo-card');
    if (!title) { if (card) card.remove(); return; }
    if (!card) { card = document.createElement('div'); card.id = 'demo-card'; document.body.appendChild(card); }
    card.replaceChildren();
    const h = document.createElement('h1'); h.textContent = title;
    const p = document.createElement('p'); p.textContent = sub || '';
    card.append(h, p);
  };
})();
"""


class Screencast:
    """Frames straight from Chrome (DevTools screencast); restarted after each page change."""

    def __init__(self, page, folder: Path):
        self.page, self.folder, self.frames, self.cdp = page, folder, [], None
        self.start()

    def start(self):
        if self.cdp:
            self.stop_cast()
        self.cdp = self.page.context.new_cdp_session(self.page)
        self.cdp.on("Page.screencastFrame", self._frame)
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": W, "maxHeight": H})

    def _frame(self, event):
        path = self.folder / f"f{len(self.frames):06d}.jpg"
        path.write_bytes(base64.b64decode(event["data"]))
        self.frames.append((event["metadata"]["timestamp"], path))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})
        except Exception:
            pass

    def stop_cast(self):
        try:
            self.cdp.send("Page.stopScreencast")
            self.cdp.detach()
        except Exception:
            pass

    def stop(self):
        self.stopped_at = time.time()
        self.stop_cast()


def encode(frames: list, mp4: Path, end: float) -> None:
    """Chrome only sends a frame when the screen changes, so each frame is shown until the next one arrives."""
    import imageio_ffmpeg
    concat = mp4.parent / "frames.txt"
    lines = []
    for (stamp, path), (next_stamp, _) in zip(frames, frames[1:] + [(max(end, frames[-1][0] + 0.5), None)]):
        lines += [f"file '{path.resolve()}'", f"duration {max(next_stamp - stamp, 0.001):.3f}"]
    lines.append(f"file '{frames[-1][1].resolve()}'")
    concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(concat), "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                    f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps=30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)
    concat.unlink(missing_ok=True)


class Director:
    def __init__(self, page, cast: Screencast, pace: float):
        self.page, self.cast, self.pace, self.start, self.timeline = page, cast, pace, time.monotonic(), []

    def wait(self, seconds: float):
        self.page.wait_for_timeout(int(seconds * 1000 * self.pace))

    def goto(self, url: str, settle: float = 2.5):
        self.page.goto(url, wait_until="domcontentloaded")
        self.cast.start()
        self.wait(settle)

    def scene(self, caption: str, narration: str = ""):
        stamp = time.monotonic() - self.start
        self.timeline.append(f"{int(stamp // 60)}:{stamp % 60:04.1f}  {caption}" + (f"\n        SAY: {narration}" if narration else ""))
        try:
            self.page.evaluate("t => window.__caption && window.__caption(t)", caption)
        except Exception:
            pass

    def click(self, selector: str):
        target = self.page.locator(selector).first
        target.scroll_into_view_if_needed()
        box = target.bounding_box()
        if box:
            self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=25)
        target.click()
        self.wait(0.4)

    def type(self, selector: str, text: str, delay_ms: int = 25):
        self.click(selector)
        self.page.locator(selector).first.press_sequentially(text, delay=delay_ms)

    def ring(self, selector: str, seconds: float = 2.5):
        self.page.evaluate("([s, ms]) => window.__ring(s, ms)", [selector, int(seconds * 1000 * self.pace)])
        self.wait(seconds)

    def card(self, title: str, sub: str, seconds: float):
        self.page.evaluate("([t, s]) => window.__card(t, s)", [title, sub])
        self.wait(seconds)
        self.page.evaluate("() => window.__card(null)")

    # --- terminal scenes: the commands really run, and their real output is shown ---
    def line(self, text: str, cls: str = ""):
        self.page.evaluate("([t, c]) => addLine(t, c)", [text, cls])

    def shell(self, label: str, args: list[str], spinner: str = "") -> int:
        self.line(label or "python -m evalkit " + " ".join(args), "cmd")
        self.wait(0.6)
        if spinner:
            self.page.evaluate("s => spin(s)", spinner)
        process = subprocess.Popen([sys.executable, "-m", "evalkit", *args], cwd=ROOT, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while process.poll() is None:
            self.page.wait_for_timeout(250)          # keeps the page (and the spinner) alive while it runs
        output = process.stdout.read()
        if spinner:
            self.page.evaluate("() => stopSpin()")
        for text in output.rstrip().splitlines():
            cls = "fail" if text.startswith("FAIL") or "failed" in text else "pass" if "passed" in text else ""
            self.line(text, cls)
            self.page.wait_for_timeout(int(90 * self.pace))
        self.wait(0.8)
        return process.returncode


def terminal(d: Director):
    page_file = OUT / "terminal.html"
    page_file.write_text(TERMINAL, encoding="utf-8")
    d.goto(page_file.as_uri(), 0.5)


def check_ready(env: dict) -> None:
    problems = []
    for name in ("TARGET_URL", "TARGET_API_KEY", "EVALKIT_API_KEY", "GRAFANA_PASSWORD"):
        if not env.get(name):
            problems.append(f"{name} missing in .env")
    for url in (f"{API}/health", "http://127.0.0.1:8000/health", f"{GRAFANA}/api/health"):
        try:
            httpx.get(url, timeout=3).raise_for_status()
        except httpx.HTTPError:
            problems.append(f"not reachable: {url}")
    if problems:
        raise SystemExit("Not ready:\n  " + "\n  ".join(problems))


def record(pace: float, sim_minutes: float) -> Path:
    env = os.environ
    check_ready(env)
    OUT.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT / "frames"
    shutil.rmtree(raw_dir, ignore_errors=True)
    raw_dir.mkdir()
    # background traffic so the dashboard has a few minutes of history by the time we show it
    sim = subprocess.Popen([sys.executable, "simulate_traffic.py", "--url", API, "--minutes", str(sim_minutes),
                            "--app", "supportpilot-simulated", "--bad-share", "0.25"], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=False, args=[f"--window-size={W},{H + 120}"])
            context = browser.new_context(viewport={"width": W, "height": H}, bypass_csp=True)
            context.add_init_script(OVERLAY)
            page = context.new_page()
            OUT.joinpath("terminal.html").write_text(TERMINAL, encoding="utf-8")
            page.goto(OUT.joinpath("terminal.html").as_uri())
            cast = Screencast(page, raw_dir)
            d = Director(page, cast, pace)

            d.card("LLM Evaluation & Monitoring Platform",
                   "Tests an AI app before release · watches it after release\nlive demo on SupportPilot, my RAG support bot", 4.0)
            d.scene("Before release: ask SupportPilot 21 known questions and score every answer",
                    "Before a release, the platform asks SupportPilot 21 known customer questions and scores every answer.")
            d.shell("", ["run", "--dataset", "datasets/supportpilot_qa.jsonl", "--target", "http", "--workers", "6"],
                    spinner="asking SupportPilot 21 questions · GPT-4o judges each answer")
            d.scene("Groundedness = share of sentences backed by the knowledge base (plain code, no AI)",
                    "Groundedness is plain code: what share of the sentences is backed by the knowledge base. "
                    "GPT-4o, checked against human labels first, scores correctness and helpfulness.")
            d.wait(4.0)
            d.scene("Quality gate: the same check a pull request must pass in CI",
                    "Then the quality gate, the same check that runs on every pull request.")
            d.shell("", ["gate", "latest", "--config", "gates_supportpilot.yml"])
            d.wait(1.5)

            d.scene("Now a bad release: a version that adds friendly but INVENTED promises",
                    "Now let's simulate a bad release: a version that adds friendly but invented promises.")
            d.page.evaluate("() => clearTerm()")
            d.shell("", ["run", "--dataset", "datasets/support_qa.jsonl", "--target", "demo-extractive"])
            d.shell("", ["run", "--dataset", "datasets/support_qa.jsonl", "--target", "demo-chatty"])
            d.scene("The gate blocks it: groundedness and judge scores dropped significantly",
                    "The gate blocks it. Groundedness dropped, and the drop is statistically significant, not noise.")
            d.shell("", ["gate", "latest", "--baseline", "previous", "--config", "gates.yml"])
            d.wait(2.0)
            d.shell("", ["compare", "previous", "latest", "--html", "reports/compare.html"])

            d.goto((ROOT / "reports" / "compare.html").as_uri(), 1.5)
            d.scene("The report: a change is 'worse' only if the 95% bootstrap interval excludes zero",
                    "The report shows each metric with a 95 percent confidence interval, so we don't chase noise.")
            d.ring("table", 4.0)
            d.scene("…and it names the exact invented sentences", "And it names the exact sentences that were made up.")
            d.ring(".reg", 4.5)

            d.goto(SUPPORTPILOT_UI, 3.0)
            d.scene("After release: real customers ask SupportPilot…",
                    "After release, real customers talk to SupportPilot. Every answer is sent to the platform in the background.")
            for question in QUESTIONS:
                before = page.locator(".msg.bot").count()
                d.type("#input", question, delay_ms=18)
                d.click("#send")
                page.wait_for_function(f"() => document.querySelectorAll('.msg.bot').length > {before}", timeout=60_000)
                d.wait(2.0)

            terminal(d)
            d.scene("Each answer is scored live: groundedness, latency, cost, thumbs-down rate",
                    "Each answer is scored as it arrives. Here's the live health check for SupportPilot.")
            d.line(f"curl -H 'X-API-Key: ••••' {API}/monitor/supportpilot?hours=1", "cmd")
            d.wait(1.0)
            health = httpx.get(f"{API}/monitor/supportpilot", params={"hours": 1}, timeout=10,
                               headers={"X-API-Key": env["EVALKIT_API_KEY"]}).json()
            for text in json.dumps(health, indent=2).splitlines():
                d.line(text)
                page.wait_for_timeout(int(60 * pace))
            d.wait(4.0)

            d.goto(f"{GRAFANA}/login", 2.0)
            page.fill("input[name='user']", "admin")
            page.fill("input[name='password']", env["GRAFANA_PASSWORD"])   # local Grafana from your own .env
            page.keyboard.press("Enter")
            page.wait_for_timeout(2500)
            d.goto(f"{GRAFANA}/d/llm-overview/?orgId=1&from=now-15m&to=now&refresh=10s&kiosk", 6.0)
            d.scene("Grafana: requests, spend, p95 latency and poorly-grounded answers, per app",
                    "And in Grafana: requests, spend, latency and the share of poorly grounded answers, with alerts. "
                    "The simulated app has a quarter of its answers invented on purpose, and it stands out straight away.")
            d.wait(9.0)

            d.scene("")
            d.card("Measure before release · watch after release",
                   "calibrated LLM judge · bootstrap CIs · CI quality gate · Prometheus + Grafana · feedback loop\n"
                   "github.com/aftabsayyed123/llm-eval-platform", 4.5)
            timeline = d.timeline
            cast.stop()
            frames = sorted(cast.frames)
            browser.close()
    finally:
        sim.terminate()

    mp4 = OUT / "evalkit_demo.mp4"
    encode(frames, mp4, cast.stopped_at)
    shutil.rmtree(raw_dir, ignore_errors=True)
    (OUT / "terminal.html").unlink(missing_ok=True)
    (OUT / "timeline.txt").write_text("\n".join(timeline) + "\n", encoding="utf-8")
    return mp4


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--pace", type=float, default=1.0, help="1.0 = normal; 1.3 = more room to talk")
    parser.add_argument("--sim-minutes", type=float, default=6, help="how long simulated background traffic runs")
    args = parser.parse_args()
    video = record(args.pace, args.sim_minutes)
    print(f"Video:    {video}\nTimeline: {OUT / 'timeline.txt'}")


if __name__ == "__main__":
    main()
