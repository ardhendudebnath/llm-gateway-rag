"""Record the demo video for the README, from a real run on the kind cluster.

    NEXUSGATE_ADMIN_TOKEN=... python scripts/record_video.py              # writes docs/demo.mp4
    NEXUSGATE_ADMIN_TOKEN=... python scripts/record_video.py --keep build/video   # keep the frames

Two parts, both recorded rather than staged:

1. scripts/demo.py, replayed as terminal frames at the speed it ran (record_gif.py's method).
2. The Grafana dashboard, photographed once a second while this script sends traffic, makes the
   primary provider fail, and lets it recover. It plays faster than it happened, and says so on
   screen; the panel beside it shows what the clients saw in that second.

No credential can reach a frame: the terminal shows only what demo.py printed, the browser sees
Grafana's anonymous read-only view, and the run stops if either ever contains the admin token or
an API key. Needs the kind overlay (fault injection is on there), and three packages the project
itself doesn't: `pip install playwright imageio-ffmpeg pillow && playwright install chromium`.
"""

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
from PIL import Image, ImageDraw
from record_gif import ANSI, BAR, BG, DIM, FG, PROMPT, Terminal, capture, load_fonts, parse_ansi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loadtest"))

from traffic import POPULAR  # noqa: E402

GREEN, YELLOW, CYAN, RED = ANSI["32"], ANSI["33"], ANSI["36"], "#f7768e"
WIDTH, HEIGHT, MAIN = 1920, 1080, 1360  # the dashboard or terminal, then the side panel
SIDE = WIDTH - MAIN
FPS = 20
PRIMARY, SECONDARY = "mock-primary", "mock-secondary"
# Rendered a little smaller than life, so that the dashboard's first four rows fit the frame.
ZOOM = 0.92
DASHBOARD = "/d/nexusgate/nexusgate?orgId=1&from=now-5m&to=now&refresh=5s&kiosk"

WALKTHROUGH = {  # what the side panel says while demo.py is on a step
    0: "One command, against a Kubernetes cluster running on this laptop.",
    1: "API replicas behind one address, with Redis and Qdrant for their shared state.",
    2: "One OpenAI-style request. The gateway picks the provider and meters the cost.",
    3: "The same question again. A semantic cache answers it for nothing.",
    4: "This route's first provider always fails. The caller still gets an answer.",
    5: "An upload returns at once. A worker chunks, embeds and indexes it.",
    6: "Hybrid search, a reranker, then an answer from the passages it found.",
    7: "An agent that plans its searches, drafts, criticises the draft and revises it.",
    8: "Every request is metered per key, and so is what the cache saved.",
}


@dataclass
class Second:
    """What the clients saw in one second of the live part, and what was going on."""

    at: float
    stage: str
    answered: dict[str, int]  # by deployment; "cache" for a cache hit
    failed: int
    failed_so_far: int
    p50_ms: float
    circuit_open: bool
    events: list[tuple[float, str]]


@dataclass
class Traffic:
    """Steady requests from one key: mostly new questions, some repeated ones the cache knows."""

    api: httpx.AsyncClient
    auth: dict
    rps: float
    seen: deque = field(default_factory=deque)  # (finished at, who answered, ms), None if it failed
    failed_so_far: int = 0
    sent: int = 0

    async def one(self, n: int) -> None:
        popular = n % 4 == 0
        content = POPULAR[n // 4 % len(POPULAR)] if popular else f"question {uuid.uuid4().hex}"
        body = {
            "model": "mock",
            "cache": popular,
            "messages": [{"role": "user", "content": content}],
        }
        who, ms = None, 0.0
        try:
            r = await self.api.post("/v1/chat/completions", headers=self.auth, json=body)
            r.raise_for_status()
            meta = r.json()["nexusgate"]
            # The gateway's own timing: a client's would add this machine's port forwarding.
            who, ms = "cache" if meta["cached"] else meta["deployment"], meta["latency_ms"]
        except (httpx.HTTPError, KeyError):
            self.failed_so_far += 1
        self.seen.append((time.monotonic(), who, ms))

    async def run(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            due = time.monotonic()
            while True:
                tasks.create_task(self.one(self.sent))
                self.sent += 1
                due += 1 / self.rps
                await asyncio.sleep(max(0.0, due - time.monotonic()))

    def last_second(self) -> tuple[Counter, int, float]:
        now = time.monotonic()
        while self.seen and self.seen[0][0] < now - 1:
            self.seen.popleft()
        answered = Counter(who for _, who, _ in self.seen if who)
        took = [ms for _, who, ms in self.seen if who and who != "cache"]
        failed = sum(1 for _, who, _ in self.seen if who is None)
        return answered, failed, statistics.median(took) if took else 0.0


def refuse_secrets(text: str, secrets: list[str], where: str) -> None:
    if any(secret and secret in text for secret in secrets):
        raise SystemExit(f"a credential is visible in {where}; nothing was recorded")


# --- part 2: the dashboard, live -----------------------------------------------------------------


async def record_dashboard(args, token: str, shots: Path) -> list[Second]:
    from playwright.async_api import async_playwright

    admin = {"X-Admin-Token": token}
    # A connection per request, as from separate clients, so every API replica gets a share.
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=0)
    async with (
        httpx.AsyncClient(base_url=args.base_url, timeout=30, limits=limits) as api,
        async_playwright() as playwright,
    ):
        r = await api.post(
            "/v1/admin/keys",
            headers=admin,
            json={
                "tenant_id": f"video-{uuid.uuid4().hex[:6]}",
                "name": "demo video",
                "rate_limit_capacity": 1000,
                "rate_limit_refill_per_sec": 200.0,
            },
        )
        r.raise_for_status()
        key, key_id = r.json()["api_key"], r.json()["record"]["key_id"]
        browser = await playwright.chromium.launch()
        traffic = Traffic(api, {"Authorization": f"Bearer {key}"}, args.rps)
        sender = asyncio.create_task(traffic.run())
        try:
            view = {"width": round(MAIN / ZOOM), "height": round(HEIGHT / ZOOM)}
            page = await browser.new_page(viewport=view, device_scale_factor=ZOOM)
            await page.goto(args.grafana_url + DASHBOARD)
            await page.get_by_text("Provider calls by outcome").wait_for(timeout=60_000)
            await asyncio.sleep(args.warm_up)
            return await film(args, api, admin, traffic, page, shots, [token, key])
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
            await api.delete(f"/v1/admin/faults/{PRIMARY}", headers=admin)
            await api.delete(f"/v1/admin/keys/{key_id}", headers=admin)
            await browser.close()


async def film(args, api, admin, traffic, page, shots, secrets) -> list[Second]:
    seconds: list[Second] = []
    events: list[tuple[float, str]] = []
    stage, was_open = "healthy", False
    start = time.monotonic()
    fail_at, heal_at = args.healthy, args.healthy + args.failing
    end = heal_at + args.recovering
    while (at := time.monotonic() - start) < end:
        if stage == "healthy" and at >= fail_at:
            url = f"/v1/admin/faults/{PRIMARY}"
            (await api.put(url, headers=admin, json={"failure_rate": 1.0})).raise_for_status()
            stage = "failing"
            events.append((at, f"fault: {PRIMARY} fails every call"))
        elif stage == "failing" and at >= heal_at:
            (await api.delete(f"/v1/admin/faults/{PRIMARY}", headers=admin)).raise_for_status()
            stage = "recovering"
            events.append((at, f"fault removed from {PRIMARY}"))
        shared = (await api.get("/v1/admin/providers", headers=admin)).json()["shared"] or {}
        is_open = shared.get(PRIMARY, {}).get("open", False)
        if is_open and not was_open:
            again = any("opens" in event for _, event in events)
            what = "a probe fails, it stays open" if again else "circuit opens, calls go elsewhere"
            events.append((at, what))
        # An expired cooldown is a probe, not a recovery: that takes the primary answering again.
        answered, failed, p50 = traffic.last_second()
        if (
            stage == "recovering"
            and answered[PRIMARY]
            and not any("closes" in event for _, event in events)
        ):
            events.append((at, "a probe succeeds, circuit closes"))
        was_open = is_open
        refuse_secrets(await page.content(), secrets, "the dashboard")
        await page.screenshot(path=shots / f"{len(seconds):04d}.png")
        seconds.append(
            Second(
                at, stage, dict(answered), failed, traffic.failed_so_far, p50, is_open, list(events)
            )
        )
        await asyncio.sleep(max(0.0, len(seconds) - (time.monotonic() - start)))
    return seconds


# --- drawing -------------------------------------------------------------------------------------


class Side:
    """The panel on the right: what is happening, and what it means for the clients."""

    PAD = 34

    def __init__(self):
        self.text, self.text_bold = load_fonts(22)
        self.small, _ = load_fonts(18)
        _, self.title = load_fonts(34)
        _, self.big = load_fonts(54)

    def canvas(self, title: str, note: str) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
        img = Image.new("RGB", (SIDE, HEIGHT), BAR)
        draw = ImageDraw.Draw(img)
        draw.text((self.PAD, 34), "NexusGate", font=self.title, fill=PROMPT)
        draw.text((self.PAD, 82), "LLM gateway + RAG backend", font=self.small, fill=DIM)
        y = self.lines(draw, 150, title, self.text_bold, CYAN)
        return img, draw, self.lines(draw, y + 10, note, self.text, FG) + 26

    def lines(self, draw, y: int, text: str, font, fill: str) -> int:
        cols = int((SIDE - 2 * self.PAD) / font.getlength("M"))
        step = round(font.size * 1.4)
        for line in textwrap.wrap(text, cols):
            draw.text((self.PAD, y), line, font=font, fill=fill)
            y += step
        return y

    def walkthrough(self, step: int) -> Image.Image:
        title = "The walkthrough" if step == 0 else f"Step {step} of {len(WALKTHROUGH) - 1}"
        return self.canvas(title, WALKTHROUGH[step])[0]

    def live(self, now: Second, speed: float) -> Image.Image:
        title, note = {
            "healthy": ("Under load", "Steady traffic; one request in four repeats a question."),
            "failing": ("The provider goes down", "Every call to the primary now fails."),
            "recovering": ("The provider recovers", "The circuit tests it before trusting it."),
        }[now.stage]
        img, draw, _ = self.canvas(title, note)
        total = sum(now.answered.values())
        y = 290
        for label, value, colour in (
            ("requests answered per second", f"{total}", FG),
            (
                "failed requests, in total",
                f"{now.failed_so_far}",
                RED if now.failed_so_far else GREEN,
            ),
            ("provider answer time, median", f"{now.p50_ms:.0f} ms", FG),
        ):
            draw.text((self.PAD, y), label, font=self.small, fill=DIM)
            draw.text((self.PAD, y + 20), value, font=self.big, fill=colour)
            y += 100
        draw.text((self.PAD, y + 6), "answered by", font=self.small, fill=DIM)
        y += 36
        for name, colour in ((PRIMARY, GREEN), (SECONDARY, YELLOW), ("cache", CYAN)):
            count = now.answered.get(name, 0)
            draw.text((self.PAD, y), f"{name:<15}{count:>3}", font=self.text, fill=FG)
            left = self.PAD + 260
            width = (SIDE - self.PAD - left) * count / max(total, 1)
            draw.rectangle((left, y + 4, left + max(width, 1), y + 22), fill=colour)
            y += 34
        y += 22
        for at, event in now.events:
            draw.text((self.PAD, y), f"{at:>3.0f} s", font=self.small, fill=DIM)
            for line in textwrap.wrap(event, 40):
                draw.text((self.PAD + 66, y), line, font=self.small, fill=YELLOW)
                y += 25
            y += 6
        clock = f"{now.at:.0f} s into the run, shown at {speed:g}x speed"
        draw.text((self.PAD, HEIGHT - 50), clock, font=self.small, fill=DIM)
        return img


def beside(main: Image.Image, side: Image.Image) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    img.paste(main, (0, 0))
    img.paste(side, (MAIN, 0))
    return img


def walkthrough_frames(lines: list[tuple[float, str]], side: Side):
    """(frame, seconds) for the terminal part, at recorded speed, scrolled to the last lines."""
    cols, rows = 88, 26
    term = Terminal(cols, rows, "nexusgate: demo walkthrough", scale=1.675)
    prompt = [("$ ", PROMPT, True)]
    command = "python scripts/demo.py"

    def frame(shown: list, step: int) -> Image.Image:
        return beside(term.frame(shown[-rows:]), side.walkthrough(step))

    for n in range(0, len(command) + 1, 2):
        yield frame([[*prompt, (command[:n], FG, False)]], 0), 0.08
    shown, step = [[*prompt, (command, FG, False)]], 0
    for i, (at, text) in enumerate(lines):
        spans = parse_ansi(text)
        shown.append(spans)
        head = "".join(part for part, _, _ in spans).split(".")[0]
        if head.isdigit() and spans[0][2]:
            step = int(head)
        gap = lines[i + 1][0] - at if i + 1 < len(lines) else 3.0
        if gap > 0.02:
            yield frame(shown, step), gap


def dashboard_frames(seconds: list[Second], shots: Path, side: Side, speed: float):
    for i, now in enumerate(seconds):
        last = i + 1 == len(seconds)
        with Image.open(shots / f"{i:04d}.png") as shot:
            yield (
                beside(shot.convert("RGB"), side.live(now, speed)),
                3.0 if last else (seconds[i + 1].at - now.at) / speed,
            )


def encode(frames, out: Path, crf: int) -> float:
    """Pipe (frame, seconds) pairs to ffmpeg at a constant rate; returns the length in seconds."""
    import imageio_ffmpeg

    out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        *(imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"),
        *("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS)),
        *("-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf)),
        *("-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)),
    ]
    due, written = 0.0, 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for image, seconds in frames:
            due += seconds
            data = image.tobytes()
            while written < round(due * FPS):
                ffmpeg.stdin.write(data)
                written += 1
        ffmpeg.stdin.close()
    if ffmpeg.returncode:
        raise SystemExit("ffmpeg failed")
    return written / FPS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo.mp4")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--grafana-url", default="http://localhost:3000")
    parser.add_argument("--rps", type=float, default=30, help="requests per second")
    parser.add_argument("--pace", type=float, default=1.9, help="demo.py's pause between steps")
    parser.add_argument("--warm-up", type=float, default=90, help="traffic before filming, s")
    parser.add_argument("--healthy", type=float, default=40, help="seconds filmed before the fault")
    parser.add_argument("--failing", type=float, default=90, help="seconds the fault lasts")
    parser.add_argument("--recovering", type=float, default=100, help="seconds filmed after it")
    parser.add_argument("--speed", type=float, default=5, help="how fast the dashboard part plays")
    parser.add_argument("--crf", type=int, default=28, help="x264 quality: lower is bigger")
    parser.add_argument("--keep", type=Path, help="keep the screenshots and the log here")
    args = parser.parse_args()
    token = os.environ.get("NEXUSGATE_ADMIN_TOKEN")
    if not token:
        parser.error("set NEXUSGATE_ADMIN_TOKEN")

    with tempfile.TemporaryDirectory() as tmp:
        shots = args.keep or Path(tmp)
        shots.mkdir(parents=True, exist_ok=True)
        lines = capture(["--base-url", args.base_url, "--pace", str(args.pace)])
        refuse_secrets("\n".join(text for _, text in lines), [token, "ng_"], "the walkthrough")
        print(f"walkthrough: {len(lines)} lines in {lines[-1][0]:.0f} s", flush=True)
        seconds = asyncio.run(record_dashboard(args, token, shots))
        log = {"lines": lines, "seconds": [asdict(s) for s in seconds]}
        (shots / "run.json").write_text(json.dumps(log, indent=1), "utf-8")
        print(f"dashboard: {len(seconds)} screenshots, {seconds[-1].failed_so_far} failed requests")

        side = Side()

        def frames():
            yield from walkthrough_frames(lines, side)
            yield from dashboard_frames(seconds, shots, side, args.speed)

        length = encode(frames(), args.out, args.crf)
    print(f"{args.out}: {length:.0f} s, {args.out.stat().st_size / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
