import { ACTIONS, CLASSIC_GRID, parseGrid } from "./envs/gridworld";
import type { Command, Event } from "./worker/protocol";
import { SPEEDS, shortcutFor, smooth, stepSpeed, valueColor } from "./ui/viz";
import type { ThemeName } from "./ui/viz";

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing #${id}`);
  return el as T;
};

const spec = parseGrid(CLASSIC_GRID);
const gridCanvas = $<HTMLCanvasElement>("grid");
const curveCanvas = $<HTMLCanvasElement>("curve");
const seedInput = $<HTMLInputElement>("seed");
const algoInput = $<HTMLSelectElement>("algo");
const speedInput = $<HTMLInputElement>("speed");
const toggleBtn = $<HTMLButtonElement>("toggle");
const statusEl = $("status");
const errorEl = $("error");
const emptyEl = $("empty");

let theme: ThemeName = matchMedia("(prefers-color-scheme: dark)").matches
  ? "dark"
  : "light";
let running = false;
let started = false;
let returns: number[] = [];
let values: number[] = [];
let policy: number[] = [];

const worker = new Worker(new URL("./worker/worker.ts", import.meta.url), {
  type: "module",
});
const send = (c: Command) => worker.postMessage(c);

function css(name: string): string {
  return getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim();
}

function applyTheme(): void {
  document.documentElement.dataset.theme = theme;
  draw();
}

function drawGrid(): void {
  const ctx = gridCanvas.getContext("2d");
  if (!ctx) return;
  const { width: W, height: H } = spec;
  const cw = gridCanvas.width / W;
  const ch = gridCanvas.height / H;
  const lo = Math.min(0, ...values);
  const hi = Math.max(0, ...values);
  const walls = new Set(spec.walls.map(([x, y]) => y * W + x));
  const pits = new Set(spec.pits.map(([x, y]) => y * W + x));
  ctx.clearRect(0, 0, gridCanvas.width, gridCanvas.height);
  ctx.font = `${Math.round(cw * 0.4)}px system-ui`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const s = y * W + x;
      const px = x * cw;
      const py = y * ch;
      if (walls.has(s))
        ctx.fillStyle = theme === "dark" ? "#555d6e" : "#8b94a5";
      else ctx.fillStyle = valueColor(values[s] ?? 0, lo, hi, theme);
      ctx.fillRect(px + 1, py + 1, cw - 2, ch - 2);
      ctx.fillStyle = css("--fg");
      let label = "";
      if (x === spec.start[0] && y === spec.start[1]) label = "S";
      if (x === spec.goal[0] && y === spec.goal[1]) label = "G";
      if (pits.has(s)) label = "✕";
      if (label) ctx.fillText(label, px + cw / 2, py + ch * 0.2);
      const a = policy[s];
      const terminal = label === "G" || label === "✕";
      if (a !== undefined && !walls.has(s) && !terminal) {
        const d = ACTIONS[a];
        if (d) {
          const cx = px + cw / 2;
          const cy = py + ch / 2;
          const len = cw * 0.28;
          drawArrow(
            ctx,
            cx - d[0] * len,
            cy - d[1] * len,
            cx + d[0] * len,
            cy + d[1] * len,
          );
        }
      }
    }
  }
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): void {
  const ang = Math.atan2(y1 - y0, x1 - x0);
  ctx.strokeStyle = css("--fg");
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.lineTo(x1 - 8 * Math.cos(ang - 0.5), y1 - 8 * Math.sin(ang - 0.5));
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - 8 * Math.cos(ang + 0.5), y1 - 8 * Math.sin(ang + 0.5));
  ctx.stroke();
}

function drawCurve(): void {
  const ctx = curveCanvas.getContext("2d");
  if (!ctx) return;
  const { width: w, height: h } = curveCanvas;
  ctx.clearRect(0, 0, w, h);
  if (returns.length < 2) return;
  const ys = smooth(returns, Math.max(1, Math.min(20, returns.length >> 3)));
  const lo = Math.min(...ys);
  const hi = Math.max(...ys);
  const span = hi - lo || 1;
  const pad = 24;
  ctx.strokeStyle = css("--muted");
  ctx.lineWidth = 1;
  ctx.strokeRect(pad, pad / 2, w - pad * 1.5, h - pad * 1.5);
  ctx.fillStyle = css("--muted");
  ctx.font = "12px system-ui";
  ctx.textAlign = "left";
  ctx.fillText(hi.toFixed(2), 2, pad / 2 + 10);
  ctx.fillText(lo.toFixed(2), 2, h - pad);
  ctx.strokeStyle = css("--accent");
  ctx.lineWidth = 2;
  ctx.beginPath();
  ys.forEach((y, i) => {
    const px = pad + (i / (ys.length - 1)) * (w - pad * 1.5);
    const py = h - pad - ((y - lo) / span) * (h - pad * 2);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();
}

function draw(): void {
  drawGrid();
  drawCurve();
}

function render(): void {
  toggleBtn.textContent = running ? "Pause" : started ? "Resume" : "Train";
  emptyEl.hidden = started;
}

function toggle(): void {
  if (running) send({ type: "pause" });
  else if (started) send({ type: "resume" });
  else {
    started = true;
    send({
      type: "start",
      config: {
        algo: algoInput.value === "ppo" ? "ppo" : "dqn",
        env: "gridworld",
        seed: Number(seedInput.value) | 0,
        batch: SPEEDS[Number(speedInput.value)] ?? 5,
      },
    });
  }
}

function reset(): void {
  returns = [];
  values = [];
  policy = [];
  if (started) send({ type: "reset" });
  statusEl.textContent = "Reset.";
  render();
  draw();
}

function setSpeed(dir: 1 | -1): void {
  speedInput.value = String(stepSpeed(Number(speedInput.value), dir));
  onSpeed();
}

function onSpeed(): void {
  send({ type: "speed", batch: SPEEDS[Number(speedInput.value)] ?? 5 });
}

worker.onmessage = (ev: MessageEvent<Event>) => {
  const e = ev.data;
  if (e.type === "ready") statusEl.textContent = "Ready.";
  else if (e.type === "status") {
    running = e.running;
    render();
  } else if (e.type === "error") {
    errorEl.hidden = false;
    errorEl.textContent = `Error: ${e.message}`;
  } else {
    returns.push(...e.returns);
    values = e.values;
    policy = e.policy;
    const last = e.returns[e.returns.length - 1] ?? 0;
    statusEl.textContent = `Episode ${e.episode}, last return ${last.toFixed(2)}, ${
      e.epsilon !== null
        ? `epsilon ${e.epsilon.toFixed(2)}`
        : `entropy ${(e.entropy ?? 0).toFixed(2)}`
    }`;
    draw();
  }
};
worker.onerror = () => {
  errorEl.hidden = false;
  errorEl.textContent = "The training worker crashed. Reload the page.";
};

toggleBtn.addEventListener("click", toggle);
$("reset").addEventListener("click", reset);
$("theme").addEventListener("click", () => {
  theme = theme === "dark" ? "light" : "dark";
  applyTheme();
});
speedInput.addEventListener("input", onSpeed);
const freshRun = (): void => {
  // A new seed or algorithm requires a fresh run.
  started = false;
  running = false;
  send({ type: "pause" });
  reset();
};
seedInput.addEventListener("change", freshRun);
algoInput.addEventListener("change", freshRun);
window.addEventListener("keydown", (ev) => {
  const t = ev.target as HTMLElement;
  if (t.tagName === "INPUT" && t.id === "seed") return;
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const sc = shortcutFor(ev.key);
  if (!sc) return;
  ev.preventDefault();
  if (sc === "toggle") toggle();
  else if (sc === "reset") reset();
  else if (sc === "faster") setSpeed(1);
  else if (sc === "slower") setSpeed(-1);
  else {
    theme = theme === "dark" ? "light" : "dark";
    applyTheme();
  }
});

applyTheme();
render();
