#!/usr/bin/env node
// render_code_frames.mjs - deterministic offline frame renderer for code-rendered shots.
//
// Drives headless Chrome over the DevTools protocol (CDP) with Node's built-in
// WebSocket/fetch (Node >= 22). No npm packages. The page must define
//   window.renderFrame(frame)   draw exactly frame `frame` (time = frame / fps)
// and may define
//   window.CUES                 filled by the renderer from --cues before rendering
//   window.RENDER               {width, height, fps, frames} filled by the renderer
// Never use requestAnimationFrame, Date.now() or Math.random() in a page: every
// frame must be a pure function of its index so renders are exact and repeatable.
//
//   node render_code_frames.mjs --page scene.html --cues cues.json --out frames_bg [--workers 4]
//        [--frames 0,46,240] [--range 0:67] [--width W --height H] [--chrome PATH] [--gpu]
//
// Output: lossless PNG frames <out>/f%04d.png plus <out>/render_stats.json.

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const USAGE = `usage: node render_code_frames.mjs --page PAGE.html --out DIR [options]
  --cues FILE        JSON passed to the page as window.CUES (fps, num_frames, width, height, events)
  --frames LIST      comma list of frame indices (test stills)
  --range A:B        inclusive frame range (also used internally by --workers)
  --workers N        parallel Chrome instances splitting the frame range (default 1)
  --width W --height H   output size (default: cues width/height, else 1920x1080)
  --chrome PATH      Chrome/Chromium binary (default: $CHROME_BIN or auto-detect)
  --gpu              use the machine GPU (Metal on macOS) instead of software SwiftShader
  --timeout MS       per-frame timeout (default 120000)`;

function parseArgs(argv) {
  const o = { workers: 1, gpu: false, timeout: 120000 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => { if (i + 1 >= argv.length) throw new Error("missing value for " + a); return argv[++i]; };
    if (a === "--page") o.page = next();
    else if (a === "--out") o.out = next();
    else if (a === "--cues") o.cues = next();
    else if (a === "--frames") o.frames = next().split(",").filter(s => s !== "").map(s => {
      const n = Number(s); if (!Number.isInteger(n) || n < 0) throw new Error("bad frame index " + s); return n; });
    else if (a === "--range") o.range = next();
    else if (a === "--workers") o.workers = Math.max(1, parseInt(next(), 10) || 1);
    else if (a === "--width") o.width = parseInt(next(), 10);
    else if (a === "--height") o.height = parseInt(next(), 10);
    else if (a === "--chrome") o.chrome = next();
    else if (a === "--gpu") o.gpu = true;
    else if (a === "--timeout") o.timeout = parseInt(next(), 10);
    else if (a === "-h" || a === "--help") { console.log(USAGE); process.exit(0); }
    else throw new Error("unknown argument " + a);
  }
  if (!o.page || !o.out) { console.error(USAGE); process.exit(2); }
  return o;
}

function findChrome(explicit) {
  const cands = [explicit, process.env.CHROME_BIN,
    "google-chrome-stable", "google-chrome", "chromium", "chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium"].filter(Boolean);
  for (const c of cands) {
    if (c.includes("/")) { if (fs.existsSync(c)) return c; continue; }
    for (const d of (process.env.PATH || "").split(path.delimiter)) {
      const p = path.join(d, c);
      try { fs.accessSync(p, fs.constants.X_OK); return p; } catch {}
    }
  }
  throw new Error("no Chrome/Chromium found; pass --chrome PATH or set CHROME_BIN");
}

const frameName = f => "f" + String(f).padStart(4, "0") + ".png";

async function renderList(o, cues, frames, width, height, label) {
  const chromeBin = findChrome(o.chrome);
  const port = 9300 + Math.floor(Math.random() * 20000);
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "code-render-"));
  const flags = [
    "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
    "--hide-scrollbars", "--force-device-scale-factor=1",
    "--no-first-run", "--no-default-browser-check", "--disable-extensions",
    `--window-size=${width},${height}`,
    "--remote-debugging-port=" + port,
    "--user-data-dir=" + userDataDir,
    "--allow-file-access-from-files",
  ];
  if (o.gpu) flags.push("--ignore-gpu-blocklist", "--enable-gpu-rasterization");
  else flags.push("--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader");
  const pageUrl = "file://" + path.resolve(o.page);
  const chrome = spawn(chromeBin, [...flags, pageUrl], { stdio: ["ignore", "ignore", "pipe"] });
  let chromeErr = "";
  chrome.stderr.on("data", d => { chromeErr += d; if (chromeErr.length > 20000) chromeErr = chromeErr.slice(-10000); });

  let ws;
  const errors = [];
  try {
    let wsUrl = null;
    for (let i = 0; i < 300 && !wsUrl; i++) {
      try {
        const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
        const page = list.find(t => t.type === "page" && t.url.startsWith("file://"));
        if (page?.webSocketDebuggerUrl) wsUrl = page.webSocketDebuggerUrl;
      } catch {}
      if (!wsUrl) await new Promise(r => setTimeout(r, 100));
    }
    if (!wsUrl) throw new Error("Chrome DevTools did not become ready\n" + chromeErr);
    ws = new WebSocket(wsUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });

    let msgId = 0;
    const pending = new Map();
    ws.onmessage = ev => {
      const data = JSON.parse(ev.data);
      if (data.id && pending.has(data.id)) {
        const { res, rej, timer } = pending.get(data.id);
        pending.delete(data.id); clearTimeout(timer);
        if (data.error) rej(new Error(JSON.stringify(data.error))); else res(data.result);
      } else if (data.method === "Runtime.exceptionThrown") {
        const d = data.params.exceptionDetails;
        errors.push(d.exception?.description || d.text);
      } else if (data.method === "Runtime.consoleAPICalled" && data.params.type === "error") {
        errors.push(data.params.args.map(a => a.value ?? a.description).join(" "));
      }
    };
    const send = (method, params = {}) => new Promise((res, rej) => {
      const id = ++msgId;
      const timer = setTimeout(() => { pending.delete(id); rej(new Error(method + " timed out")); }, o.timeout);
      pending.set(id, { res, rej, timer });
      ws.send(JSON.stringify({ id, method, params }));
    });
    const evaluate = async (expression) => {
      const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      if (r.exceptionDetails) {
        const d = r.exceptionDetails;
        throw new Error("page error: " + (d.exception?.description || d.text));
      }
      return r.result?.value;
    };

    await send("Runtime.enable");
    await send("Page.enable");
    await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });

    let ready = false;
    for (let i = 0; i < 100 && !ready; i++) {
      ready = (await evaluate("document.readyState === 'complete' && typeof window.renderFrame === 'function'")) === true;
      if (!ready) await new Promise(r => setTimeout(r, 100));
    }
    if (!ready) throw new Error("page never defined window.renderFrame(frame)" + (errors.length ? "\n" + errors.join("\n") : ""));

    const fps = cues?.fps ?? 30;
    const nframes = cues?.num_frames ?? cues?.frames ?? null;
    await evaluate(`(() => {
      window.RENDER = ${JSON.stringify({ width, height, fps, frames: nframes })};
      ${cues ? "window.CUES = " + JSON.stringify(cues) + ";" : ""}
      for (const c of document.querySelectorAll('canvas')) { c.style.width = ${width} + 'px'; c.style.height = ${height} + 'px'; }
      return true; })()`);

    const t0 = performance.now();
    const perFrame = [];
    for (let idx = 0; idx < frames.length; idx++) {
      const f = frames[idx];
      const tf = performance.now();
      await evaluate(`window.renderFrame(${f})`);
      if (errors.length) throw new Error(`page error on frame ${f}: ` + errors.join(" | "));
      const shot = await send("Page.captureScreenshot", {
        format: "png", fromSurface: true,
        clip: { x: 0, y: 0, width, height, scale: 1 },
      });
      const buf = Buffer.from(shot.data, "base64");
      const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
      if (w !== width || h !== height) throw new Error(`frame ${f}: got ${w}x${h}, expected ${width}x${height}`);
      fs.writeFileSync(path.join(o.out, frameName(f)), buf);
      perFrame.push(performance.now() - tf);
      if ((idx + 1) % 30 === 0 || idx === frames.length - 1) {
        const el = (performance.now() - t0) / 1000;
        console.log(`[${label}] ${idx + 1}/${frames.length} (frame ${f}) ${el.toFixed(1)}s, ${(el * 1000 / (idx + 1)).toFixed(0)} ms/frame`);
      }
    }
    return { frames: frames.length, total_s: (performance.now() - t0) / 1000, per_frame_ms: perFrame };
  } finally {
    if (ws) try { ws.close(); } catch {}
    chrome.kill("SIGKILL");
    await new Promise(r => setTimeout(r, 150));
    fs.rmSync(userDataDir, { recursive: true, force: true });
  }
}

async function main() {
  const o = parseArgs(process.argv.slice(2));
  const cues = o.cues ? JSON.parse(fs.readFileSync(o.cues, "utf8")) : null;
  const width = o.width ?? cues?.width ?? 1920;
  const height = o.height ?? cues?.height ?? 1080;
  fs.mkdirSync(o.out, { recursive: true });

  let frames;
  if (o.frames) frames = o.frames;
  else if (o.range) {
    const m = /^(\d+):(\d+)$/.exec(o.range);
    if (!m) throw new Error("--range must be A:B");
    const a = +m[1], b = +m[2];
    frames = Array.from({ length: b - a + 1 }, (_, i) => a + i);
  } else {
    const n = cues?.num_frames ?? cues?.frames;
    if (!n) throw new Error("give --frames, --range, or a cues file with num_frames");
    frames = Array.from({ length: n }, (_, i) => i);
  }

  const wall0 = performance.now();
  let stats;
  if (o.workers > 1 && frames.length > 1) {
    const workers = Math.min(o.workers, frames.length);
    const chunk = Math.ceil(frames.length / workers);
    const jobs = [];
    for (let w = 0; w < workers; w++) {
      const part = frames.slice(w * chunk, (w + 1) * chunk);
      if (!part.length) continue;
      const args = [process.argv[1], "--page", o.page, "--out", o.out, "--frames", part.join(","),
        "--width", String(width), "--height", String(height), "--timeout", String(o.timeout)];
      if (o.cues) args.push("--cues", o.cues);
      if (o.chrome) args.push("--chrome", o.chrome);
      if (o.gpu) args.push("--gpu");
      jobs.push(new Promise((res, rej) => {
        const p = spawn(process.execPath, args, { stdio: "inherit" });
        p.on("exit", code => code === 0 ? res() : rej(new Error(`worker ${w} exited with ${code}`)));
      }));
    }
    await Promise.all(jobs);
    const wall = (performance.now() - wall0) / 1000;
    stats = { frames: frames.length, workers, width, height, gpu: o.gpu,
      wall_total_s: +wall.toFixed(2), effective_ms_per_frame: +(wall * 1000 / frames.length).toFixed(1) };
  } else {
    const r = await renderList(o, cues, frames, width, height, o.range ? "range " + o.range : "render");
    const wall = (performance.now() - wall0) / 1000;
    const sorted = [...r.per_frame_ms].sort((a, b) => a - b);
    stats = { frames: frames.length, workers: 1, width, height, gpu: o.gpu,
      wall_total_s: +wall.toFixed(2),
      render_ms_per_frame_median: +(sorted[Math.floor(sorted.length / 2)] ?? 0).toFixed(1),
      effective_ms_per_frame: +(wall * 1000 / frames.length).toFixed(1) };
  }
  const missing = frames.filter(f => !fs.existsSync(path.join(o.out, frameName(f))));
  if (missing.length) throw new Error("missing output frames: " + missing.join(","));
  if (!o.range || o.workers > 1) fs.writeFileSync(path.join(o.out, "render_stats.json"), JSON.stringify(stats, null, 2) + "\n");
  if (o.workers > 1 || !o.range) console.log("DONE " + JSON.stringify(stats));
}

main().catch(e => { console.error("render_code_frames: " + (e?.stack || e)); process.exit(1); });
