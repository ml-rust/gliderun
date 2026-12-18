// Renders the README hero from index.html.
//   node render.mjs              -> ../gliderun-hero.mp4 and ../gliderun-hero.png (poster)
//   node render.mjs --still 11.8 -> ../stills/t11.8.png
//   node render.mjs --visuals    -> ../<panel>.png for each [data-panel] in visuals.html
// Serves the repo root over local HTTP so the scene can load apps/desktop/ui assets.
import { createServer } from "node:http";
import { readFile, mkdir } from "node:fs/promises";
import { spawn } from "node:child_process";
import { extname, join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "../../..");
const OUT = resolve(HERE, "..");
const FPS = 30;
const DURATION = 17;
const POSTER_T = 12.0;
const SCALE = 1.5; // 1280x720 stage -> 1920x1080
const CHROME = process.env.CHROME || "/usr/bin/google-chrome";

const TYPES = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".png": "image/png" };

function serve() {
  const server = createServer(async (req, res) => {
    const path = resolve(join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname)));
    if (!path.startsWith(ROOT)) { res.writeHead(403).end(); return; }
    try {
      const body = await readFile(path);
      res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream" }).end(body);
    } catch { res.writeHead(404).end(); }
  });
  return new Promise((ok) => server.listen(0, "127.0.0.1", () => ok(server)));
}

function ffmpeg(args) {
  const p = spawn("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", ...args], { stdio: ["pipe", "inherit", "inherit"] });
  const done = new Promise((ok, fail) => p.on("close", (c) => (c === 0 ? ok() : fail(new Error(`ffmpeg exited ${c}`)))));
  return { stdin: p.stdin, done };
}

const args = process.argv.slice(2);
const stillAt = args.includes("--still") ? args.slice(args.indexOf("--still") + 1).map(Number) : null;
const visuals = args.includes("--visuals");

const server = await serve();
const browser = await chromium.launch({ executablePath: CHROME, args: ["--font-render-hinting=none", "--hide-scrollbars"] });
const page = visuals
  ? await browser.newPage({ viewport: { width: 1040, height: 900 }, deviceScaleFactor: 2 })
  : await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: SCALE });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("requestfailed", (r) => errors.push(`request failed: ${r.url()}`));
page.on("response", (r) => { if (r.status() >= 400) errors.push(`HTTP ${r.status()}: ${r.url()}`); });
await page.goto(`http://127.0.0.1:${server.address().port}/docs/hero/src/${visuals ? "visuals" : "index"}.html`);
page.setDefaultTimeout(30000);
try {
  await page.waitForFunction(() => window.ready, null, { timeout: 30000 });
  await page.evaluate(() => Promise.race([window.ready, new Promise((_, no) => setTimeout(() => no(new Error("scene not ready after 30 s")), 30000))]));
} catch (e) {
  console.error(`scene load error: ${e.message}\n${errors.join("\n")}`);
  await browser.close(); server.close(); process.exit(1);
}
if (errors.length) { console.error(errors.join("\n")); process.exitCode = 1; }

async function frame(t) {
  await page.evaluate((v) => window.seek(v), t);
  return page.screenshot({ type: "png" });
}

if (visuals) {
  for (const panel of await page.locator("[data-panel]").all()) {
    const file = join(OUT, `${await panel.getAttribute("data-panel")}.png`);
    await panel.screenshot({ path: file, omitBackground: true });
    console.log(file);
  }
} else if (stillAt) {
  await mkdir(join(OUT, "stills"), { recursive: true });
  for (const t of stillAt) {
    const file = join(OUT, "stills", `t${t}.png`);
    await (await import("node:fs/promises")).writeFile(file, await frame(t));
    console.log(file);
  }
} else {
  const mp4 = join(OUT, "gliderun-hero.mp4");
  const enc = ffmpeg([
    "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "png", "-i", "-",
    "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-tune", "animation",
    "-movflags", "+faststart", mp4,
  ]);
  const total = FPS * DURATION;
  for (let i = 0; i < total; i++) {
    const buf = await frame(i / FPS);
    if (!enc.stdin.write(buf)) await new Promise((ok) => enc.stdin.once("drain", ok));
    if (i % FPS === 0) process.stdout.write(`\rframe ${i}/${total}`);
  }
  enc.stdin.end();
  await enc.done;
  const poster = ffmpeg(["-f", "png_pipe", "-i", "-", "-frames:v", "1", join(OUT, "gliderun-hero.png")]);
  poster.stdin.end(await frame(POSTER_T));
  await poster.done;
  console.log(`\n${mp4}\n${join(OUT, "gliderun-hero.png")}`);
}

await browser.close();
server.close();
