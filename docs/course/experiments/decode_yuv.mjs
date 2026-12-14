// Use only the already-installed Gradio WASM decoder via Node, not the network.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { createRequire } from "node:module";
const [, , root, video, width, height] = process.argv;
globalThis.require = createRequire(import.meta.url);
globalThis.__dirname = root;
const js = path.resolve(root, "ffmpeg-core.js");
const { default: init } = await import(pathToFileURL(js).href);
const core = await init({ wasmBinary: fs.readFileSync(path.resolve(root, "ffmpeg-core.wasm")) });
const logs = [];
core.setLogger(({ message }) => { if (message) logs.push(message); });
core.FS.writeFile("in.mp4", fs.readFileSync(video));
const ret = core.exec("-v", "error", "-threads", "1", "-i", "in.mp4", "-map", "0:v:0",
  "-frames:v", "82", "-pix_fmt", "yuv420p", "-f", "rawvideo", "out.yuv");
if (ret !== 0) throw new Error("FFmpeg failed: " + ret + "\n" + logs.join("\n"));
const raw = core.FS.readFile("out.yuv");
if (raw.length !== 81 * Number(width) * Number(height) * 3 / 2) throw new Error("Unexpected raw sample count");
process.stdout.write(raw);
