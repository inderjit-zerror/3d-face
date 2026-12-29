// Step 1 of make.mjs: monocular depth estimation; stores the raw float result and a preview.
// usage: node depth.mjs <inputPng> <outDir> [model]
import { pipeline, RawImage, env } from '@huggingface/transformers';
import sharp from 'sharp';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
const [,, input, outDir, modelArg] = process.argv;
const model = modelArg || 'onnx-community/depth-anything-v2-small';
env.cacheDir = fileURLToPath(new URL('./.hf-cache/', import.meta.url)); // the model is downloaded here once
const { data, info } = await sharp(input).removeAlpha().raw().toBuffer({ resolveWithObject: true });
const image = new RawImage(new Uint8ClampedArray(data), info.width, info.height, 3);
const estimator = await pipeline('depth-estimation', model, { dtype: 'fp32' });
const out = await estimator(image);
const t = out.predicted_depth;
const dims = t.dims; const h = dims[dims.length - 2], w = dims[dims.length - 1];
const f = Float32Array.from(t.data);
let mn = Infinity, mx = -Infinity; for (const v of f) { if (v < mn) mn = v; if (v > mx) mx = v; }
console.log(JSON.stringify({ w, h, mn, mx, model }));
fs.writeFileSync(outDir + '/depth_raw.f32', Buffer.from(f.buffer));
fs.writeFileSync(outDir + '/depth_raw.json', JSON.stringify({ w, h, mn, mx }));
const u8 = new Uint8Array(w * h); for (let i = 0; i < f.length; i++) u8[i] = Math.round(255 * (f[i] - mn) / (mx - mn));
await sharp(u8, { raw: { width: w, height: h, channels: 1 } }).resize(info.width, info.height, { kernel: 'cubic' }).png().toFile(outDir + '/depth_preview.png');
