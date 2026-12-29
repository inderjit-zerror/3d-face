// Step 2 of make.mjs: photo + monocular depth -> the textures in public/face and faceData.js.
// usage: node build.mjs <face.png> <depthDir> <outDir> <debugDir>
import sharp from 'sharp';
import fs from 'node:fs';
import { EYES, FAR_EYE_OUTLINE, DEFOCUS_ZONE, smoothPath } from './eyes.mjs';

const [,, srcPng, depthDir, outDir, dbgDir] = process.argv;
const CFG = {
  zScale: +(process.env.ZSCALE || 0.62),     // relief depth (in units of image height) for the full disparity range
  detail: +(process.env.DETAIL || 5.0),      // strength of luminance-derived micro relief (px of height per unit luma)
  dMin: 0.9,
};
fs.mkdirSync(outDir, { recursive: true }); fs.mkdirSync(dbgDir, { recursive: true });

// ---------- helpers ----------
function gaussKernel(sigma) { const r = Math.max(1, Math.ceil(sigma * 3)); const k = new Float32Array(2 * r + 1); let s = 0; for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-i * i / (2 * sigma * sigma)); s += k[i + r]; } for (let i = 0; i < k.length; i++) k[i] /= s; return { k, r }; }
function blur(src, w, h, sigma) {
  if (sigma <= 0) return Float32Array.from(src);
  const { k, r } = gaussKernel(sigma); const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let a = 0; for (let i = -r; i <= r; i++) { const xx = Math.min(w - 1, Math.max(0, x + i)); a += src[y * w + xx] * k[i + r]; } tmp[y * w + x] = a; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let a = 0; for (let i = -r; i <= r; i++) { const yy = Math.min(h - 1, Math.max(0, y + i)); a += tmp[yy * w + x] * k[i + r]; } out[y * w + x] = a; }
  return out;
}
function morph(src, w, h, r, isMin) { // circular-ish min/max filter by repeated 3x3 passes
  let a = Float32Array.from(src);
  for (let p = 0; p < r; p++) { const b = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = a[y * w + x];
      const nb = p % 2 === 0 ? [[1,0],[-1,0],[0,1],[0,-1]] : [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,-1],[1,-1],[-1,1]];
      for (const [dx, dy] of nb) { const xx = Math.min(w - 1, Math.max(0, x + dx)), yy = Math.min(h - 1, Math.max(0, y + dy)); const n = a[yy * w + xx]; v = isMin ? Math.min(v, n) : Math.max(v, n); }
      b[y * w + x] = v; } a = b; }
  return a;
}
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const minmod = (a, b) => (a * b <= 0 ? 0 : (Math.abs(a) < Math.abs(b) ? a : b));
const toLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const toSrgb = (c) => (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);
async function rasterSVG(svgBody, w, h, ss = 4) { // returns Float32 mask 0..1 (antialiased)
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w * ss}" height="${h * ss}" viewBox="0 0 ${w} ${h}"><rect width="${w}" height="${h}" fill="black"/>${svgBody}</svg>`;
  const { data } = await sharp(Buffer.from(svg)).resize(w, h, { kernel: 'cubic' }).greyscale().raw().toBuffer({ resolveWithObject: true });
  const out = new Float32Array(w * h); for (let i = 0; i < out.length; i++) out[i] = data[i] / 255; return out;
}
const savePng = (arr, w, h, ch, file) => sharp(Buffer.from(arr.buffer, arr.byteOffset, arr.length), { raw: { width: w, height: h, channels: ch } }).png({ compressionLevel: 9 }).toFile(file);
const toU8 = (f, scale = 255) => { const o = new Uint8Array(f.length); for (let i = 0; i < f.length; i++) o[i] = Math.round(clamp(f[i]) * scale); return o; };

// ---------- inputs ----------
const { data: rgb8, info } = await sharp(srcPng).removeAlpha().raw().toBuffer({ resolveWithObject: true });
const W = info.width, H = info.height, N = W * H;
const dmeta = JSON.parse(fs.readFileSync(depthDir + '/depth_raw.json'));
if (dmeta.w !== W || dmeta.h !== H) throw new Error('depth size mismatch');
const dbuf = fs.readFileSync(depthDir + '/depth_raw.f32');
const D = new Float32Array(dbuf.buffer, dbuf.byteOffset, N);
const R = new Float32Array(N), G = new Float32Array(N), B = new Float32Array(N), lum = new Float32Array(N);
for (let i = 0; i < N; i++) { R[i] = rgb8[i * 3] / 255; G[i] = rgb8[i * 3 + 1] / 255; B[i] = rgb8[i * 3 + 2] / 255; lum[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i]; }

// ---------- eye geometry ----------
const eyeOpen = [], eyeSoft = new Float32Array(N), eyeSDF = new Float32Array(N).fill(-99);
for (const e of EYES) eyeOpen.push(await rasterSVG(`<path d="${smoothPath(e.open)}" fill="white"/>`, W, H, 8));
{ // signed distance (px) to the union of the eye openings, brute force inside padded bboxes
  const inside = new Float32Array(N); for (const m of eyeOpen) for (let i = 0; i < N; i++) inside[i] = Math.max(inside[i], m[i]);
  for (let i = 0; i < N; i++) eyeSoft[i] = inside[i];
  const PAD = 18; const edge = [];
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const a = inside[y * W + x] > 0.5; if (a !== (inside[y * W + x + 1] > 0.5)) { const t = (0.5 - inside[y * W + x]) / (inside[y * W + x + 1] - inside[y * W + x]); edge.push([x + t, y]); } if (a !== (inside[(y + 1) * W + x] > 0.5)) { const t = (0.5 - inside[y * W + x]) / (inside[(y + 1) * W + x] - inside[y * W + x]); edge.push([x, y + t]); } }
  for (const e of EYES) { const xs = e.open.map(p => p[0]), ys = e.open.map(p => p[1]);
    const x0 = Math.floor(Math.min(...xs) - PAD), x1 = Math.ceil(Math.max(...xs) + PAD), y0 = Math.floor(Math.min(...ys) - PAD), y1 = Math.ceil(Math.max(...ys) + PAD);
    for (let y = Math.max(0, y0); y <= Math.min(H - 1, y1); y++) for (let x = Math.max(0, x0); x <= Math.min(W - 1, x1); x++) { let best = 1e9; for (const [ex, ey] of edge) { const d = (ex - x) * (ex - x) + (ey - y) * (ey - y); if (d < best) best = d; } const d = Math.sqrt(best); eyeSDF[y * W + x] = inside[y * W + x] > 0.5 ? d : -d; } }
}
const SDF_RANGE = 12; // px mapped to +-0.5

// ---------- foreground mask ----------
const fgBin = new Float32Array(N); for (let i = 0; i < N; i++) fgBin[i] = D[i] > 0.9 ? 1 : 0;
const bgBin = new Float32Array(N); for (let i = 0; i < N; i++) bgBin[i] = 1 - fgBin[i];
// The silhouette of the depth map runs wide where blurred lashes cross the backdrop, which leaves
// slivers of white backdrop on the face. Whatever is backdrop-white and connected to the
// background belongs to it as well - except the eyeballs, which are just as white.
const eyeGuard = morph(eyeSoft, W, H, 2, false);
{ const backdrop = (i) => Math.min(R[i], G[i], B[i]) > 0.80 && Math.max(R[i], G[i], B[i]) - Math.min(R[i], G[i], B[i]) < 0.09 && eyeGuard[i] < 0.5;
  const st = []; for (let i = 0; i < N; i++) if (bgBin[i] > 0.5) st.push(i);
  let grown = 0;
  while (st.length) { const i = st.pop(); const x = i % W, y = (i / W) | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y > 0 ? i - W : -1, y < H - 1 ? i + W : -1]) { if (j < 0 || bgBin[j] > 0.5 || !backdrop(j)) continue; bgBin[j] = 1; fgBin[j] = 0; grown++; st.push(j); } }
  console.log('matte: backdrop pixels reclaimed', grown); }
const nearBg = morph(bgBin, W, H, 7, false);
for (let i = 0; i < N; i++) nearBg[i] *= 1 - eyeGuard[i];   // the whites of the eyes stay
// ---------- matte: lift her off the white backdrop ----------
// Every pixel of the photo is c = a*F + (1-a)*B: her colour F, the backdrop B, and how much of
// the pixel she covers. In the app she stands in front of black, so a and F are needed apart:
// a becomes the alpha of the albedo, and F replaces the photo's colour along her outline, which
// leaves no trace of the white. Everything here is done in linear light, as lenses mix it.
const lin = [R, G, B].map((ch) => Float32Array.from(ch, toLin));
function carry(src, knownMask, sigmas, base, soften = 0) { // a field carried outwards from where it is known, nearest values first
  const out = Float32Array.from(src), have = Float32Array.from(knownMask);
  for (const sg of sigmas) { const num = new Float32Array(N); for (let i = 0; i < N; i++) num[i] = out[i] * have[i]; const a = blur(num, W, H, sg), b = blur(have, W, H, sg);
    for (let i = 0; i < N; i++) if (have[i] < 0.5 && b[i] > 0.06) { out[i] = a[i] / b[i]; } for (let i = 0; i < N; i++) if (b[i] > 0.06) have[i] = 1; }
  for (let i = 0; i < N; i++) if (have[i] < 0.5) out[i] = base;
  if (soften > 0) { const sm = blur(out, W, H, soften); for (let i = 0; i < N; i++) if (knownMask[i] < 0.5) out[i] = sm[i]; } // no seams between the rings it was filled in
  return out;
}
function flood(seed, pass) { // everything that hangs together with the seeds through pixels that pass
  const out = new Uint8Array(N), st = [];
  for (let i = 0; i < N; i++) if (seed(i)) { out[i] = 1; st.push(i); }
  while (st.length) { const i = st.pop(); const x = i % W, y = (i / W) | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y > 0 ? i - W : -1, y < H - 1 ? i + W : -1]) if (j >= 0 && !out[j] && pass(j)) { out[j] = 1; st.push(j); } }
  return out;
}
// Pixels that show the backdrop and nothing else. In front of black even a twentieth of her is
// visible, so the test is strict: first whatever is roughly the white of the wall, then, against
// the colour the wall has right there, only what is within a few levels of it.
let wall;
{ const seen = [[], [], []];
  for (let i = 0; i < N; i += 5) if (D[i] < 0.3 && Math.min(R[i], G[i], B[i]) > 0.85) { seen[0].push(R[i]); seen[1].push(G[i]); seen[2].push(B[i]); }
  const white = seen.map((a) => a.sort((p, q) => p - q)[a.length >> 1]);
  const rough = (i) => Math.abs(R[i] - white[0]) < 0.045 && Math.abs(G[i] - white[1]) < 0.045 && Math.abs(B[i] - white[2]) < 0.045 && Math.max(R[i], G[i], B[i]) - Math.min(R[i], G[i], B[i]) < 0.03;
  const wall0 = flood((i) => D[i] < 0.3 && rough(i), rough);
  const core = morph(Float32Array.from(wall0), W, H, 4, true);
  const local = [R, G, B].map((ch, c) => carry(ch, core, [2, 5, 12, 30, 80], white[c]));
  const strict = (i) => Math.abs(R[i] - local[0][i]) < 0.018 && Math.abs(G[i] - local[1][i]) < 0.018 && Math.abs(B[i] - local[2][i]) < 0.018;
  const rim = (i) => { const x = i % W, y = (i / W) | 0; return x === 0 || y === 0 || x === W - 1 || y === H - 1; }; // the outermost pixels of a photo are often a little off
  wall = flood((i) => core[i] > 0.5 && strict(i), (i) => wall0[i] === 1 && (strict(i) || rim(i))); }
// distance (px) to the backdrop
const wallDist = new Float32Array(N).fill(1e6);
{ for (let i = 0; i < N; i++) if (wall[i]) wallDist[i] = 0;
  const relax = (i, j, w) => { if (wallDist[j] + w < wallDist[i]) wallDist[i] = wallDist[j] + w; };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; if (x > 0) relax(i, i - 1, 1); if (y > 0) { relax(i, i - W, 1); if (x > 0) relax(i, i - W - 1, 1.4142); if (x < W - 1) relax(i, i - W + 1, 1.4142); } }
  for (let y = H - 1; y >= 0; y--) for (let x = W - 1; x >= 0; x--) { const i = y * W + x; if (x < W - 1) relax(i, i + 1, 1); if (y < H - 1) { relax(i, i + W, 1); if (x < W - 1) relax(i, i + W + 1, 1.4142); if (x > 0) relax(i, i + W - 1, 1.4142); } } }
// Which pixels may be a mix. Her outline is a few px soft all around (BAND); the strap and the
// shoulder are far out of focus (DEFOCUS_ZONE); at the far eye blurred lashes hang over the
// backdrop and hide the outline, so there it is the one measured by hand.
const BAND = 15, BAND_DEFOCUS = 38, OUTLINE_IN = 6;
const outlineX = (y) => { const P = FAR_EYE_OUTLINE; if (y < P[0][1] || y > P[P.length - 1][1]) return null; let k = 0; while (k < P.length - 2 && P[k + 1][1] < y) k++; const t = (y - P[k][1]) / (P[k + 1][1] - P[k][1]); return P[k][0] + (P[k + 1][0] - P[k][0]) * t; };
const inPoly = (poly, x, y) => { let c = false; for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) { const [xa, ya] = poly[a], [xb, yb] = poly[b]; if ((ya > y) !== (yb > y) && x < ((xb - xa) * (y - ya)) / (yb - ya) + xa) c = !c; } return c; };
const SURE = 0, EDGE = 1, LASH = 2, BLUR = 3;
const kind = new Uint8Array(N), past = new Float32Array(N); // past: px beyond the hand-measured outline
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; if (wall[i]) continue;
  const ox = x > 400 ? outlineX(y) : null;
  if (ox !== null) { past[i] = x - ox; kind[i] = x > ox - OUTLINE_IN ? LASH : SURE; }
  else if (inPoly(DEFOCUS_ZONE, x, y)) kind[i] = wallDist[i] <= BAND_DEFOCUS ? BLUR : SURE;
  else kind[i] = wallDist[i] <= BAND ? EDGE : SURE; }
const sure = new Float32Array(N); for (let i = 0; i < N; i++) sure[i] = !wall[i] && kind[i] === SURE ? 1 : 0;
const wallF = Float32Array.from(wall);
// her colour and the backdrop's, carried into the band from where each is certain
const Bx = lin.map((ch) => carry(ch, wallF, [2, 5, 12, 30, 80], 0.9));
// A pixel of the band can hold three things at once: backdrop, skin, and something dark in
// front of either - lashes, the tail of the brow, the strap. So her colour is looked for as a
// mix of the skin and of the dark found further in, each carried out from its own kind of pixel.
const DARK = 0.004, DIM = 0.04; // linear light: as good as black; below this a pixel counts as lash or strap
const skinIn = new Float32Array(N), darkIn = new Float32Array(N); const skinAll = [[], [], []];
for (let i = 0; i < N; i++) if (sure[i]) { if (0.2126 * lin[0][i] + 0.7152 * lin[1][i] + 0.0722 * lin[2][i] > DIM) { skinIn[i] = 1; if (i % 7 === 0) for (let c = 0; c < 3; c++) skinAll[c].push(lin[c][i]); } else darkIn[i] = 1; }
const skinMid = skinAll.map((a) => a.sort((p, q) => p - q)[a.length >> 1]);
const Sx = lin.map((ch, c) => carry(ch, skinIn, [1.2, 2.5, 5, 10, 20, 40, 80], skinMid[c], 2));
const Kx = lin.map((ch) => carry(ch, darkIn, [1.5, 3, 6, 12, 24], DARK, 2));
const partS = new Float32Array(N), partK = new Float32Array(N); // how much of each pixel is skin, how much is dark
for (let i = 0; i < N; i++) { if (wall[i]) continue; if (kind[i] === SURE) { partS[i] = skinIn[i]; partK[i] = darkIn[i]; continue; }
  // c - B = u (skin - B) + v (dark - B), neither part negative
  let ss = 0, sk = 0, kk = 0, ds = 0, dk = 0;
  for (let c = 0; c < 3; c++) { const b = Bx[c][i], sv = Sx[c][i] - b, kv = Kx[c][i] - b, d = lin[c][i] - b; ss += sv * sv; sk += sv * kv; kk += kv * kv; ds += d * sv; dk += d * kv; }
  const det = ss * kk - sk * sk; let u = 0, v = 0;
  if (det > 1e-7) { u = (ds * kk - dk * sk) / det; v = (dk * ss - ds * sk) / det; } else v = dk / kk;
  if (u < 0) { u = 0; v = dk / kk; } else if (v < 0) { v = 0; u = ds / ss; }
  u = Math.max(u, 0); v = Math.max(v, 0);
  if (kind[i] === LASH) u *= 1 - sstep(1, 7, past[i]); // beyond her outline there are only lashes
  partS[i] = u; partK[i] = v; }
// Pixel by pixel the two parts are hard to tell apart wherever the skin is nearly as grey as
// the dark (the tail of the brow): what is taken for one in a pixel is taken for the other in
// the next, and in front of black that shows as a ragged edge. So how much of her is dark is
// read off the neighbourhood; with that settled, how much of a pixel she covers is one number
// with one answer. Strap and shoulder are out of focus: nothing there is sharper than a few px.
const darkShare = new Float32Array(N);
{ const tot = Float32Array.from(partS, (u, i) => u + partK[i]);
  const k2 = blur(partK, W, H, 2), t2 = blur(tot, W, H, 2), k5 = blur(partK, W, H, 4.5), t5 = blur(tot, W, H, 4.5);
  for (let i = 0; i < N; i++) darkShare[i] = kind[i] === BLUR ? clamp(k5[i] / (t5[i] + 1e-4)) : clamp(k2[i] / (t2[i] + 1e-4)); }
const alphaRaw = new Float32Array(N), skinPart = new Float32Array(N).fill(1);
for (let i = 0; i < N; i++) { if (wall[i]) continue; if (kind[i] === SURE) { alphaRaw[i] = 1; continue; }
  const d = darkShare[i]; let de = 0, ee = 0;
  for (let c = 0; c < 3; c++) { const b = Bx[c][i], e = b - (Sx[c][i] + (Kx[c][i] - Sx[c][i]) * d); de += (b - lin[c][i]) * e; ee += e * e; }
  alphaRaw[i] = ee > 1e-6 ? clamp(de / ee) : 0; skinPart[i] = 1 - d; }
{ const soft = blur(alphaRaw, W, H, 2.2); for (let i = 0; i < N; i++) if (kind[i] === BLUR) alphaRaw[i] = soft[i]; }
// A bead of sweat near her outline is as white as the backdrop and would read as a hole. She
// has none: on the way out to the backdrop coverage may fall, but not dip and rise again. Only
// real dips are filled; the small ones are the noise of the photo, and filling them would
// leave terraces.
const cover = new Float32Array(N);
{ const LV = 1024, lvl = new Int32Array(N), done = new Uint8Array(N), bucket = Array.from({ length: LV + 1 }, () => []);
  for (let i = 0; i < N; i++) { lvl[i] = Math.round(clamp(alphaRaw[i]) * LV); if (wall[i]) { done[i] = 1; bucket[0].push(i); } }
  for (let l = 0; l <= LV; l++) { const q = bucket[l]; while (q.length) { const i = q.pop(); cover[i] = l / LV; const x = i % W, y = (i / W) | 0;
    for (const j of [x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y > 0 ? i - W : -1, y < H - 1 ? i + W : -1]) { if (j < 0 || done[j]) continue; done[j] = 1; const lj = Math.max(l, lvl[j]); if (lj === l) q.push(j); else bucket[lj].push(j); } } }
  for (let i = 0; i < N; i++) { if (!done[i]) cover[i] = 1; const a = clamp(alphaRaw[i]); cover[i] = a + (cover[i] - a) * sstep(0.15, 0.4, cover[i] - a); } }
// Her colour: the photo with the backdrop taken out of it. Where too little of her is left to
// tell, or where she is dark and what would be left is the noise of the photo, the mix found above.
const Fx = lin.map((ch) => carry(ch, sure, [1.2, 2.5, 5, 10, 20, 40], 0)); // beyond her outline: only ever seen through texture filtering
for (let i = 0; i < N; i++) {
  if (wall[i]) { for (let c = 0; c < 3; c++) lin[c][i] = Fx[c][i]; continue; }
  if (kind[i] === SURE) continue;
  const a = cover[i], sp = skinPart[i], w = sstep(0.85, 0.98, a) + (sstep(0.35, 0.75, a) - sstep(0.85, 0.98, a)) * sp;
  for (let c = 0; c < 3; c++) { const b = Bx[c][i], px = lin[c][i], model = Sx[c][i] * sp + Kx[c][i] * (1 - sp);
    const unmixed = Math.min(Math.max(b - (b - px) / Math.max(a, 0.05), Math.min(px, model)), Math.max(px, model)); // never further from the photo than the mix
    lin[c][i] = model + (unmixed - model) * w; } }
for (let i = 0; i < N; i++) { R[i] = toSrgb(lin[0][i]); G[i] = toSrgb(lin[1][i]); B[i] = toSrgb(lin[2][i]); lum[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i]; }
// The photo was taken in a white room, whose light wraps around her and keeps her outline
// bright. Lit from the front in the dark, a face falls off towards its outline, and a screen
// shows a linear ramp in front of black as a plateau with a hard end. So the outer part of the
// ramp is squared: on screen her edge then fades evenly, over the same width as in the photo.
const alpha = Float32Array.from(cover, (a) => a * (a + (1 - a) * sstep(0.6, 0.95, a)));
const fg = alpha;
{ let band = 0; for (let i = 0; i < N; i++) if (!wall[i] && kind[i] !== SURE) band++; console.log('matte: backdrop px', wall.reduce((a, v) => a + v, 0), 'band px', band); }
const fgEroded = morph(fgBin, W, H, 3, true);
const edgeDist = blur(fg, W, H, 6);

// ---------- relief depth ----------
const dn = new Float32Array(N); for (let i = 0; i < N; i++) dn[i] = clamp((D[i] - CFG.dMin) / (dmeta.mx - CFG.dMin));
const localMax = morph(D, W, H, 6, false);
const knownRaw = new Float32Array(N); for (let i = 0; i < N; i++) knownRaw[i] = (fgBin[i] > 0.5 && !(nearBg[i] > 0.5 && D[i] < 0.86 * localMax[i])) ? 1 : 0;
const known = morph(knownRaw, W, H, 1, true);
// grow a field outwards from where it is known, nearest values first, so it stays continuous at the seam
function extend(src, knownMask, sigmas, base) {
  const out = Float32Array.from(src), have = Float32Array.from(knownMask);
  for (const sg of sigmas) { const num = new Float32Array(N); for (let i = 0; i < N; i++) num[i] = out[i] * have[i]; const a = blur(num, W, H, sg), b = blur(have, W, H, sg);
    for (let i = 0; i < N; i++) if (have[i] < 0.5 && b[i] > 0.06) { out[i] = a[i] / b[i]; } for (let i = 0; i < N; i++) if (b[i] > 0.06) have[i] = 1; }
  for (let i = 0; i < N; i++) if (have[i] < 0.5) out[i] = base;
  return out;
}
let relief = extend(dn, known, [1.6, 3, 6, 12, 28, 60], 0.35);
{ const sm = blur(relief, W, H, 2.0); for (let i = 0; i < N; i++) if (known[i] < 0.5) relief[i] = sm[i]; }
relief = blur(relief, W, H, 1.1);

// ---------- eyeball "blanking": replace the photographed iris with sclera so the shader can draw a movable one ----------
const Ro = Float32Array.from(R), Go = Float32Array.from(G), Bo = Float32Array.from(B);
EYES.forEach((e, ei) => {
  const m = eyeOpen[ei]; const { cx, cy, rx, ry } = e.iris; const grow = 1.16;
  const hole = (x, y) => m[y * W + x] > 0.02 && ((x - cx) / (rx * grow)) ** 2 + ((y - cy) / (ry * grow)) ** 2 < 1;
  const ok = (x, y) => x >= 0 && x < W && m[y * W + x] > 0.75 && !hole(x, y) && eyeSDF[y * W + x] > 1.5;
  const rows = [];
  for (let y = Math.floor(cy - ry * grow) - 1; y <= Math.ceil(cy + ry * grow) + 1; y++) {
    let xa = -1, xb = -1; for (let x = 0; x < W; x++) if (hole(x, y)) { if (xa < 0) xa = x; xb = x; }
    if (xa < 0) continue;
    const sample = (dir, from) => { let n = 0, c = [0, 0, 0]; for (let s = 1; s <= 7 && n < 4; s++) { const x = from + dir * s; if (ok(x, y)) { c[0] += Ro[y * W + x]; c[1] += Go[y * W + x]; c[2] += Bo[y * W + x]; n++; } } return n ? c.map(v => v / n) : null; };
    rows.push({ y, xa, xb, l: sample(-1, xa), r: sample(1, xb) });
  }
  // prefer the larger white side; propagate vertically when a row has no sample on one side
  const fillSide = (key) => { let last = null; for (const r of rows) { if (r[key]) last = r[key]; else if (last) r[key] = last; } last = null; for (let i = rows.length - 1; i >= 0; i--) { const r = rows[i]; if (r[key]) last = r[key]; else if (last) r[key] = last; } };
  fillSide('l'); fillSide('r');
  for (const r of rows) { const l = r.l || r.r, rr = r.r || r.l; if (!l) continue;
    for (let x = r.xa; x <= r.xb; x++) { if (!hole(x, r.y)) continue; const t = r.xb === r.xa ? 0.5 : (x - r.xa) / (r.xb - r.xa); const tt = t * t * (3 - 2 * t); const i = r.y * W + x;
      R[i] = l[0] + (rr[0] - l[0]) * tt; G[i] = l[1] + (rr[1] - l[1]) * tt; B[i] = l[2] + (rr[2] - l[2]) * tt; } }
  // soften the patch and blend it in with the opening mask so lids/lashes are untouched
  const x0 = Math.floor(cx - rx * 1.6), x1 = Math.ceil(cx + rx * 1.6), y0 = Math.floor(cy - ry * 1.5), y1 = Math.ceil(cy + ry * 1.5), bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  for (const [ch, orig] of [[R, Ro], [G, Go], [B, Bo]]) { const sub = new Float32Array(bw * bh); for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) sub[y * bw + x] = ch[(y + y0) * W + x + x0]; const sb = blur(sub, bw, bh, 1.6);
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) { const X = x + x0, Y = y + y0, i = Y * W + X; const inHole = ((X - cx) / (rx * grow)) ** 2 + ((Y - cy) / (ry * grow)) ** 2; const a = sstep(1.25, 0.9, inHole) * sstep(0.0, 2.0, eyeSDF[i]); ch[i] = orig[i] + (sb[y * bw + x] - orig[i]) * a; } }
});

// ---------- face region (skin that sweat can live on) ----------
const Ds = blur(D, W, H, 1.0); const barrier = new Uint8Array(N);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x, xp = Math.min(W - 1, x + 1), xm = Math.max(0, x - 1), yp = Math.min(H - 1, y + 1), ym = Math.max(0, y - 1); const g = Math.hypot((Ds[y * W + xp] - Ds[y * W + xm]) / 2, (Ds[yp * W + x] - Ds[ym * W + x]) / 2); barrier[i] = (g > 0.11 || fgBin[i] < 0.5) ? 1 : 0; }
const region = new Uint8Array(N); const stack = [];
for (const [sx, sy] of [[150, 80], [322, 340], [440, 330], [400, 262], [250, 640], [300, 520], [80, 420], [420, 130], [395, 470]]) stack.push(sy * W + sx);
while (stack.length) { const i = stack.pop(); if (region[i] || barrier[i]) continue; region[i] = 1; const x = i % W, y = (i / W) | 0; if (x > 0) stack.push(i - 1); if (x < W - 1) stack.push(i + 1); if (y > 0) stack.push(i - W); if (y < H - 1) stack.push(i + W); }
let regionF = morph(morph(Float32Array.from(region), W, H, 3, false), W, H, 2, true);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; regionF[i] *= fgEroded[i] * (y > 520 ? sstep(2.9, 3.15, Ds[i]) : 1); }
const REGION_SOFT = blur(regionF, W, H, 3); const CLIFF = 1.05, PILLOW = 6;

// ---------- normals ----------
const zf = new Float32Array(N); for (let i = 0; i < N; i++) zf[i] = relief[i] * CFG.zScale * H; // height in px units
const lumS = blur(lum, W, H, 0.7), lumLow = blur(lum, W, H, 2.2);
const hp = new Float32Array(N); for (let i = 0; i < N; i++) hp[i] = clamp(lumS[i] - lumLow[i], -0.16, 0.2) * CFG.detail * fg[i] * (1 - sstep(-3, 1, eyeSDF[i])) * (0.2 + 0.8 * REGION_SOFT[i]);
const nrm = new Float32Array(N * 3), nMacro = new Float32Array(N * 3);
const GX = new Float32Array(N), GY = new Float32Array(N), valid = new Float32Array(N);
const zSoft = blur(zf, W, H, 4.5); const pillow = blur(fg, W, H, 3.5);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const i = y * W + x, xm = Math.max(0, x - 1), xp = Math.min(W - 1, x + 1), ym = Math.max(0, y - 1), yp = Math.min(H - 1, y + 1);
  const a = REGION_SOFT[i]; // 1 on the face, 0 on neck/clothes (depth there is noisy -> use the smoothed field)
  const z = (j) => zf[j] * a + zSoft[j] * (1 - a);
  GX[i] = minmod(z(y * W + xp) - z(i), z(i) - z(y * W + xm)); GY[i] = minmod(z(yp * W + x) - z(i), z(i) - z(ym * W + x));
  valid[i] = Math.hypot(GX[i], GY[i]) < CLIFF ? 1 : 0;
}
{ const vx = new Float32Array(N), vy = new Float32Array(N); for (let i = 0; i < N; i++) { vx[i] = GX[i] * valid[i]; vy[i] = GY[i] * valid[i]; }
  const bx = blur(vx, W, H, 2.5), by = blur(vy, W, H, 2.5), bv = blur(valid, W, H, 2.5);
  for (let i = 0; i < N; i++) if (!valid[i]) { if (bv[i] > 1e-3) { GX[i] = bx[i] / bv[i]; GY[i] = by[i] / bv[i]; } else { const l = Math.hypot(GX[i], GY[i]); GX[i] *= CLIFF / l; GY[i] *= CLIFF / l; } } }
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const i = y * W + x, xm = Math.max(0, x - 1), xp = Math.min(W - 1, x + 1), ym = Math.max(0, y - 1), yp = Math.min(H - 1, y + 1);
  const gx = GX[i] + (pillow[y * W + xp] - pillow[y * W + xm]) * 0.5 * PILLOW, gy = GY[i] + (pillow[yp * W + x] - pillow[ym * W + x]) * 0.5 * PILLOW;
  const dx = (hp[y * W + xp] - hp[y * W + xm]) * 0.5, dy = (hp[yp * W + x] - hp[ym * W + x]) * 0.5;
  let nx = -gx, ny = gy, nz = 1; let l = Math.hypot(nx, ny, nz); nMacro[i * 3] = nx / l; nMacro[i * 3 + 1] = ny / l; nMacro[i * 3 + 2] = nz / l;
  nx = -(gx + dx); ny = gy + dy; l = Math.hypot(nx, ny, 1); nrm[i * 3] = nx / l; nrm[i * 3 + 1] = ny / l; nrm[i * 3 + 2] = 1 / l;
}
{ // light smoothing of the macro normal field (keeps cliffs, removes model jitter)
  for (let c = 0; c < 3; c++) { const ch = new Float32Array(N); for (let i = 0; i < N; i++) ch[i] = nMacro[i * 3 + c]; const s = blur(ch, W, H, 1.0); for (let i = 0; i < N; i++) nMacro[i * 3 + c] = s[i]; }
}

// ---------- sweat flow field (half res) ----------
const FW = Math.round(W / 2), FH = Math.round(H / 2);
const noGo = new Float32Array(N); for (let i = 0; i < N; i++) noGo[i] = eyeSDF[i] > -5 ? 1 : 0;
const phi = blur(noGo, W, H, 13);
const flow = new Uint8Array(FW * FH * 3); let dens = new Float32Array(N);
const solid = morph(Float32Array.from(fg, (v) => (v > 0.98 ? 1 : 0)), W, H, 2, true);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; const v = y / H;
  let reg = v < 0.22 ? 1.0 : v < 0.36 ? 0.55 : v < 0.62 ? 0.75 : v < 0.665 ? 1.0 : v < 0.76 ? 0.75 : 0.6;
  if (x > 205 && x < 395 && y > 488 && y < 562) { const rd = R[i] - (G[i] + B[i]) * 0.5; reg *= 1 - 0.85 * sstep(0.16, 0.26, rd); } // lips
  dens[i] = regionF[i] * (1 - noGo[i]) * sstep(0.2, 0.48, lumLow[i]) * reg * solid[i]; }
{ const hard = Float32Array.from(dens, (v) => (v > 0 ? 1 : 0)); const sm = blur(dens, W, H, 2.0); for (let i = 0; i < N; i++) dens[i] = hard[i] ? Math.max(sm[i], 0.02) : 0; }
for (let y = 0; y < FH; y++) for (let x = 0; x < FW; x++) { const X = Math.min(W - 1, x * 2), Y = Math.min(H - 1, y * 2), i = Y * W + X;
  const nx = nMacro[i * 3], ny = nMacro[i * 3 + 1];
  let fx = nx * ny * 2.2, fy = 1 - ny * ny; // gravity projected on the surface (image space, y down), lateral part exaggerated
  const xp = Math.min(W - 1, X + 3), xm = Math.max(0, X - 3); fx += -(phi[Y * W + xp] - phi[Y * W + xm]) / 6 * 38;
  fy = Math.max(fy, 0.35); fx = clamp(fx, -1.1 * fy, 1.1 * fy); const l = Math.hypot(fx, fy); fx /= l; fy /= l;
  const o = (y * FW + x) * 3; flow[o] = Math.round(127.5 + 127.5 * fx); flow[o + 1] = Math.round(127.5 + 127.5 * fy); flow[o + 2] = Math.round(clamp(dens[i]) * 255); }

// ---------- outputs ----------
// The depth model pushes everything behind an occlusion edge (far cheek, neck) too far back.
// Compress that range for the geometry so parallax and cast shadows stay believable;
// the normal map above was already baked from the uncompressed relief.
const KNEE = 0.6, KW = 0.12, KS = 0.3;
const knee = (x) => { const d = KNEE - x; if (d <= 0) return x; if (d < KW) return KNEE - (d - (1 - KS) * 0.5 * d * d / KW); return KNEE - (KW - (1 - KS) * 0.5 * KW) - KS * (d - KW); };
const data = new Uint8Array(N * 3), nOut = new Uint8Array(N * 3), alb = new Uint8Array(N * 3);
const fgWide = morph(fg, W, H, 2, false);
for (let i = 0; i < N; i++) {
  data[i * 3] = Math.round(clamp(knee(relief[i])) * 255); data[i * 3 + 1] = Math.ceil(clamp(fgWide[i]) * 255); data[i * 3 + 2] = Math.round(clamp(0.5 + eyeSDF[i] / (2 * SDF_RANGE)) * 255);
  nOut[i * 3] = Math.round((nrm[i * 3] * 0.5 + 0.5) * 255); nOut[i * 3 + 1] = Math.round((nrm[i * 3 + 1] * 0.5 + 0.5) * 255); nOut[i * 3 + 2] = Math.round((nrm[i * 3 + 2] * 0.5 + 0.5) * 255);
  alb[i * 3] = Math.round(clamp(R[i]) * 255); alb[i * 3 + 1] = Math.round(clamp(G[i]) * 255); alb[i * 3 + 2] = Math.round(clamp(B[i]) * 255);
}
await savePng(data, W, H, 3, outDir + '/data.png');
await sharp(Buffer.from(nOut.buffer), { raw: { width: W, height: H, channels: 3 } }).webp({ lossless: true, effort: 6 }).toFile(outDir + '/normal.webp');
await savePng(flow, FW, FH, 3, outDir + '/flow.png');
await savePng(alb, W, H, 3, dbgDir + '/albedo_1x.png');
const W2 = W * 2, H2 = H * 2, N2 = W2 * H2;
const A2 = await sharp(Buffer.from(alb.buffer), { raw: { width: W, height: H, channels: 3 } }).resize(W2, H2, { kernel: 'lanczos3' }).sharpen({ sigma: 0.7, m1: 0.4, m2: 0.8 }).raw().toBuffer();
// the matte rides along as the alpha of the albedo, at the same resolution
const M2 = await sharp(Buffer.from(toU8(fg).buffer), { raw: { width: W, height: H, channels: 1 } }).resize(W2, H2, { kernel: 'cubic' }).toColourspace('b-w').raw().toBuffer();
if (M2.length !== N2) throw new Error('matte: expected one channel');
await sharp(A2, { raw: { width: W2, height: H2, channels: 3 } }).joinChannel(M2, { raw: { width: W2, height: H2, channels: 1 } }).webp({ quality: 93, alphaQuality: 100, effort: 6 }).toFile(outDir + '/albedo.webp');
{ // debug: her as she will stand in front of black, and in front of grey (any fringe shows there)
  const onBlack = new Uint8Array(N2 * 3), onGrey = new Uint8Array(N2 * 3);
  for (let i = 0; i < N2; i++) { const a = M2[i] / 255; for (let c = 0; c < 3; c++) { const f = toLin(A2[i * 3 + c] / 255); onBlack[i * 3 + c] = Math.round(255 * toSrgb(f * a)); onGrey[i * 3 + c] = Math.round(255 * toSrgb(f * a + 0.2 * (1 - a))); } }
  await sharp(Buffer.from(onBlack.buffer), { raw: { width: W2, height: H2, channels: 3 } }).png().toFile(dbgDir + '/cut_black.png');
  await sharp(Buffer.from(onGrey.buffer), { raw: { width: W2, height: H2, channels: 3 } }).png().toFile(dbgDir + '/cut_grey.png');
  await savePng(toU8(fg), W, H, 1, dbgDir + '/matte.png'); }

// ---------- the photographed sweat beads, lifted off the skin as a layer of their own ----------
// A white top-hat (photo minus its opening by line segments in 8 directions) keeps every bright
// blob too small to hold a ~13 px line: beads and droplet highlights, not the long sheen of the
// nose or the cheekbone. "photo - layer" is dry skin, so the shader can wipe beads away under a
// running drop and let them come back, and can stamp copies of real beads as moving drops.
const BEAD_MAX = 0.5; // linear-light range of the layer
function lineMorph(src, dx, dy, k, isMin) { const out = new Float32Array(N2);
  for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) { let v = src[y * W2 + x];
    for (let q = 1; q <= k; q++) { let xx = x + q * dx, yy = y + q * dy; if (xx >= 0 && xx < W2 && yy >= 0 && yy < H2) { const n = src[yy * W2 + xx]; if (isMin ? n < v : n > v) v = n; }
      xx = x - q * dx; yy = y - q * dy; if (xx >= 0 && xx < W2 && yy >= 0 && yy < H2) { const n = src[yy * W2 + xx]; if (isMin ? n < v : n > v) v = n; } }
    out[y * W2 + x] = v; } return out; }
const DIRS = [[1, 0, 13], [0, 1, 13], [1, 1, 9], [1, -1, 9], [2, 1, 6], [1, 2, 6], [2, -1, 6], [1, -2, 6]];
const A2f = [0, 1, 2].map((c) => { const a = new Float32Array(N2); for (let i = 0; i < N2; i++) a[i] = A2[i * 3 + c] / 255; return a; });
const TH = A2f.map((a) => { const floor = new Float32Array(N2); for (const [dx, dy, k] of DIRS) { const o = lineMorph(lineMorph(a, dx, dy, k, true), dx, dy, k, false); for (let i = 0; i < N2; i++) if (o[i] > floor[i]) floor[i] = o[i]; }
  const t = new Float32Array(N2); for (let i = 0; i < N2; i++) t[i] = Math.max(0, a[i] - floor[i]); return t; });
// lips are pink where skin is orange: their gloss must not be mistaken for sweat
const lipMask = (() => { const bg = new Float32Array(N); for (let i = 0; i < N; i++) bg[i] = B[i] - G[i]; const s = blur(bg, W, H, 2.5); const m = new Float32Array(N);
  for (let y = 465; y < 580; y++) for (let x = 195; x < 410; x++) m[y * W + x] = sstep(-0.065, -0.035, s[y * W + x]); return blur(morph(m, W, H, 2, false), W, H, 1.5); })();
const beadMask = new Float32Array(N); for (let i = 0; i < N; i++) beadMask[i] = sstep(0.03, 0.25, dens[i]) * (1 - lipMask[i]) * sstep(0.8, 0.97, edgeDist[i]);
const beadOut = new Uint8Array(N2 * 3), dryOut = new Uint8Array(N2 * 3), beadLum2 = new Float32Array(N2); const tintSum = [0, 0, 0];
for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) { const i = y * W2 + x;
  const fx = clamp((x + 0.5) / 2 - 0.5, 0, W - 1.001), fy = clamp((y + 0.5) / 2 - 0.5, 0, H - 1.001), x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0, j = y0 * W + x0;
  const bm = beadMask[j] * (1 - tx) * (1 - ty) + beadMask[j + 1] * tx * (1 - ty) + beadMask[j + W] * (1 - tx) * ty + beadMask[j + W + 1] * tx * ty;
  const tl = 0.299 * TH[0][i] + 0.587 * TH[1][i] + 0.114 * TH[2][i];
  const g = sstep(0.012, 0.06, tl) * bm;
  beadLum2[i] = tl * g;
  for (let c = 0; c < 3; c++) { const a = A2f[c][i], d = TH[c][i] * g; const dl = Math.max(0, toLin(a) - toLin(a - d)); tintSum[c] += dl;
    beadOut[i * 3 + c] = Math.round(255 * Math.sqrt(clamp(dl / BEAD_MAX))); dryOut[i * 3 + c] = Math.round(255 * clamp(a - d)); } }
await sharp(Buffer.from(beadOut.buffer), { raw: { width: W2, height: H2, channels: 3 } }).webp({ quality: 88, effort: 6, smartSubsample: true }).toFile(outDir + '/beads.webp');
await sharp(Buffer.from(dryOut.buffer), { raw: { width: W2, height: H2, channels: 3 } }).png().toFile(dbgDir + '/dry.png');
await sharp(Buffer.from(beadOut.buffer), { raw: { width: W2, height: H2, channels: 3 } }).png().toFile(dbgDir + '/beads.png');
const beadTint = [tintSum[0] / tintSum[1], 1, tintSum[2] / tintSum[1]].map((v) => +v.toFixed(3));

// real beads that moving drops may be copied from: bright, compact, and with room around them
const bl1 = new Float32Array(N); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const a = (y * 2) * W2 + x * 2; bl1[y * W + x] = (beadLum2[a] + beadLum2[a + 1] + beadLum2[a + W2] + beadLum2[a + W2 + 1]) / 4; }
const bls = blur(bl1, W, H, 1.0); const cand = [];
for (let y = 10; y < H - 10; y++) for (let x = 10; x < W - 10; x++) { const i = y * W + x, v = bls[i]; if (v < 0.035 || dens[i] < 0.5 || lipMask[i] > 0.15 || edgeDist[i] < 0.985 || eyeSDF[i] > -14) continue;
  let top = true; for (let dy = -4; dy <= 4 && top; dy++) for (let dx = -4; dx <= 4; dx++) if (bls[i + dy * W + dx] > v) { top = false; break; }
  if (!top) continue;
  let inn = 0, out = 0, m = 0, mr = 0;
  for (let dy = -9; dy <= 9; dy++) for (let dx = -9; dx <= 9; dx++) { const d2 = dx * dx + dy * dy; if (d2 > 81) continue; const val = bl1[i + dy * W + dx]; if (d2 <= 20) inn += val; else out += val; if (d2 <= 36) { m += val; mr += val * d2; } }
  const iso = inn / (inn + out + 1e-6); const r = clamp(Math.sqrt(mr / Math.max(m, 1e-6)) * 1.9, 2.4, 6);
  cand.push({ x, y, r, v, iso, score: v * iso * iso }); }
cand.sort((a, b) => b.score - a.score); const donors = [];
for (const c of cand) { if (donors.length >= 72) break; if (donors.some((d) => (d.x - c.x) ** 2 + (d.y - c.y) ** 2 < 13 * 13)) continue; donors.push(c); }
console.log('beads: candidates', cand.length, 'donors', donors.length, 'tint', beadTint.join(','), 'mean r', (donors.reduce((a, d) => a + d.r, 0) / donors.length).toFixed(2));
{ const ov = Uint8Array.from(alb); for (const d of donors) for (let a = 0; a < 64; a++) { const X = Math.round(d.x + Math.cos(a / 64 * 6.2832) * d.r * 1.3), Y = Math.round(d.y + Math.sin(a / 64 * 6.2832) * d.r * 1.3); if (X >= 0 && X < W && Y >= 0 && Y < H) { ov[(Y * W + X) * 3] = 0; ov[(Y * W + X) * 3 + 1] = 255; ov[(Y * W + X) * 3 + 2] = 60; } }
  await sharp(Buffer.from(ov.buffer), { raw: { width: W, height: H, channels: 3 } }).resize(W2, H2, { kernel: 'nearest' }).png().toFile(dbgDir + '/donors.png'); }

const IS = 128, IRIS_SPAN = 2.9; // sprite size, and how many iris radii it spans
const irisRects = [];
{ const atlas = new Uint8Array(IS * 4 * IS * 3);
  const bil = (arr, x, y) => { const x0 = Math.floor(x), y0 = Math.floor(y), tx = x - x0, ty = y - y0; const g = (xx, yy) => arr[clamp(yy, 0, H - 1) * W + clamp(xx, 0, W - 1)]; return g(x0, y0) * (1 - tx) * (1 - ty) + g(x0 + 1, y0) * tx * (1 - ty) + g(x0, y0 + 1) * (1 - tx) * ty + g(x0 + 1, y0 + 1) * tx * ty; };
  for (let ei = 0; ei < EYES.length; ei++) { const { cx, cy, rx, ry } = EYES[ei].iris; const w = IRIS_SPAN * rx, h = IRIS_SPAN * ry, left = cx - w / 2, top = cy - h / 2;
    irisRects.push([left, H - (top + h), w, h]);
    // colour: Lanczos-resampled original photo
    const pad = 4, ex0 = Math.floor(left) - pad, ey0 = Math.floor(top) - pad, ew = Math.ceil(w) + pad * 2, eh = Math.ceil(h) + pad * 2, up = 4;
    const srcBuf = new Uint8Array(N * 3); for (let i = 0; i < N; i++) { srcBuf[i * 3] = Math.round(clamp(Ro[i]) * 255); srcBuf[i * 3 + 1] = Math.round(clamp(Go[i]) * 255); srcBuf[i * 3 + 2] = Math.round(clamp(Bo[i]) * 255); }
    const big = await sharp(Buffer.from(srcBuf.buffer), { raw: { width: W, height: H, channels: 3 } }).extract({ left: ex0, top: ey0, width: ew, height: eh }).resize(ew * up, eh * up, { kernel: 'lanczos3' }).raw().toBuffer();
    const samp = (x, y, c) => { const fx = clamp((x - ex0) * up - 0.5 + up / 2 - 0.5 + 0.5, 0, ew * up - 1.001), fy = clamp((y - ey0) * up - 0.5 + up / 2 - 0.5 + 0.5, 0, eh * up - 1.001); const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0; const g = (xx, yy) => big[(yy * ew * up + xx) * 3 + c]; return (g(x0, y0) * (1 - tx) * (1 - ty) + g(x0 + 1, y0) * tx * (1 - ty) + g(x0, y0 + 1) * (1 - tx) * ty + g(x0 + 1, y0 + 1) * tx * ty) / 255; };
    // The lids hide part of the iris, and a turn of the eye brings some of it out. What is
    // there: rings of the colour the iris has at that radius where it shows, in the shade the lid throws.
    const at = (i, j) => { const x = left + (i + 0.5) / IS * w - 0.5, y = top + (j + 0.5) / IS * h - 0.5; return { x, y, qx: (x - cx) / rx, qy: (y - cy) / ry }; }; // photo px (pixel centres at integers)
    const NB = 30, RMAX = 1.14, mid = (a) => (a.length ? a.sort((p, q) => p - q)[a.length >> 1] : -1);
    const rings = Array.from({ length: NB }, () => [[], [], []]);
    for (let j = 0; j < IS; j++) for (let i = 0; i < IS; i++) { const { x, y, qx, qy } = at(i, j), rr = Math.hypot(qx, qy); if (rr >= RMAX || bil(eyeSDF, x, y) < 4) continue; for (let c = 0; c < 3; c++) rings[Math.floor(rr / RMAX * NB)][c].push(samp(x, y, c)); }
    const prof = rings.map((r) => r.map(mid));
    for (let b = 0; b < NB; b++) if (prof[b][0] < 0) { let n = 1; while (n < NB && !((prof[b - n] && prof[b - n][0] >= 0) || (prof[b + n] && prof[b + n][0] >= 0))) n++; prof[b] = (prof[b - n] && prof[b - n][0] >= 0 ? prof[b - n] : prof[b + n]).slice(); }
    const ringAt = (rr, c) => { const f = clamp(rr / RMAX * NB - 0.5, 0, NB - 1.001), b = Math.floor(f); return prof[b][c] + (prof[b + 1][c] - prof[b][c]) * (f - b); };
    const shadeOf = [[], []]; // how much darker than its ring the iris is right under the upper lid, and over the lower one
    for (let j = 0; j < IS; j++) for (let i = 0; i < IS; i++) { const { x, y, qx, qy } = at(i, j), rr = Math.hypot(qx, qy), sd = bil(eyeSDF, x, y); if (rr < 0.4 || rr > 0.92 || sd < 1.5 || sd > 5) continue;
      const lumOf = (f) => 0.299 * f(0) + 0.587 * f(1) + 0.114 * f(2); shadeOf[qy < 0 ? 0 : 1].push(lumOf((c) => samp(x, y, c)) / Math.max(lumOf((c) => ringAt(rr, c)), 0.02)); }
    const shadeTop = clamp(mid(shadeOf[0]) < 0 ? 0.6 : mid(shadeOf[0]), 0.3, 1) * 0.9, shadeLow = clamp(mid(shadeOf[1]) < 0 ? 0.9 : mid(shadeOf[1]), 0.5, 1.05);
    console.log('iris', EYES[ei].name, 'shade under the lids', shadeTop.toFixed(2), shadeLow.toFixed(2));
    const alpha = new Float32Array(IS * IS);
    for (let j = 0; j < IS; j++) for (let i = 0; i < IS; i++) { const { x, y, qx, qy } = at(i, j), rr = Math.hypot(qx, qy), sd = bil(eyeSDF, x, y);
      const shown = sstep(0.6, 3.0, sd), shade = shadeTop + (shadeLow - shadeTop) * sstep(-0.3, 0.3, qy);
      const o = (j * IS * 4 + ei * IS + i) * 3;
      for (let c = 0; c < 3; c++) { const orig = samp(x, y, c); atlas[o + c] = Math.round(clamp(rr <= 1.02 ? orig * shown + ringAt(rr, c) * shade * (1 - shown) : orig) * 255); }
      alpha[j * IS + i] = (rr <= 1.0 ? 1 : sstep(0.2, 1.8, sd)) * (1 - sstep(1.3, 1.44, rr)); }
    // soften alpha a little
    const ab = (() => { const { k, r } = gaussKernel(0.8); const t = new Float32Array(IS * IS), o2 = new Float32Array(IS * IS); for (let y = 0; y < IS; y++) for (let x = 0; x < IS; x++) { let a = 0; for (let q = -r; q <= r; q++) a += alpha[y * IS + clamp(x + q, 0, IS - 1)] * k[q + r]; t[y * IS + x] = a; } for (let y = 0; y < IS; y++) for (let x = 0; x < IS; x++) { let a = 0; for (let q = -r; q <= r; q++) a += t[clamp(y + q, 0, IS - 1) * IS + x] * k[q + r]; o2[y * IS + x] = a; } return o2; })();
    for (let j = 0; j < IS; j++) for (let i = 0; i < IS; i++) { const o = (j * IS * 4 + (2 + ei) * IS + i) * 3; const edge = Math.min(i, j, IS - 1 - i, IS - 1 - j) < 1 ? 0 : 1; const v = Math.round(clamp(ab[j * IS + i]) * 255) * edge; atlas[o] = atlas[o + 1] = atlas[o + 2] = v; } }
  await savePng(atlas, IS * 4, IS, 3, outDir + '/iris.png'); }

// the upper and lower lid of each eye as curves, so the upper one can come down to blink
const LID_N = 9;
const lids = eyeOpen.map((m) => { let x0 = W, x1 = 0; const top = new Float32Array(W).fill(-1), bot = new Float32Array(W).fill(-1);
  for (let x = 0; x < W; x++) { let a = -1, b = -1; for (let y = 0; y < H; y++) if (m[y * W + x] > 0.5) { if (a < 0) a = y; b = y; }
    if (a < 0) continue; x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    top[x] = a - (m[a * W + x] - 0.5) / Math.max(m[a * W + x] - m[(a - 1) * W + x], 1e-3) + 0.5;   // sub-pixel edge, px from the top of the photo
    bot[x] = b + (m[b * W + x] - 0.5) / Math.max(m[b * W + x] - m[(b + 1) * W + x], 1e-3) + 0.5; }
  const at = (arr, x) => { const xa = Math.floor(x), t = x - xa; const va = arr[clamp(xa, x0, x1)], vb = arr[clamp(xa + 1, x0, x1)]; return va + (vb - va) * t; };
  const upper = [], lower = [];
  for (let k = 0; k < LID_N; k++) { const x = x0 + (x1 - x0) * k / (LID_N - 1); let u = at(top, x), l = at(bot, x); if (k === 0 || k === LID_N - 1) u = l = (u + l) / 2; upper.push(+(H - u).toFixed(2)); lower.push(+(H - l).toFixed(2)); }
  return { x0: x0 + 0.5, x1: x1 + 0.5, upper, lower }; });
console.log('lids', JSON.stringify(lids));

fs.writeFileSync(outDir + '/faceData.js', `// Generated by tools/face-assets (node make.mjs <photo>) from the source photo. Do not edit by hand.

// [left, bottom, width, height] of each iris sprite in photo px (y up)
export const IRIS_RECTS = ${JSON.stringify(irisRects.map((r) => r.map((v) => +v.toFixed(3))))};
export const IRIS_SPAN = ${IRIS_SPAN}; // sprite width in iris radii

// The eye openings: x of the two corners, then ${LID_N} evenly spaced heights (px, y up) of each lid
export const LIDS = ${JSON.stringify(lids)};

export const BEAD_MAX = ${BEAD_MAX}; // linear-light range of beads.webp
export const BEAD_TINT = ${JSON.stringify(beadTint)}; // average colour of a bead highlight

// x, y (photo px, y down), radius of real sweat beads that moving drops are copied from
export const DONORS = ${JSON.stringify(donors.flatMap((d) => [d.x, d.y, +d.r.toFixed(2)]))};
`);

const meta = { width: W, height: H, irisRects, zScale: CFG.zScale, sdfRange: SDF_RANGE, flow: [FW, FH],
  eyes: EYES.map(e => ({ name: e.name, cx: e.iris.cx, cy: H - e.iris.cy, rx: e.iris.rx, ry: e.iris.ry, pupil: e.pupil,
    box: [Math.min(...e.open.map(p => p[0])), H - Math.max(...e.open.map(p => p[1])), Math.max(...e.open.map(p => p[0])), H - Math.min(...e.open.map(p => p[1]))] })) };
fs.writeFileSync(outDir + '/meta.json', JSON.stringify(meta, null, 2));

// ---------- debug previews ----------
await savePng(toU8(regionF), W, H, 1, dbgDir + '/region.png');
await savePng(toU8(dens), W, H, 1, dbgDir + '/density.png');
await savePng(toU8(relief), W, H, 1, dbgDir + '/relief.png');
{ // relight montage: 4 light positions, lambert + spec, to judge the normal field
  const lights = [[-0.25, 0.25, 0.35], [0.3, 0.2, 0.3], [0.0, -0.3, 0.35], [0.15, 0.05, 0.25]];
  const out = new Uint8Array(W * 4 * H * 3);
  lights.forEach((Lp, li) => { for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; const px = (x / W - 0.5) * (W / H), py = 0.5 - y / H, pz = (relief[i] - 0.75) * CFG.zScale;
    let lx = Lp[0] - px, ly = Lp[1] - py, lz = Lp[2] - pz; const d2 = lx * lx + ly * ly + lz * lz, d = Math.sqrt(d2); lx /= d; ly /= d; lz /= d;
    const nx = nrm[i * 3], ny = nrm[i * 3 + 1], nz = nrm[i * 3 + 2]; const ndl = nx * lx + ny * ly + nz * lz; const att = 0.11 / (0.02 + d2);
    const hx = lx, hy = ly, hz = lz + 1, hl = Math.hypot(hx, hy, hz); const ndh = Math.max(0, (nx * hx + ny * hy + nz * hz) / hl);
    const dif = clamp((ndl + 0.25) / 1.25) * att, sp = Math.pow(ndh, 60) * att * 0.5 * (ndl > 0 ? 1 : 0);
    const o = (y * W * 4 + li * W + x) * 3; const lin = (c) => Math.pow(c, 2.2); const enc = (c) => Math.round(255 * Math.pow(clamp(1 - Math.exp(-c * 1.6)), 1 / 2.2));
    out[o] = enc((lin(R[i]) * dif * 1.0 + sp) * fg[i]); out[o + 1] = enc((lin(G[i]) * dif * 0.72 + sp * 0.8) * fg[i]); out[o + 2] = enc((lin(B[i]) * dif * 0.45 + sp * 0.6) * fg[i]); } });
  await savePng(out, W * 4, H, 3, dbgDir + '/relight.png');
}
for (const f of ['data.png', 'normal.webp', 'flow.png', 'albedo.webp', 'iris.png', 'beads.webp']) console.log(f, fs.statSync(outDir + '/' + f).size);
