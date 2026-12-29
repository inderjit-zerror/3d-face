// Rebuilds the face textures from the source photo:
//
//   cd tools/face-assets
//   npm install
//   node make.mjs <photo.avif|png|jpg>
//
// 1. depth.mjs estimates a depth map of the photo (Depth Anything V2, ~100 MB, downloaded on the first run)
// 2. build.mjs turns photo + depth into public/face/* and src/components/face/faceData.js
//
// The eye outlines in eyes.mjs were measured by hand on this one photo (492 x 740):
// another photo, or another size of it, needs new ones.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const here = path.dirname(fileURLToPath(import.meta.url));
const app = path.resolve(here, '../..');
const photo = process.argv[2];
if (!photo) {
  console.error('usage: node make.mjs <photo>');
  process.exit(1);
}

const work = path.join(here, 'work'); // intermediate files and debug views, not part of the app
const png = path.join(work, 'face.png');
fs.mkdirSync(work, { recursive: true });
await sharp(photo).png().toFile(png);

const run = (script, ...args) => execFileSync(process.execPath, [path.join(here, script), ...args], { stdio: 'inherit' });
run('depth.mjs', png, work);
run('build.mjs', png, work, path.join(work, 'assets'), path.join(work, 'debug'));

const textures = path.join(app, 'public/face');
fs.mkdirSync(textures, { recursive: true });
for (const f of ['albedo.webp', 'beads.webp', 'data.png', 'flow.png', 'iris.png', 'normal.webp']) fs.copyFileSync(path.join(work, 'assets', f), path.join(textures, f));
fs.copyFileSync(path.join(work, 'assets', 'faceData.js'), path.join(app, 'src/components/face/faceData.js'));
console.log('textures ->', textures);
