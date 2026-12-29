import * as THREE from 'three';
import { FACE } from './config';
import { DONORS } from './faceData';
import { fullscreenVertex, fadeFragment, stampVertex, stampFragment, fallVertex, fallFragment } from './shaders';

// Sweat lives in photo-pixel space (x right, y down). The photo already shows her
// skin covered in beads; this simulation is what makes them move:
//
//   runners - a bead that has grown heavy enough breaks loose and slides down the face
//             along the flow field: slowly where the skin holds it, faster where it
//             lets go, and faster the heavier it gets. It swallows the photographed
//             beads in its way (the face shader wipes them out under the wet film
//             it leaves and lets them bead up again as that dries) and drips off the
//             chin. Under the lamp the skin is warm: there new ones keep breaking out
//             above the pool of light and run down through it
//   beads   - small new drops that swell out of the skin, sit, and dry up again
//   falls   - drops that left the skin and are falling in front of it
//
// Every moving drop is a copy of a real bead from the photo (a "donor"), so it
// shows the same highlight as the ones around it. Each frame everything is
// stamped into a small texture: R drop height, G wet film, B that highlight, A drop size.

const W = FACE.width;
const H = FACE.height;
const HMAX = 3.6; // px of water height that maps to 1.0 in the texture
const R_MAX = 7; // biggest drop radius, px (its stamp must stay under the 64 px point size every GPU offers)
const FALLS = 10;
const DRY_RATE = 0.085; // wet film lost per second (full trail: ~12 s)
const ND = DONORS.length / 3;

const WAIT = 0;
const GROW = 1;
const HOLD = 2;
const SHRINK = 3;
const IDLE = 4;

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const hash = (n) => {
  const s = Math.sin(n * 127.1) * 43758.5453;
  return s - Math.floor(s);
};
const noise1 = (x) => {
  const i = Math.floor(x);
  const f = x - i;
  const u = f * f * (3 - 2 * f);
  return hash(i) * (1 - u) + hash(i + 1) * u;
};
const anyDonor = () => (Math.random() * ND) | 0;
const bigDonor = () => (Math.random() * Math.min(ND, 36)) | 0; // the list is sorted: the clearest beads come first

// Decode the flow map (RG direction, B density) into a typed array once.
export function readFlow(image) {
  const canvas = document.createElement('canvas');
  canvas.width = image.naturalWidth || image.width;
  canvas.height = image.naturalHeight || image.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(image, 0, 0);
  const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return { data, width, height };
}

export class SweatSim {
  constructor(tier, flow, beadTexture) {
    this.flow = flow;
    this.scale = tier.dropScale;
    this.time = 0;
    this.fadeAcc = 0;
    this.spawnTimer = 0.4;
    this.detachTimer = 0.2;
    this.warmTimer = 0.3;
    this.nearMax = Math.ceil(tier.runners * 0.36); // how many may be on their way around the lamp at once
    this.sampleOut = { dx: 0, dy: 1, dens: 0 };
    this.donorRest = new Float32Array(ND); // seconds until a donor's own bead is back on the skin

    // ---- beads (the last fifth is reserved for residue left behind by runners)
    const nb = (this.nb = tier.beads);
    this.nFree = Math.floor(nb * 0.8);
    this.resCursor = this.nFree;
    this.bx = new Float32Array(nb);
    this.by = new Float32Array(nb);
    this.br = new Float32Array(nb);
    this.bmax = new Float32Array(nb);
    this.bgrow = new Float32Array(nb);
    this.blife = new Float32Array(nb);
    this.bstate = new Uint8Array(nb);
    this.brun = new Uint8Array(nb);
    this.bsrc = new Uint8Array(nb);

    // ---- runners
    this.runners = Array.from({ length: tier.runners }, (_, i) => ({
      active: false, x: 0, y: 0, r: 0, v: 0, dx: 0, dy: 1, sx: 0, sy: 0, seed: i * 3.71 + 1.3, hang: 0, hold: 0, swell: 0, dying: false, src: 0,
    }));

    // ---- falling drops
    this.falls = Array.from({ length: FALLS }, () => ({ active: false, x: 0, y: 0, vy: 0, r: 0, age: 0 }));

    this.#buildBuffer(beadTexture);
    this.#seed();
  }

  /* ------------------------------------------------------------ GPU side */

  #buildBuffer(beadTexture) {
    const fw = Math.round(W * this.scale);
    const fh = Math.round(H * this.scale);
    this.target = new THREE.WebGLRenderTarget(fw, fh, {
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
    });
    this.texel = new THREE.Vector2(1 / fw, 1 / fh);
    this.slope = HMAX * this.scale; // height difference between texels -> surface slope

    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    // 1) subtract: clear the drops (R, B, A), let the wet film (G) dry a step
    this.fade = new THREE.Vector4(1, 1, 1, 1);
    const tri = new THREE.BufferGeometry();
    tri.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    this.fadeMesh = new THREE.Mesh(
      tri,
      new THREE.ShaderMaterial({
        vertexShader: fullscreenVertex,
        fragmentShader: fadeFragment,
        uniforms: { uFade: { value: this.fade } },
        depthTest: false,
        depthWrite: false,
        transparent: true,
        blending: THREE.CustomBlending,
        blendEquation: THREE.ReverseSubtractEquation,
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneFactor,
      }),
    );
    this.fadeMesh.frustumCulled = false;
    this.fadeMesh.renderOrder = 0;
    this.scene.add(this.fadeMesh);

    // 2) max-blend every drop in as a little dome
    const max = this.nb + this.runners.length * 3; // a fast runner also stamps the stretch of trail behind it
    this.stampData = new Float32Array(max * 4);
    this.stampSrc = new Float32Array(max * 4);
    this.stampDir = new Float32Array(max * 4);
    const geo = new THREE.BufferGeometry();
    this.aDrop = new THREE.BufferAttribute(this.stampData, 4).setUsage(THREE.DynamicDrawUsage);
    this.aSrc = new THREE.BufferAttribute(this.stampSrc, 4).setUsage(THREE.DynamicDrawUsage);
    this.aDir = new THREE.BufferAttribute(this.stampDir, 4).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(max * 3), 3));
    geo.setAttribute('aDrop', this.aDrop);
    geo.setAttribute('aSrc', this.aSrc);
    geo.setAttribute('aDir', this.aDir);
    this.stamps = new THREE.Points(
      geo,
      new THREE.ShaderMaterial({
        vertexShader: stampVertex,
        fragmentShader: stampFragment,
        uniforms: {
          uBeads: { value: beadTexture },
          uSize: { value: new THREE.Vector2(W, H) },
          uScale: { value: this.scale },
          uHMax: { value: HMAX },
          uRMax: { value: R_MAX },
        },
        depthTest: false,
        depthWrite: false,
        transparent: true,
        blending: THREE.CustomBlending,
        blendEquation: THREE.MaxEquation,
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneFactor,
      }),
    );
    this.stamps.frustumCulled = false;
    this.stamps.renderOrder = 1;
    this.scene.add(this.stamps);

    // falling drops are drawn in the main scene, as a child of the face
    const fgeo = new THREE.BufferGeometry();
    this.fallPos = new THREE.BufferAttribute(new Float32Array(FALLS * 3), 3).setUsage(THREE.DynamicDrawUsage);
    this.fallInfo = new THREE.BufferAttribute(new Float32Array(FALLS * 3), 3).setUsage(THREE.DynamicDrawUsage);
    fgeo.setAttribute('position', this.fallPos);
    fgeo.setAttribute('aInfo', this.fallInfo);
    this.fallUniforms = {
      uLightPos: { value: new THREE.Vector3() },
      uBeamAxis: { value: new THREE.Vector3(0, 0, -1) },
      uBeam: { value: new THREE.Vector3(3, 0, 0.5) },
      uLightColor: { value: new THREE.Color() },
      uPxPerUnit: { value: 1000 },
    };
    this.fallPoints = new THREE.Points(
      fgeo,
      new THREE.ShaderMaterial({
        vertexShader: fallVertex,
        fragmentShader: fallFragment,
        uniforms: this.fallUniforms,
        depthTest: false,
        depthWrite: false,
        transparent: true,
        blending: THREE.AdditiveBlending,
      }),
    );
    this.fallPoints.frustumCulled = false;
    this.fallPoints.renderOrder = 5;
    fgeo.setDrawRange(0, 0);
  }

  /* ----------------------------------------------------------- flow map */

  #sample(x, y) {
    const { data, width, height } = this.flow;
    const out = this.sampleOut;
    const fx = Math.min(width - 1.001, Math.max(0, (x / W) * width - 0.5));
    const fy = Math.min(height - 1.001, Math.max(0, (y / H) * height - 0.5));
    const ix = fx | 0;
    const iy = fy | 0;
    const tx = fx - ix;
    const ty = fy - iy;
    const a = (iy * width + ix) * 4;
    const b = a + 4;
    const c = a + width * 4;
    const d = c + 4;
    const w0 = (1 - tx) * (1 - ty);
    const w1 = tx * (1 - ty);
    const w2 = (1 - tx) * ty;
    const w3 = tx * ty;
    out.dx = (data[a] * w0 + data[b] * w1 + data[c] * w2 + data[d] * w3) / 127.5 - 1;
    out.dy = (data[a + 1] * w0 + data[b + 1] * w1 + data[c + 1] * w2 + data[d + 1] * w3) / 127.5 - 1;
    // density must not bleed across the edge of the skin: take the nearest texel
    out.dens = data[((fy + 0.5) | 0) * width * 4 + ((fx + 0.5) | 0) * 4 + 2] / 255;
    return out;
  }

  /* -------------------------------------------------------------- beads */

  #placeBead(i, light, warm) {
    for (let tries = 0; tries < 24; tries++) {
      let x;
      let y;
      if (light && light.heat > 0.05 && Math.random() < 0.4 * light.heat) {
        // skin under the lamp is warm: more sweat breaks out there
        const a = Math.random() * 6.2832;
        const d = Math.sqrt(-2 * Math.log(1 - Math.random() * 0.999)) * 55;
        x = light.x + Math.cos(a) * d;
        y = light.y + Math.sin(a) * d;
        if (x < 2 || x > W - 2 || y < 2 || y > H - 2) continue;
      } else {
        x = 2 + Math.random() * (W - 4);
        y = 2 + Math.random() * (H - 4);
      }
      const dens = this.#sample(x, y).dens;
      if (Math.random() < dens) {
        const u = Math.random();
        const runner = Math.random() < 0.07 && y < H * 0.7;
        this.bx[i] = x;
        this.by[i] = y;
        this.brun[i] = runner ? 1 : 0;
        this.bsrc[i] = runner ? bigDonor() : anyDonor();
        this.bmax[i] = runner ? 3.5 + Math.random() * 1.2 : 1.1 + 2.3 * u * u;
        this.bgrow[i] = this.bmax[i] / (3 + Math.random() * 7);
        if (warm) {
          // start mid-life so there is movement from the first frame
          this.br[i] = this.bmax[i] * (runner ? Math.random() * 0.8 : Math.random());
          this.bstate[i] = runner || Math.random() < 0.4 ? GROW : HOLD;
          this.blife[i] = Math.random() * 14;
        } else {
          this.br[i] = 0.05;
          this.bstate[i] = GROW;
        }
        return;
      }
    }
    this.bstate[i] = WAIT;
    this.blife[i] = 0.5;
    this.br[i] = 0;
  }

  #retireBead(i, delay) {
    this.br[i] = 0;
    if (i >= this.nFree) {
      this.bstate[i] = IDLE;
    } else {
      this.bstate[i] = WAIT;
      this.blife[i] = delay;
    }
  }

  #leaveResidue(x, y, r) {
    const i = this.resCursor;
    this.resCursor = this.resCursor + 1 >= this.nb ? this.nFree : this.resCursor + 1;
    this.bx[i] = x;
    this.by[i] = y;
    this.br[i] = r;
    this.bmax[i] = r;
    this.brun[i] = 0;
    this.bsrc[i] = anyDonor();
    this.bstate[i] = HOLD;
    this.blife[i] = 2 + Math.random() * 7;
  }

  /* ------------------------------------------------------------ runners */

  #startRunner(x, y, r, v, src, hold = 0, swell = 0.35) {
    const slot = this.runners.find((q) => !q.active);
    if (!slot) return false;
    slot.active = true;
    slot.x = slot.sx = x;
    slot.y = slot.sy = y;
    slot.r = r;
    slot.v = v;
    slot.dx = 0;
    slot.dy = 1;
    slot.src = src;
    slot.hold = hold;
    slot.swell = swell; // px of radius per second while it still clings where it formed
    slot.hang = 0;
    slot.dying = false;
    slot.seed = Math.random() * 100;
    return true;
  }

  // One of the beads in the photo lets go: its copy takes its place and starts to run.
  // Warm skin sweats more, so it is often one just above the pool of the lamp.
  #detach(light) {
    let k = -1;
    if (light && Math.random() < 0.6 * light.heat) {
      let seen = 0;
      for (let i = 0; i < ND; i++) {
        const ex = DONORS[i * 3] - light.x;
        const ey = DONORS[i * 3 + 1] - light.y;
        if (this.donorRest[i] > 0 || ey > 30 || ex * ex + ey * ey > 16900) continue;
        if (Math.random() * ++seen < 1) k = i; // any of them, with equal odds
      }
    }
    for (let tries = 0; k < 0 && tries < 12; tries++) {
      const i = bigDonor();
      if (this.donorRest[i] <= 0 && DONORS[i * 3 + 1] <= H * 0.8) k = i;
    }
    if (k < 0) return;
    const r = clamp(DONORS[k * 3 + 2], 3.8, 5.2);
    if (this.#startRunner(DONORS[k * 3], DONORS[k * 3 + 1], r, 0, k, 0.4 + Math.random() * 1.2)) this.donorRest[k] = 30;
  }

  // Warm skin under the lamp: a bead swells out of it, somewhere in the upper part of the
  // pool of light or just above it, and then sets off downwards through the light.
  #sweatOut(light) {
    for (let tries = 0; tries < 10; tries++) {
      const x = light.x + (Math.random() + Math.random() - 1) * 125;
      const y = light.y + 35 - Math.random() * 200;
      if (x < 4 || x > W - 4 || y < 4 || y > H * 0.86) continue;
      if (this.#sample(x, y).dens < 0.45) continue;
      const hold = 0.7 + Math.random() * 0.8;
      const full = 4.0 + Math.random() * 1.7;
      return this.#startRunner(x, y, 1.2, 0, bigDonor(), hold, (full - 1.2) / hold);
    }
    return false;
  }

  #startFall(x, y, r) {
    const slot = this.falls.find((q) => !q.active);
    if (!slot) return;
    slot.active = true;
    slot.x = x;
    slot.y = y;
    slot.r = Math.min(r, 4.6);
    slot.vy = 30;
    slot.age = 0;
  }

  #seed() {
    for (let i = 0; i < this.nFree; i++) this.#placeBead(i, null, true);
    for (let i = this.nFree; i < this.nb; i++) this.bstate[i] = IDLE;
    const want = Math.ceil(this.runners.length * 0.45);
    for (let n = 0; n < want; n++) this.#detach(null);
    for (const q of this.runners) q.hold *= Math.random(); // already on their way
  }

  /* --------------------------------------------------------------- step */

  update(dt, light) {
    dt = Math.min(dt, 0.05);
    this.time += dt;
    const { bx, by, br, bmax, bgrow, blife, bstate, brun, runners, donorRest } = this;

    for (let k = 0; k < ND; k++) if (donorRest[k] > 0) donorRest[k] -= dt;

    // ---- beads swell, sit and dry
    for (let i = 0; i < this.nb; i++) {
      switch (bstate[i]) {
        case WAIT:
          blife[i] -= dt;
          if (blife[i] <= 0) this.#placeBead(i, light, false);
          break;
        case GROW: {
          let g = bgrow[i];
          if (light.heat > 0.05) {
            const dx = bx[i] - light.x;
            const dy = by[i] - light.y;
            g *= 1 + 1.6 * light.heat * Math.exp(-(dx * dx + dy * dy) / 8100);
          }
          br[i] += g * dt;
          if (br[i] >= bmax[i]) {
            br[i] = bmax[i];
            if (brun[i] && this.#startRunner(bx[i], by[i], br[i], 0, this.bsrc[i])) {
              this.#retireBead(i, 1.5 + Math.random() * 4);
            } else {
              bstate[i] = HOLD;
              blife[i] = 5 + Math.random() * 16;
            }
          }
          break;
        }
        case HOLD:
          blife[i] -= dt;
          if (blife[i] <= 0) bstate[i] = SHRINK;
          break;
        case SHRINK:
          br[i] -= dt * 0.22;
          if (br[i] <= 0.15) this.#retireBead(i, 0.5 + Math.random() * 3);
          break;
        default:
          break;
      }
    }

    // ---- new runners: beads that break out under the lamp, beads of the photo that let go,
    // and drops rolling in from the hairline
    const hot = light.heat > 0.05;
    let active = 0;
    let near = 0;
    for (const q of runners) {
      if (!q.active) continue;
      active++;
      if (hot && (q.x - light.x) ** 2 + (q.y - light.y) ** 2 < 28900) near++;
    }
    const busy = active / runners.length;
    if (hot) {
      this.warmTimer -= dt * light.heat;
      if (this.warmTimer <= 0) {
        this.warmTimer = 0.6 + Math.random() * 0.9 + near * 0.25;
        if (near < this.nearMax) this.#sweatOut(light);
      }
    }
    this.detachTimer -= dt;
    if (this.detachTimer <= 0) {
      this.detachTimer = 0.5 + 2.6 * busy + Math.random() * 1.1;
      this.#detach(light);
    }
    this.spawnTimer -= dt;
    if (this.spawnTimer <= 0) {
      this.spawnTimer = 1.0 + 4.0 * busy + Math.random() * 1.6;
      const x = 14 + Math.random() * (W - 60);
      if (this.#sample(x, 4).dens > 0.2) this.#startRunner(x, 3, 4.0 + Math.random() * 1.5, 30, bigDonor());
    }

    // ---- runners
    for (const q of runners) {
      if (!q.active) continue;
      if (q.dying) {
        q.r -= dt * 7;
        if (q.r <= 0.3) q.active = false;
        continue;
      }
      if (q.hold > 0) {
        // still clinging where it formed, swelling
        q.hold -= dt;
        q.r = Math.min(R_MAX, q.r + dt * q.swell);
        continue;
      }
      if (q.hang > 0) {
        // gathered at the jaw: swell for a moment, then let go
        q.hang -= dt;
        q.r = Math.min(R_MAX, q.r + dt * 0.5);
        if (q.hang <= 0) {
          this.#startFall(q.x, q.y, q.r);
          q.active = false;
        }
        continue;
      }

      const f = this.#sample(q.x, q.y);
      const dens = f.dens;
      const meander = (noise1(q.y * 0.035 + q.seed * 17) - 0.5) * 1.1 + (noise1(q.y * 0.11 + q.seed * 5.3) - 0.5) * 0.5;
      let dx = f.dx + meander * 0.55;
      let dy = f.dy;
      const dl = Math.hypot(dx, dy) || 1;
      dx /= dl;
      dy /= dl;

      // A drop on its way never quite stops. Each patch of skin holds it more or less: it
      // creeps over one and slips over the next, and the heavier it is the faster it goes.
      const grip = noise1(q.y * 0.032 + q.x * 0.018 + q.seed * 31.7);
      const vT = (22 + 15 * (q.r - 2.5)) * (0.3 + 0.95 * smooth(0.22, 0.8, grip));
      q.v += (vT - q.v) * Math.min(1, dt * (vT > q.v ? 3 : 6));
      const step = q.v * dt;
      const nx = q.x + dx * step;
      const ny = q.y + dy * step;

      if (nx < 1 || nx > W - 1 || ny > H - 1 || this.#sample(nx, ny).dens <= 0.004) {
        // at the chin and the jaw it gathers and drips; anywhere else it is soaked up by lashes
        // or brows, lost in the line of the lips, or gone around the far cheek
        if (ny / H > 0.76) q.hang = 0.25 + Math.random() * 0.7;
        else q.dying = true;
        continue;
      }
      q.x = nx;
      q.y = ny;
      q.dx += (dx - q.dx) * Math.min(1, dt * 8);
      q.dy += (dy - q.dy) * Math.min(1, dt * 8);
      // it drinks the beads it runs over and leaves some of itself behind as the trail
      q.r = Math.min(R_MAX, q.r + step * (0.0042 * dens - 0.0022));

      // the photographed beads it has just run over are gone for a while
      for (let k = 0; k < ND; k++) {
        const ex = DONORS[k * 3] - q.x;
        const ey = DONORS[k * 3 + 1] - q.y;
        const reach = q.r + DONORS[k * 3 + 2];
        if (ex * ex + ey * ey < reach * reach) donorRest[k] = 26;
      }

      // now and then a small bead stays behind in the trail
      if (Math.random() < step * 0.02) this.#leaveResidue(q.x - dx * q.r * 1.6 + (Math.random() - 0.5) * q.r, q.y - dy * q.r * 1.6, 0.7 + Math.random() * 0.8);

      if (q.r < 1.7) {
        this.#leaveResidue(q.x, q.y, q.r);
        q.active = false;
        continue;
      }

      // swallow the new beads in the way
      for (let i = 0; i < this.nb; i++) {
        const r = br[i];
        if (r < 0.15) continue;
        const ex = bx[i] - q.x;
        const ey = by[i] - q.y;
        const reach = q.r + r * 0.5;
        if (ex * ex + ey * ey < reach * reach) {
          q.r = Math.min(R_MAX, Math.sqrt(q.r * q.r + 0.55 * r * r));
          this.#retireBead(i, 2 + Math.random() * 6);
        }
      }
    }

    // ---- two runners that touch become one
    for (let i = 0; i < runners.length; i++) {
      const a = runners[i];
      if (!a.active || a.dying) continue;
      for (let j = i + 1; j < runners.length; j++) {
        const b = runners[j];
        if (!b.active || b.dying) continue;
        const reach = (a.r + b.r) * 0.8;
        if ((a.x - b.x) ** 2 + (a.y - b.y) ** 2 < reach * reach) {
          const keep = a.y > b.y ? a : b;
          const lose = keep === a ? b : a;
          keep.r = Math.min(R_MAX, Math.sqrt(a.r * a.r + b.r * b.r));
          keep.hang = Math.max(a.hang, b.hang);
          keep.hold = 0;
          lose.active = false;
        }
      }
    }

    // ---- free fall
    for (const q of this.falls) {
      if (!q.active) continue;
      q.age += dt;
      q.vy += 1500 * dt;
      q.y += q.vy * dt;
      if (q.y > H + 80) q.active = false;
    }

    this.#writeStamps();
  }

  #writeStamps() {
    const d = this.stampData;
    const s = this.stampSrc;
    const v = this.stampDir;
    let n = 0;
    const put = (x, y, r, src, gain, dx, dy, stretch, wet, height) => {
      const o = n++ * 4;
      d[o] = x;
      d[o + 1] = y;
      d[o + 2] = r;
      d[o + 3] = height;
      s[o] = DONORS[src * 3];
      s[o + 1] = DONORS[src * 3 + 1];
      s[o + 2] = DONORS[src * 3 + 2];
      s[o + 3] = gain;
      v[o] = dx;
      v[o + 1] = dy;
      v[o + 2] = stretch;
      v[o + 3] = wet;
    };
    for (let i = 0; i < this.nb; i++) {
      const r = this.br[i];
      if (r > 0.15) put(this.bx[i], this.by[i], r, this.bsrc[i], smooth(0.1, 0.6, r / this.bmax[i]), 0, 1, 0, 0.6, 1);
    }
    for (const q of this.runners) {
      if (!q.active) continue;
      const dl = Math.hypot(q.dx, q.dy) || 1;
      const ux = q.dx / dl;
      const uy = q.dy / dl;
      // the faster it runs, the longer the tail it draws out behind it
      const stretch = 0.8 * smooth(14, 120, q.v);
      // at low frame rates a fast drop outruns its own stamp: wet the stretch it skipped as well
      const gap = Math.hypot(q.x - q.sx, q.y - q.sy) / q.r;
      const extra = gap > 1.6 ? 2 : gap > 0.8 ? 1 : 0;
      for (let e = 1; e <= extra; e++) {
        const t = e / (extra + 1);
        put(q.sx + (q.x - q.sx) * t, q.sy + (q.y - q.sy) * t, q.r, q.src, 0, ux, uy, stretch, 1, 0);
      }
      q.sx = q.x;
      q.sy = q.y;
      put(q.x, q.y, q.r, q.src, q.dying ? smooth(0.3, 2, q.r) : 1.15, ux, uy, stretch, 1, 1);
    }
    this.stamps.geometry.setDrawRange(0, n);
    this.aDrop.needsUpdate = true;
    this.aSrc.needsUpdate = true;
    this.aDir.needsUpdate = true;
  }

  // Positions of the falling drops in the face's local space. A point lifted to
  // height z has to slide along the resting camera ray to stay over its pixel.
  writeFalls(camRest) {
    const p = this.fallPos.array;
    const info = this.fallInfo.array;
    const z = 0.13;
    const k = 1 - z / camRest.z;
    let n = 0;
    for (const q of this.falls) {
      if (!q.active) continue;
      const lx = (q.x / W - 0.5) * FACE.aspect;
      const ly = 0.5 - q.y / H;
      p[n * 3] = camRest.x + (lx - camRest.x) * k;
      p[n * 3 + 1] = camRest.y + (ly - camRest.y) * k;
      p[n * 3 + 2] = z;
      info[n * 3] = q.r / H;
      info[n * 3 + 1] = Math.min(2.4, q.vy / 380);
      info[n * 3 + 2] = Math.min(1, q.age * 12);
      n++;
    }
    this.fallPoints.geometry.setDrawRange(0, n);
    this.fallPos.needsUpdate = true;
    this.fallInfo.needsUpdate = true;
  }

  render(renderer, dt) {
    // the wet film dries in 8-bit steps at a frame-rate independent pace
    this.fadeAcc += Math.min(dt, 0.05) * DRY_RATE * 255;
    const steps = Math.floor(this.fadeAcc);
    this.fadeAcc -= steps;
    this.fade.set(1, steps / 255, 1, 1);

    const prevTarget = renderer.getRenderTarget();
    const prevAuto = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(this.target);
    renderer.render(this.scene, this.camera);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAuto;
  }

  dispose() {
    this.target.dispose();
    this.fadeMesh.geometry.dispose();
    this.fadeMesh.material.dispose();
    this.stamps.geometry.dispose();
    this.stamps.material.dispose();
    this.fallPoints.geometry.dispose();
    this.fallPoints.material.dispose();
  }
}
