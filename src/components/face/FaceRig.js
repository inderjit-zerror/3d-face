import * as THREE from 'three';
import { FACE, LIGHT } from './config';
import { IRIS_RECTS, BEAD_TINT, LIDS } from './faceData';
import { faceVertex, faceFragment, dustVertex, dustFragment } from './shaders';
import { SweatSim } from './SweatSim';

// Owns every three.js object of the experience and advances it once per frame.
// React only creates it, feeds it the pointer and the viewport, and disposes it.

const LIGHT_COLOR = new THREE.Color(...LIGHT.color);
const COT_HALF = LIGHT.height / LIGHT.radius; // cotangent of the beam's half angle

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const damp = (current, target, lambda, dt) => current + (target - current) * (1 - Math.exp(-lambda * dt));
// same falloff as beamCore() in the shaders
const beamCore = (rho) => {
  const r2 = rho * rho;
  return (0.86 * Math.exp((-1.15 * r2 * r2) / (r2 + 0.09)) + 0.14 * Math.exp(-0.36 * r2)) * (1 - smooth(1.8, 3.0, rho));
};

// How far a point of the photo lies outside her outline, in photo pixels (0 on her). The
// torch only shows on her: this is what lets it go out as the pointer leaves her for the dark.
const OUT_STEP = 4; // photo px per cell
const OFF_NEAR = 6; // this far outside her outline the torch is still fully on ...
const OFF_FAR = 60; // ... and here it is out
function outlineDistance(image) {
  const w = Math.round(FACE.width / OUT_STEP);
  const h = Math.round(FACE.height / OUT_STEP);
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(image, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data;
  const d = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      // the matte is in G; her shoulder sinks into the dark at the lower right and does not count
      const u = (x + 0.5) / w;
      const v = 1 - (y + 0.5) / h;
      const shoulder = v < 0.2 && u > 0.86;
      d[y * w + x] = px[(y * w + x) * 4 + 1] > 127 && !shoulder ? 0 : 1e6;
    }
  }
  // two-pass chamfer distance
  const A = OUT_STEP;
  const B = OUT_STEP * Math.SQRT2;
  const relax = (i, x, y, dx, dy, c) => {
    const nx = x + dx;
    const ny = y + dy;
    if (nx >= 0 && nx < w && ny >= 0 && ny < h && d[ny * w + nx] + c < d[i]) d[i] = d[ny * w + nx] + c;
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      relax(i, x, y, -1, 0, A);
      relax(i, x, y, 0, -1, A);
      relax(i, x, y, -1, -1, B);
      relax(i, x, y, 1, -1, B);
    }
  }
  for (let y = h - 1; y >= 0; y--) {
    for (let x = w - 1; x >= 0; x--) {
      const i = y * w + x;
      relax(i, x, y, 1, 0, A);
      relax(i, x, y, 0, 1, A);
      relax(i, x, y, 1, 1, B);
      relax(i, x, y, -1, 1, B);
    }
  }
  return { d, w, h };
}

export class FaceRig {
  constructor({ tier, albedo, normal, data, beads, iris, flow }) {
    this.tier = tier;
    this.root = new THREE.Group();
    this.head = new THREE.Group(); // layout + head motion
    this.root.add(this.head);

    this.scale = 1;
    this.base = new THREE.Vector3();
    this.view = { w: 1, h: 1 };
    this.pointer = { x: 0, y: 0, seen: false, idle: 1, touch: false, jump: false };
    // With a mouse the torch is only there while the pointer is over the page; in the dark she
    // is just a presence. A touch screen has no pointer to wait for: there the torch wanders
    // by itself whenever no finger is down.
    this.hover = typeof window !== 'undefined' && window.matchMedia('(hover: hover)').matches;
    this.lightTarget = new THREE.Vector3(0, 0, 1);
    this.lightWorld = new THREE.Vector3(0, 0, 1);
    this.lightLocal = new THREE.Vector3();
    this.axisWorld = new THREE.Vector3(0, 0, -1);
    this.axisLocal = new THREE.Vector3(0, 0, -1);
    this.spotWorld = new THREE.Vector3(); // where the beam meets the face plane
    this.spotLocal = new THREE.Vector3();
    this.camLocal = new THREE.Vector3();
    this.camRest = new THREE.Vector3(0, 0, 6);
    this.inv = new THREE.Matrix4();
    this.tmp = new THREE.Vector3();
    this.reveal = 0;
    this.outline = outlineDistance(data.image);
    this.onHer = 1; // 1 while the torch points at her, 0 once it points into the dark beside her
    this.heat = { x: 0, y: 0, heat: 0 };
    this.eyes = FACE.eyes.map(() => ({ x: 0, y: 0, pupil: 1, jx: 0, jy: 0, next: 0 }));
    this.blink = { t: -1, next: 2.5, last: 0, glare: 0 };

    // ---- textures
    albedo.colorSpace = THREE.SRGBColorSpace;
    albedo.anisotropy = 4;
    for (const t of [normal, data, beads, iris]) {
      t.colorSpace = THREE.NoColorSpace;
      t.generateMipmaps = false;
      t.minFilter = THREE.LinearFilter;
      t.magFilter = THREE.LinearFilter;
    }
    for (const t of [albedo, normal, data, beads, iris]) {
      t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
      t.needsUpdate = true;
    }

    this.sweat = new SweatSim(tier, flow, beads);

    // ---- face relief
    this.beam = new THREE.Vector3(COT_HALF, 0, LIGHT.height); // cot of the half angle, power, lamp distance
    this.uniforms = {
      uAlbedo: { value: albedo },
      uNormal: { value: normal },
      uData: { value: data },
      uBeads: { value: beads },
      uIris: { value: iris },
      uDrops: { value: this.sweat.target.texture },
      uLightPos: { value: this.lightLocal },
      uBeamAxis: { value: this.axisLocal },
      uCamPos: { value: this.camLocal },
      uCamRest: { value: this.camRest },
      uLightColor: { value: LIGHT_COLOR },
      uBeadTint: { value: new THREE.Vector3(...BEAD_TINT) },
      uBeam: { value: this.beam },
      uShade: { value: LIGHT.shade },
      uAmbient: { value: LIGHT.ambient },
      uTime: { value: 0 },
      uZScale: { value: FACE.zScale },
      uZMid: { value: FACE.zMid },
      uZTop: { value: (1 - FACE.zMid) * FACE.zScale + 0.01 },
      uAspect: { value: FACE.aspect },
      uDropSlope: { value: this.sweat.slope },
      uDropTexel: { value: this.sweat.texel },
      uSdfRange: { value: FACE.sdfRange },
      uEyeSplit: { value: FACE.eyeSplit },
      uReveal: { value: 0 },
      uSize: { value: new THREE.Vector2(FACE.width, FACE.height) },
      uEye: { value: FACE.eyes.map((e) => new THREE.Vector4(e.cx, e.cy, e.rx, e.ry)) },
      uGaze: { value: FACE.eyes.map(() => new THREE.Vector4(0, 0, 1, 0)) },
      uIrisRect: { value: IRIS_RECTS.map((r) => new THREE.Vector4(...r)) },
      uLidSpan: { value: LIDS.map((l) => new THREE.Vector2(l.x0, l.x1)) },
      uLidCurve: { value: LIDS.flatMap((l) => [...l.upper, ...l.lower]) },
      uBlink: { value: 0 },
    };
    this.face = new THREE.Mesh(
      new THREE.PlaneGeometry(FACE.aspect, 1, tier.segments[0], tier.segments[1]),
      new THREE.ShaderMaterial({
        vertexShader: faceVertex,
        fragmentShader: faceFragment,
        uniforms: this.uniforms,
        defines: { SHADOW_STEPS: tier.shadowSteps },
      }),
    );
    this.face.frustumCulled = false; // vertices are displaced in the shader
    this.head.add(this.face);

    // drops that let go of the jaw
    const fu = this.sweat.fallUniforms;
    fu.uLightPos.value = this.lightLocal;
    fu.uBeamAxis.value = this.axisLocal;
    fu.uBeam.value = this.beam;
    fu.uLightColor.value = LIGHT_COLOR;
    this.head.add(this.sweat.fallPoints);

    // ---- dust motes that only show while they drift through the beam in front of her
    this.dust = null;
    if (tier.dust > 0) {
      const n = tier.dust;
      const pos = new Float32Array(n * 3);
      const seed = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        pos[i * 3] = Math.random() - 0.5;
        pos[i * 3 + 1] = Math.random() - 0.5;
        pos[i * 3 + 2] = Math.random();
        seed[i * 3] = Math.random() * 2 - 1;
        seed[i * 3 + 1] = Math.random();
        seed[i * 3 + 2] = Math.random();
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('aSeed', new THREE.BufferAttribute(seed, 3));
      this.dustUniforms = {
        uTime: this.uniforms.uTime,
        uColor: { value: LIGHT_COLOR },
        uCamWorld: { value: new THREE.Vector3() },
        uRay: { value: this.axisWorld },
        uSpread: { value: 0.1 },
        uPower: { value: 0 },
        uPxPerUnit: { value: 1 },
        uHeadInv: { value: this.inv },
        uCamLocal: { value: this.camLocal },
        uAlbedo: { value: albedo },
        uAspect: { value: FACE.aspect },
      };
      this.dust = new THREE.Points(
        geo,
        new THREE.ShaderMaterial({
          vertexShader: dustVertex,
          fragmentShader: dustFragment,
          uniforms: this.dustUniforms,
          depthTest: false,
          depthWrite: false,
          transparent: true,
          blending: THREE.AdditiveBlending,
        }),
      );
      this.dust.frustumCulled = false;
      this.dust.renderOrder = 8;
      this.root.add(this.dust);
    }
  }

  // viewW/viewH: size of the view at z = 0 in world units, pixelH: drawing buffer height
  layout(viewW, viewH, camera, pixelH, dpr) {
    this.view.w = viewW;
    this.view.h = viewH;
    const s = viewH * LIGHT.cover;
    const faceW = s * FACE.aspect;
    const pinnedLeft = -viewW / 2 + faceW / 2 - faceW * 0.008; // flush with the left edge of the screen
    const centred = -0.02 * faceW; // screens narrower than the face: frame both eyes, the nose and the mouth
    const x = Math.min(pinnedLeft, centred);
    this.scale = s;
    this.base.set(x, 0, 0);
    this.head.position.copy(this.base);
    this.head.scale.setScalar(s);
    this.camRest.set((camera.position.x - x) / s, camera.position.y / s, camera.position.z / s);

    this.sweat.fallUniforms.uPxPerUnit.value = (s * pixelH) / viewH;
    if (this.dust) {
      this.dust.scale.set(viewW * 1.1, viewH * 1.1, s * 0.9);
      this.dust.position.set(0, 0, s * 0.05);
      this.dustUniforms.uPxPerUnit.value = dpr;
      this.dustUniforms.uSpread.value = (LIGHT.radius * s) / camera.position.z;
    }
    if (!this.pointer.seen) this.lightWorld.set(x, 0.1 * s, LIGHT.height * s);
  }

  setPointer(ndcX, ndcY, touch) {
    const p = this.pointer;
    if (!p.seen && p.idle > 0.9) p.jump = true; // the torch comes on where the pointer is, it does not fly in
    p.x = ndcX;
    p.y = ndcY;
    p.seen = true;
    p.touch = touch;
  }

  // gone: the pointer has left the page. A lifted finger always counts as gone.
  releasePointer(gone = false) {
    if (gone || this.pointer.touch) this.pointer.seen = false;
  }

  // distance of a photo pixel from her outline (0 on her), also beyond the borders of the photo
  #outside(x, y) {
    const { d, w, h } = this.outline;
    const cx = clamp(x, 0, FACE.width - 0.01);
    const cy = clamp(y, 0, FACE.height - 0.01);
    const fx = clamp(cx / OUT_STEP - 0.5, 0, w - 1.001);
    const fy = clamp(cy / OUT_STEP - 0.5, 0, h - 1.001);
    const ix = fx | 0;
    const iy = fy | 0;
    const tx = fx - ix;
    const ty = fy - iy;
    const i = iy * w + ix;
    const inside = (d[i] * (1 - tx) + d[i + 1] * tx) * (1 - ty) + (d[i + w] * (1 - tx) + d[i + w + 1] * tx) * ty;
    return inside + Math.hypot(x - cx, y - cy);
  }

  update(dt, time, camera, renderer) {
    dt = Math.min(dt, 0.1);
    const s = this.scale;
    const u = this.uniforms;
    u.uTime.value = time;
    this.reveal = Math.min(1, this.reveal + dt / 1.6);
    const reveal = this.reveal * this.reveal * (3 - 2 * this.reveal);
    u.uReveal.value = reveal;

    // ---- the lamp is held in front of the face, on the line of sight through the pointer
    const p = this.pointer;
    p.idle = damp(p.idle, p.seen ? 0 : 1, p.seen ? 5 : 1.4, dt);
    const lit = this.hover ? 1 - p.idle : 1; // how far the torch is switched on
    const zL = LIGHT.height * s;
    this.tmp.set(p.x, p.y, 0.5).unproject(camera).sub(camera.position).normalize();
    this.lightTarget.copy(camera.position).addScaledVector(this.tmp, (zL - camera.position.z) / this.tmp.z);
    if (!this.hover && p.idle > 0.001) {
      // nobody is holding it: it wanders slowly over the face
      const ix = this.base.x + (0.02 + 0.2 * Math.sin(time * 0.37)) * s;
      const iy = (0.08 + 0.27 * Math.sin(time * 0.23 + 1.3)) * s;
      this.lightTarget.x += (ix - this.lightTarget.x) * p.idle;
      this.lightTarget.y += (iy - this.lightTarget.y) * p.idle;
    }
    const jumped = p.jump;
    if (p.jump) {
      p.jump = false;
      this.lightWorld.x = this.lightTarget.x;
      this.lightWorld.y = this.lightTarget.y;
    }
    if (p.seen || !this.hover) {
      this.lightWorld.x = damp(this.lightWorld.x, this.lightTarget.x, 18, dt);
      this.lightWorld.y = damp(this.lightWorld.y, this.lightTarget.y, 18, dt);
    }
    this.lightWorld.z = zL;
    this.axisWorld.copy(this.lightWorld).sub(camera.position).normalize();
    this.spotWorld.copy(camera.position).addScaledVector(this.axisWorld, -camera.position.z / this.axisWorld.z);

    // ---- the torch shows only on her: pointed into the dark beside her, it goes out
    const away = this.#outside(
      ((this.spotWorld.x - this.base.x) / s / FACE.aspect + 0.5) * FACE.width,
      (0.5 - (this.spotWorld.y - this.base.y) / s) * FACE.height,
    );
    const on = 1 - smooth(OFF_NEAR, OFF_FAR, away);
    this.onHer = jumped ? on : damp(this.onHer, on, 14, dt);
    const power = reveal * lit * lit * (3 - 2 * lit) * this.onHer;
    this.beam.y = power;

    // ---- the head turns a little towards the light and breathes
    const rel = this.tmp.copy(this.spotWorld).sub(this.base).divideScalar(s);
    const yaw = clamp((rel.x - 0.05) * 0.12, -0.045, 0.06) * lit;
    const pitch = clamp(-(rel.y - 0.05) * 0.09, -0.035, 0.035) * lit;
    const breath = Math.sin(time * 1.25);
    this.head.rotation.y = damp(this.head.rotation.y, yaw, 2.2, dt);
    this.head.rotation.x = damp(this.head.rotation.x, pitch + breath * 0.003, 2.2, dt);
    this.head.rotation.z = Math.sin(time * 0.31) * 0.0025;
    this.head.position.y = this.base.y + breath * 0.0018 * s;
    this.head.updateMatrixWorld(true);

    // ---- lamp, beam and camera in the face's local space
    this.inv.copy(this.head.matrixWorld).invert();
    this.lightLocal.copy(this.lightWorld).applyMatrix4(this.inv);
    this.camLocal.copy(camera.position).applyMatrix4(this.inv);
    this.axisLocal.copy(this.axisWorld).transformDirection(this.inv);
    this.spotLocal.copy(this.spotWorld).applyMatrix4(this.inv);

    // ---- eyes follow the lamp; pupils close when it shines into them
    let glare = 0;
    for (let i = 0; i < FACE.eyes.length; i++) {
      const e = FACE.eyes[i];
      const st = this.eyes[i];
      const ex = (e.cx / FACE.width - 0.5) * FACE.aspect;
      const ey = e.cy / FACE.height - 0.5;
      const gx = this.lightLocal.x - ex;
      const gy = this.lightLocal.y - ey;
      const gz = this.lightLocal.z - 0.02;
      const gl = Math.hypot(gx, gy, gz) || 1;
      if (time > st.next) {
        // micro-saccades: living eyes never hold perfectly still
        st.jx = (Math.random() - 0.5) * 0.9;
        st.jy = (Math.random() - 0.5) * 0.6;
        st.next = time + 0.4 + Math.random() * 1.6;
      }
      // with the torch off she looks ahead, as in the photo
      const tx = clamp((gx / gl) * e.rx * 0.75 * lit + st.jx, e.lim[0], e.lim[1]);
      const ty = clamp((gy / gl) * e.ry * 0.6 * lit + st.jy, e.lim[2], e.lim[3]);
      st.x = damp(st.x, tx, 14, dt);
      st.y = damp(st.y, ty, 14, dt);

      // how much of the beam lands on this eye
      const fx = ex - this.lightLocal.x;
      const fy = ey - this.lightLocal.y;
      const fz = 0.02 - this.lightLocal.z;
      const along = fx * this.axisLocal.x + fy * this.axisLocal.y + fz * this.axisLocal.z;
      const lat = Math.hypot(fx - this.axisLocal.x * along, fy - this.axisLocal.y * along, fz - this.axisLocal.z * along);
      const shone = along > 0 ? beamCore((lat / along) * COT_HALF) * power : 0;
      glare = Math.max(glare, shone);
      // exponent of the iris stretch: 1 is the pupil as photographed, below it is tighter
      const pupil = 1.08 - 0.24 * shone + Math.sin(time * 2.3 + i) * 0.006;
      st.pupil = damp(st.pupil, pupil, pupil < st.pupil ? 6 : 1.3, dt);
      u.uGaze.value[i].set(st.x, st.y, st.pupil, 0);
    }

    // ---- blinking: every few seconds, and as a reflex when the beam swings onto an eye
    const b = this.blink;
    if (b.t < 0 && (time > b.next || (glare > 0.8 && b.glare <= 0.8 && time > b.last + 1.2))) b.t = 0;
    b.glare = glare;
    if (b.t >= 0) {
      b.t += dt;
      const closing = b.t / 0.075; // shuts fast, opens slower
      const opening = (b.t - 0.11) / 0.19;
      u.uBlink.value = closing < 1 ? closing * closing : opening < 0 ? 1 : opening < 1 ? 1 - opening * opening * (3 - 2 * opening) : 0;
      if (opening >= 1) {
        b.t = -1;
        b.last = time;
        b.next = time + (Math.random() < 0.18 ? 0.22 : 2.6 + Math.random() * 4.4); // now and then a double blink
      }
    }

    // ---- sweat: the skin under the lamp is warm
    const halfW = FACE.aspect / 2;
    const onFace = smooth(halfW + 0.12, halfW - 0.1, Math.abs(this.spotLocal.x)) * smooth(0.6, 0.4, Math.abs(this.spotLocal.y));
    this.heat.x = (this.spotLocal.x / FACE.aspect + 0.5) * FACE.width;
    this.heat.y = (0.5 - this.spotLocal.y) * FACE.height;
    this.heat.heat = onFace * (this.hover ? 1 : 1 - 0.5 * p.idle) * power;
    this.sweat.update(dt, this.heat);
    this.sweat.writeFalls(this.camRest);
    this.sweat.render(renderer, dt);

    if (this.dust) {
      this.dustUniforms.uCamWorld.value.copy(camera.position);
      this.dustUniforms.uPower.value = power;
    }
  }

  dispose() {
    this.sweat.dispose();
    this.face.geometry.dispose();
    this.face.material.dispose();
    if (this.dust) {
      this.dust.geometry.dispose();
      this.dust.material.dispose();
    }
  }
}
