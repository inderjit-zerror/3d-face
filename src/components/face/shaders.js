// GLSL for the face relief, the sweat layer and the torch.
// Everything is lit in the face's local space: x right, y up, z towards the viewer,
// one unit = the height of the face.

import { BEAD_MAX } from './faceData';

const COMMON = /* glsl */ `
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
// interleaved gradient noise: a stable per-pixel dither pattern
float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}
vec3 toLinear(vec3 c) {
  return mix(c / 12.92, pow((max(c, 0.0) + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}
vec3 toSRGB(vec3 c) {
  c = max(c, 0.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
// The torch throws a cone of light. rho is the distance from its axis in beam radii.
// beam.x: cotangent of the half angle, beam.z: how far the lamp is from the face plane.
// The cone opens only a third as fast as a true one, so the pool does not jump in
// brightness where the relief steps back (nose against the far cheek).
float beamRho(vec3 fromLamp, vec3 axis, vec3 beam) {
  float along = dot(fromLamp, axis);
  return along > 0.0 ? length(fromLamp - axis * along) / mix(beam.z, along, 0.35) * beam.x : 99.0;
}
// beyond this many radii the torch gives no light at all
#define BEAM_REACH 3.0
float beamFade(float rho) {
  return 1.0 - smoothstep(1.8, BEAM_REACH, rho);
}
// Full strength in the middle, then a bell that thins out evenly all the way: on screen
// the pool of light has no rim, it just gets weaker.
float beamCore(float rho) {
  float r2 = rho * rho;
  return (0.86 * exp(-1.15 * r2 * r2 / (r2 + 0.09)) + 0.14 * exp(-0.36 * r2)) * beamFade(rho);
}
// mirror-like glints still catch the lamp where the skin has already gone dim
float beamGlint(float rho) {
  float r2 = rho * rho;
  return (0.6 * exp(-1.15 * r2 * r2 / (r2 + 0.09)) + 0.4 * exp(-0.42 * r2)) * beamFade(rho);
}
// film grain of one grey level, so that slow gradients do not band; none where there is nothing
vec3 grain(vec3 c, vec2 frag, float time) {
  return c + (hash12(frag + fract(time) * 61.0) - 0.5) * (1.5 / 255.0) * min(max(c.r, max(c.g, c.b)) * 255.0, 1.0);
}
// Her shoulder runs out of the photo on the right: there she sinks into the dark
// instead of ending in a line. (Squared, so that it also ends softly to the eye.)
float shoulderFade(vec2 uv) {
  float f = smoothstep(0.0, 0.22, 1.0 - uv.x);
  return mix(f * f, 1.0, smoothstep(0.15, 0.26, uv.y));
}
`;

/* ------------------------------------------------------------------ face */

export const faceVertex = /* glsl */ `
uniform sampler2D uData;
uniform float uZScale;
uniform float uZMid;
uniform vec3 uCamRest;
varying vec2 vUv;
varying vec3 vPos;

void main() {
  vUv = uv;
  float dz = (texture2D(uData, uv).r - uZMid) * uZScale;
  // Push each vertex along the ray of the resting camera, so the relief projects
  // exactly onto the photo while it is at rest and only parallaxes once it turns.
  vec3 p = vec3(uCamRest.xy + (position.xy - uCamRest.xy) * (1.0 - dz / uCamRest.z), dz);
  vPos = p;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}
`;

// Inside the core of the beam the output is the photo itself, pixel for pixel: the
// lighting below is written as the *difference* to the light the photo was taken in.
export const faceFragment = /* glsl */ `
uniform sampler2D uAlbedo; // the photo; its alpha is the matte that lifts her off the backdrop
uniform sampler2D uNormal;
uniform sampler2D uData;   // R depth, G a coarse matte (wider than she is), B eye signed distance
uniform sampler2D uBeads;  // the photographed sweat beads on their own (sqrt of linear light)
uniform sampler2D uIris;   // 4 sprites in a row: iris L, iris R, their alphas
uniform sampler2D uDrops;  // R height of the drops, G wet film, B their bead highlight, A their size
uniform vec3 uLightPos;
uniform vec3 uBeamAxis;    // from the lamp towards the face
uniform vec3 uCamPos;
uniform vec3 uLightColor;
uniform vec3 uBeadTint;
uniform vec3 uBeam;        // cotangent of the half angle, power, distance of the lamp
uniform float uShade;
uniform float uAmbient;
uniform float uTime;
uniform float uZScale;
uniform float uZMid;
uniform float uZTop;
uniform float uAspect;
uniform float uDropSlope;
uniform float uSdfRange;
uniform float uEyeSplit;
uniform float uReveal;
uniform vec2 uDropTexel;
uniform vec2 uSize;
uniform vec4 uEye[2];      // iris centre (px, y up), iris radii
uniform vec4 uGaze[2];     // iris offset (px), pupil exponent
uniform vec4 uIrisRect[2]; // sprite rectangle in px (y up): left, bottom, width, height
uniform vec2 uLidSpan[2];  // x of the two corners of each eye opening (px)
uniform float uLidCurve[36]; // per eye: 9 heights along the upper lid, then 9 along the lower (px, y up)
uniform float uBlink;      // 0 open .. 1 closed
varying vec2 vUv;
varying vec3 vPos;

${COMMON}

float lidAt(int base, float t) {
  float f = clamp(t, 0.0, 1.0) * 8.0;
  int i = int(min(f, 7.0));
  return mix(uLidCurve[base + i], uLidCurve[base + i + 1], f - float(i));
}

float reliefZ(vec2 uv) {
  return (texture2D(uData, uv).r - uZMid) * uZScale;
}

// Soft shadow by marching the depth relief towards the lamp.
float castShadow(vec3 p, vec3 lightPos, float jitter) {
#if SHADOW_STEPS > 0
  vec3 toL = lightPos - p;
  float lenL = length(toL);
  float tTop = (uZTop - p.z) / max(toL.z, 1e-4);
  float tMax = clamp(min(tTop, 0.42 / max(length(toL.xy), 1e-4)), 0.0, 1.0);
  float occ = 0.0;
  for (int i = 0; i < SHADOW_STEPS; i++) {
    float t = tMax * (float(i) + jitter) / float(SHADOW_STEPS);
    vec3 q = p + toL * t;
    float h = reliefZ(q.xy / vec2(uAspect, 1.0) + 0.5);
    occ = max(occ, (h - q.z - 0.012) / (t * lenL + 0.05));
  }
  return 1.0 - smoothstep(0.05, 1.1, occ);
#else
  return 1.0;
#endif
}

void main() {
  // ---- blink: the edge of the upper lid comes down to the lower one, column by column.
  // The skin between it and the brow stretches to follow; the eyeball stays where it is.
  vec2 uv = vUv;
  if (uBlink > 0.001) {
    vec2 p0 = vUv * uSize;
    int e = p0.x < uEyeSplit ? 0 : 1;
    vec2 span = e == 0 ? uLidSpan[0] : uLidSpan[1];
    float t = (p0.x - span.x) / (span.y - span.x);
    if (t > 0.0 && t < 1.0) {
      float up = lidAt(e * 18, t);
      float travel = max(up - lidAt(e * 18 + 9, t), 0.0) * uBlink;
      float above = p0.y - (up - travel);                  // height over the lid edge as it is now
      if (above >= 0.0) uv.y += travel * max(1.0 - above / (52.0 + travel), 0.0) / uSize.y;
    }
  }
  // The torch shows only on her. Around her there is nothing for its light to fall on:
  // the backdrop of the photo stays black wherever the pointer is.
  vec3 data = texture2D(uData, uv).rgb;
  if (data.g < 0.004) {
    gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  // ---- moving sweat: a height field of drops, the wet film they leave, their highlight
  vec4 dr = texture2D(uDrops, uv);
  float hR = texture2D(uDrops, uv + vec2(uDropTexel.x, 0.0)).r;
  float hU = texture2D(uDrops, uv + vec2(0.0, uDropTexel.y)).r;
  vec2 dG = vec2(hR - dr.r, hU - dr.r) * uDropSlope;
  float drop = smoothstep(0.0, 0.03, dr.r);
  float wet = dr.g;
  // A drop is a small lens. It throws the light that falls on it towards its middle, so its
  // rim is darker than the skin around it and its middle brighter: that is what gives a
  // running drop its body. The small beads stay the specks they are in the photo.
  float big = smoothstep(0.3, 0.6, dr.a);
  float rimT = smoothstep(0.35, 1.05, length(dG));
  float body = 1.0 + drop * big * (0.2 * (1.0 - rimT) - 0.4 * rimT);

  // ---- the photo, and the beads of sweat that are in it
  vec2 uvR = uv + dG * uDropTexel * 3.0;                 // and it shifts what lies under it
  vec4 base = texture2D(uAlbedo, uvR);
  vec3 albedo = base.rgb;
  vec3 bd = texture2D(uBeads, uvR).rgb;
  float wipe = smoothstep(0.03, 0.3, wet);
  albedo = max(albedo - bd * bd * ${BEAD_MAX.toFixed(3)} * wipe, 0.0);     // a passing drop swallows them; they bead up again as the trail dries
  albedo += dr.b * dr.b * ${BEAD_MAX.toFixed(3)} * uBeadTint;             // a drop on the move carries the highlight of a real one
  albedo *= (1.0 - 0.12 * wet * (1.0 - drop)) * body;    // wet skin is a touch darker
  float gloss = smoothstep(0.55, 0.95, wet);             // the middle of a fresh trail still shines

  float z = (data.r - uZMid) * uZScale;
  vec3 P = vec3(vPos.xy, z);
  vec3 Lv = uLightPos - P;
  float rho = beamRho(-Lv, uBeamAxis, uBeam);
  float beam = beamCore(rho) * uBeam.y;
  float glintBeam = beamGlint(rho) * uBeam.y;

  // ---- eyes: the photo holds blank eyeballs; her real irises are sprites that can turn
  float sd = (data.b - 0.5) * 2.0 * uSdfRange;
  float eyeK = smoothstep(-0.6, 1.1, sd);
  float eyeEdge = smoothstep(-2.5, -0.3, sd) * (1.0 - smoothstep(1.2, 4.5, sd)); // lid margin: no highlights here
  vec3 nEye = vec3(0.0, 0.0, 1.0);
  if (eyeK > 0.002) {
    vec2 px = vUv * uSize;
    bool isL = px.x < uEyeSplit;
    vec4 E = isL ? uEye[0] : uEye[1];
    vec4 Gz = isL ? uGaze[0] : uGaze[1];
    vec4 Rc = isL ? uIrisRect[0] : uIrisRect[1];
    vec2 c = (px - Gz.xy - E.xy) / E.zw;                 // iris space: the limbus is the unit circle
    float r = length(c);
    vec2 cs = r < 1.0 ? c * pow(max(r, 1e-3), Gz.z - 1.0) : c; // pupil opens and closes by stretching the iris
    vec2 suv = clamp((E.xy + cs * E.zw - Rc.xy) / Rc.zw, vec2(0.004), vec2(0.996));
    float slot = isL ? 0.0 : 1.0;
    vec3 ic = toLinear(texture2D(uIris, vec2((slot + suv.x) * 0.25, suv.y)).rgb);
    float ia = texture2D(uIris, vec2((slot + 2.0 + suv.x) * 0.25, suv.y)).r;
    albedo = mix(albedo, ic, ia * eyeK);

    vec2 ec = (px - E.xy) / (E.z * 2.1);
    vec3 nBall = normalize(vec3(ec, sqrt(max(1.0 - dot(ec, ec), 0.08))));
    vec3 nCornea = normalize(vec3(c * 0.9 + Gz.xy / E.zw * 0.45, 1.0));
    nEye = normalize(mix(nBall, nCornea, 1.0 - smoothstep(0.85, 1.3, r)));
  }

  vec3 col = vec3(0.0);
  if (rho < BEAM_REACH) {
    vec3 n = normalize(texture2D(uNormal, uv).xyz * 2.0 - 1.0);
    vec3 nW = normalize(vec3(n.xy * (1.0 - 0.6 * drop) - dG, n.z));  // water surface
    n = normalize(mix(n, nEye, eyeK));
    nW = normalize(mix(nW, nEye, eyeK));

    vec3 L = normalize(Lv);
    vec3 V = normalize(uCamPos - P);
    float sh = mix(1.0, castShadow(vec3((vUv - 0.5) * vec2(uAspect, 1.0), z), uLightPos, ign(gl_FragCoord.xy)), 0.6);

    // The photo was lit from the front. Only what the torch changes about that is added:
    // facets turned towards the lamp gain light, those turned away lose it.
    float lit = clamp(1.0 + uShade * (dot(n, L) + dot(n, uBeamAxis)), 0.45, 1.35);
    float caustic = clamp(dot(dG, L.xy), -0.35, 1.6) * drop;         // light focused through a drop
    col = albedo * uLightColor * lit * sh * (1.0 + 0.4 * caustic) * beam;

    vec3 Hv = normalize(L + V);
    vec3 H0 = normalize(V - uBeamAxis);
    float ndh = clamp(dot(nW, Hv), 0.0, 1.0);
    float ndh0 = clamp(dot(nW, H0), 0.0, 1.0);
    // skin in a fold is dark because little light reaches it: no gloss there either
    float skinK = smoothstep(0.05, 0.3, dot(albedo, vec3(0.30, 0.55, 0.15))) * (1.0 - eyeK);
    float sheen = max(pow(ndh, 22.0) - pow(ndh0, 22.0), 0.0) * 0.1 * skinK; // skin turned towards the lamp gains a sheen
    // every bead in the photo is a little dome: it mirrors the lamp as a point that wanders over it
    vec2 bG = vec2(texture2D(uBeads, uvR + vec2(1.0 / uSize.x, 0.0)).g, texture2D(uBeads, uvR + vec2(0.0, 1.0 / uSize.y)).g) - bd.g;
    float ndhB = clamp(dot(normalize(vec3(n.xy - bG * 2.6, n.z)), Hv), 0.0, 1.0);
    float beadSpec = pow(ndhB, 110.0) * 2.2 * smoothstep(0.12, 0.55, bd.g) * (1.0 - wipe) * (1.0 - drop);
    // the lamp mirrored in a drop: a hard point, and around it the soft shine of the water
    float dropSpec = (pow(ndh, 320.0) * 7.0 + pow(ndh, 44.0) * 0.45 * (0.3 + 0.7 * big)) * drop * smoothstep(0.03, 0.22, dr.r);
    // A fresh trail glistens. Water lies over pores and fine creases, so the shine is
    // broken up by them: whatever is finer than a few pixels in the photo stands out.
    float filmSpec = 0.0;
    if (gloss > 0.01) {
      vec3 soft = textureLod(uAlbedo, uvR, 3.0).rgb;
      float fine = dot(albedo - soft, vec3(0.3, 0.55, 0.15)) / max(dot(soft, vec3(0.3, 0.55, 0.15)), 0.05);
      filmSpec = pow(ndh, 40.0) * 0.17 * clamp(1.0 + fine * 9.0, 0.2, 3.5) * gloss * (1.0 - drop);
    }
    float eyeSpec = (pow(ndh, 800.0) * 5.0 + pow(ndh, 40.0) * 0.05) * eyeK;
    col += uLightColor * (1.0 - eyeEdge) * sh * (beam * sheen + glintBeam * ((beadSpec + filmSpec) * (1.0 - eyeK) + dropSpec + eyeSpec));
  }

  // ---- the dark: a trace of cold light so she is only just there
  float lum = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
  col += mix(vec3(lum), albedo, 0.5) * vec3(0.62, 0.76, 1.0) * uAmbient * (1.0 - min(beam, 1.0)) * (1.0 - 0.45 * eyeK);

  // the outermost pixels of the photo are kept off screen; this only hides them while the head moves
  float edge = smoothstep(0.0, 0.012, vUv.x) * smoothstep(0.0, 0.008, vUv.y) * smoothstep(0.0, 0.008, 1.0 - vUv.y);
  float her = base.a * shoulderFade(vUv);                // how much of this pixel she covers
  col *= her * edge * uReveal;

  // Everything up to 0.92 passes untouched, so lit skin is the photo; only glints roll off.
  col = min(col, 0.92) + 0.08 * (1.0 - exp(-max(col - 0.92, 0.0) * 12.5));
  gl_FragColor = vec4(grain(toSRGB(col), gl_FragCoord.xy, uTime), 1.0);
}
`;

/* ------------------------------------------------------- sweat buffer */

export const fullscreenVertex = /* glsl */ `
void main() {
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

// Subtracted from the sweat buffer every frame: clears the drops, dries the film.
export const fadeFragment = /* glsl */ `
uniform vec4 uFade;
void main() {
  gl_FragColor = uFade;
}
`;

export const stampVertex = /* glsl */ `
attribute vec4 aDrop;  // x, y (photo px, y down), radius (px), height scale
attribute vec4 aSrc;   // the real bead this drop is a copy of: x, y, radius (px; 0 = none), gain
attribute vec4 aDir;   // direction of travel (photo space), stretch, wetness of the film it leaves
uniform vec2 uSize;
uniform float uScale;
varying float vRadius;
varying float vHeight;
varying vec4 vSrc;
varying vec4 vDir;

void main() {
  vRadius = aDrop.z;
  vHeight = aDrop.w;
  vSrc = aSrc;
  vDir = aDir;
  gl_Position = vec4(aDrop.x / uSize.x * 2.0 - 1.0, 1.0 - aDrop.y / uSize.y * 2.0, 0.0, 1.0);
  gl_PointSize = max(2.0, aDrop.z * 2.5 * (1.0 + aDir.z) * uScale);
}
`;

export const stampFragment = /* glsl */ `
uniform sampler2D uBeads;
uniform vec2 uSize;
uniform float uHMax;
uniform float uRMax;
varying float vRadius;
varying float vHeight;
varying vec4 vSrc;
varying vec4 vDir;

void main() {
  vec2 pc = (gl_PointCoord * 2.0 - 1.0) * 1.25 * (1.0 + vDir.z); // in drop radii, y down like the photo
  // A drop on the move is a teardrop: drawn out and narrowed behind. Fold that back
  // into the round drop it is at rest.
  vec2 side = vec2(-vDir.y, vDir.x);
  float a = dot(pc, vDir.xy);
  float back = clamp(-a / (1.0 + vDir.z), 0.0, 1.0);             // 0 at the front, 1 at the tip of the tail
  vec2 pe = vec2(a < 0.0 ? a / (1.0 + vDir.z) : a, dot(pc, side) / (1.0 - 0.55 * back * min(vDir.z * 2.5, 1.0)));
  float rho2 = dot(pe, pe);
  if (rho2 > 1.5625) discard;
  // spherical cap with a ~50 degree contact angle, in units of the radius
  float cap = max(sqrt(max(1.704 - rho2, 0.0)) - 0.8391, 0.0) * (1.0 - 0.9 * smoothstep(0.0, 1.0, back) * min(vDir.z * 2.5, 1.0));
  // the film it leaves: damp skin as wide as the drop, and a wetter line down the middle
  float film = (1.0 - 0.5 * smoothstep(0.65, 1.45, rho2) - 0.5 * smoothstep(0.2, 0.56, rho2)) * vDir.w;
  // the highlight: the patch of the photo around a real bead, scaled to this drop. It
  // stays with the round head; the tail is clear water.
  vec2 sp = (vSrc.xy + pc * vSrc.z) / uSize;
  float hl = texture2D(uBeads, vec2(sp.x, 1.0 - sp.y)).g * (1.0 - smoothstep(0.85, 1.56, dot(pc, pc))) * vSrc.w;
  gl_FragColor = vec4(cap * vRadius * vHeight / uHMax, film, hl, vRadius / uRMax);
}
`;

/* ------------------------------------------- drops falling off the face */

export const fallVertex = /* glsl */ `
attribute vec3 aInfo;  // radius (local units), stretch, alpha
uniform vec3 uLightPos;
uniform vec3 uBeamAxis;
uniform vec3 uBeam;
uniform float uPxPerUnit;
varying float vGlow;
varying float vStretch;
varying vec2 vToLight;

${COMMON}

void main() {
  vec3 fromLamp = position - uLightPos;
  vGlow = beamGlint(beamRho(fromLamp, uBeamAxis, uBeam)) * uBeam.y * aInfo.z;
  vToLight = normalize(-fromLamp.xy + 1e-4);
  vStretch = aInfo.y;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  gl_PointSize = max(2.0, aInfo.x * 2.0 * (1.0 + aInfo.y) * uPxPerUnit);
}
`;

export const fallFragment = /* glsl */ `
uniform vec3 uLightColor;
varying float vGlow;
varying float vStretch;
varying vec2 vToLight;

void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  p.y = -p.y;
  p.x *= 1.0 + vStretch;                       // the sprite is taller than the drop is wide
  float r = length(p);
  float body = 1.0 - smoothstep(0.55, 1.0, r);
  vec2 hp = p - vToLight * 0.4;
  float spec = exp(-dot(hp, hp) * 30.0);       // the lamp, mirrored on the side that faces it
  // clear water: the light that went through gathers as a thin crescent on the far side
  float rim = smoothstep(0.4, 0.78, r) * (1.0 - smoothstep(0.78, 1.0, r)) * max(dot(p, -vToLight) / max(r, 1e-3), 0.0);
  gl_FragColor = vec4(uLightColor * (body * 0.025 + rim * 0.2 + spec * 0.85) * vGlow, 1.0);
}
`;

/* ------------------------------------------------- dust in the beam */

// Motes that drift in front of her and light up in the beam. In front of the dark they
// stay unseen: off the model the torch must not show at all.

export const dustVertex = /* glsl */ `
attribute vec3 aSeed;
uniform float uTime;
uniform vec3 uCamWorld;
uniform vec3 uRay;        // from the camera through the pointer
uniform float uSpread;    // beam radius per unit of distance along the ray
uniform float uPower;
uniform float uPxPerUnit;
uniform mat4 uHeadInv;    // world -> the face's local space
uniform vec3 uCamLocal;   // the camera in that space
uniform sampler2D uAlbedo; // its alpha is her outline
uniform float uAspect;
varying float vGlow;

${COMMON}

void main() {
  vec3 p = position;
  p.x += sin(uTime * 0.11 * aSeed.x + aSeed.y * 6.28) * 0.10;
  p.y += mod(uTime * 0.012 * (0.4 + aSeed.z), 1.0) * 0.4 - 0.2 + cos(uTime * 0.09 + aSeed.x * 9.0) * 0.05;
  vec4 wp = modelMatrix * vec4(p, 1.0);
  vec3 d = wp.xyz - uCamWorld;
  float along = dot(d, uRay);
  float rho = length(d - uRay * along) / max(along * uSpread, 1e-4);
  // is she behind this mote, as seen from the camera?
  vec3 lp = (uHeadInv * wp).xyz;
  vec3 lr = lp - uCamLocal;
  vec2 fuv = vec2((uCamLocal.x - lr.x * (uCamLocal.z / lr.z)) / uAspect + 0.5, uCamLocal.y - lr.y * (uCamLocal.z / lr.z) + 0.5);
  float inside = step(abs(fuv.x - 0.5), 0.5) * step(abs(fuv.y - 0.5), 0.5);
  float her = smoothstep(0.7, 1.0, texture2D(uAlbedo, clamp(fuv, 0.0, 1.0)).a) * shoulderFade(fuv) * inside;
  vGlow = exp(-rho * rho * 1.4) * uPower * (0.35 + 0.65 * aSeed.z) * her;
  gl_Position = projectionMatrix * viewMatrix * wp;
  gl_PointSize = (1.2 + 2.0 * aSeed.y) * uPxPerUnit;
}
`;

export const dustFragment = /* glsl */ `
uniform vec3 uColor;
varying float vGlow;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float a = exp(-dot(p, p) * 4.5);
  gl_FragColor = vec4(uColor * a * min(vGlow, 1.0) * 0.5, 1.0);
}
`;
