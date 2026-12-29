// Numbers that describe the face relief built from the source photo and the
// quality tiers of the experience. Sizes marked "px" are in photo pixels.

export const FACE = {
  width: 492, // source photo size in px
  height: 740,
  aspect: 492 / 740,
  zScale: 0.5, // relief depth for the full depth range, in units of face height
  zMid: 0.72, // depth value that sits on the mesh plane
  sdfRange: 12, // px encoded in the eye signed-distance channel (+-)
  eyeSplit: 290, // x that separates the two eyes
  // cx/cy: iris centre as photographed (y up), rx/ry: iris radii,
  // lim: how far the iris may travel [left, right, down, up] in px
  eyes: [
    { cx: 152.5, cy: 524, rx: 27.5, ry: 27.5, lim: [-5, 9, -4, 3.5] },
    { cx: 385, cy: 517, rx: 25, ry: 26, lim: [-4, 7, -3.5, 3] },
  ],
  assets: {
    albedo: '/face/albedo.webp', // the photo, eyeballs blanked
    normal: '/face/normal.webp',
    data: '/face/data.png', // R depth, G matte, B eye SDF
    beads: '/face/beads.webp', // the photographed sweat beads on their own
    iris: '/face/iris.png', // her irises as sprites: colour L, colour R, alpha L, alpha R
    flow: '/face/flow.png', // RG sweat flow direction, B sweat density (half res)
  },
};

// The torch. Lengths are in face heights.
export const LIGHT = {
  radius: 0.165, // radius of the lit pool on the face
  height: 0.5, // how far in front of the face the lamp is held
  color: [1, 1, 1], // white, so that what it lights is the photo untinted
  shade: 0.8, // how strongly the relief answers to the direction of the lamp
  ambient: 0.055, // what is left of her in the dark: little, but enough to tell that someone is there
  cover: 1.03, // face height / screen height; the crop edges of the photo stay just off screen
};

// dpr: [floor, cap] of the render resolution, segments: relief mesh, dropScale: sweat
// buffer texels per photo px, shadowSteps: samples of the relief shadow (0 = none)
export const TIERS = {
  high: { name: 'high', dpr: [0.6, 2], segments: [150, 226], dropScale: 2, beads: 120, runners: 18, shadowSteps: 10, dust: 80 },
  medium: { name: 'medium', dpr: [0.6, 1.5], segments: [110, 166], dropScale: 1.5, beads: 90, runners: 14, shadowSteps: 6, dust: 40 },
  low: { name: 'low', dpr: [0.5, 1], segments: [72, 108], dropScale: 1, beads: 60, runners: 10, shadowSteps: 0, dust: 0 },
};

// Cheap, synchronous guess of what the device can afford. The canvas also
// lowers its resolution at runtime if the frame rate drops (see FaceCanvas).
// ?quality=low|medium|high in the address forces a tier.
export function detectTier() {
  if (typeof window === 'undefined') return TIERS.medium;
  const forced = new URLSearchParams(window.location.search).get('quality');
  if (forced && TIERS[forced]) return TIERS[forced];

  const cores = navigator.hardwareConcurrency || 4;
  const memory = navigator.deviceMemory || 4;
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && window.innerWidth < 1024);

  let gpu = '';
  try {
    const gl = document.createElement('canvas').getContext('webgl');
    const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
    gpu = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
  } catch {
    /* renderer string is optional */
  }
  const weakGpu = /SwiftShader|llvmpipe|Software|Mali-4|Mali-T|Adreno \(TM\) [2-5]\d\d|PowerVR|Intel\(R\) HD Graphics [2-5]\d{3}|HD Graphics 4|GMA/i.test(gpu);

  if (weakGpu || cores <= 2 || memory <= 2) return TIERS.low;
  if (mobile || cores <= 4 || memory <= 4) return TIERS.medium;
  return TIERS.high;
}
