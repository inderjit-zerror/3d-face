'use client';

import { Suspense, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { detectTier } from './config';
import FaceScene from './FaceScene';

const GL = { antialias: false, alpha: false, stencil: false, powerPreference: 'high-performance' };
const CAMERA = { fov: 22, position: [0, 0, 6], near: 0.5, far: 20 };
const SLOW_FPS = 42;
const STEP = 0.85; // each step down keeps this share of the resolution (72 % of the pixels)

// What the device can afford is only known in the browser: it reads as null on
// the server and while hydrating, and is worked out once after that.
let device = null;
const readDevice = () => {
  if (!device) {
    const tier = detectTier();
    const top = Math.max(tier.dpr[0], Math.min(window.devicePixelRatio || 1, tier.dpr[1]));
    // weak devices start a step down instead of finding out the hard way
    device = { tier, floor: tier.dpr[0], top: tier.name === 'low' ? top * STEP : top };
  }
  return device;
};
const neverChanges = () => () => {};
const onServer = () => null;
const dprAt = (d, steps) => Math.max(d.floor, Math.round(d.top * STEP ** steps * 20) / 20);

// How long the scene takes to draw, in ms. Reading a pixel back makes the GPU finish
// first, so this is the whole cost and not just the time to hand the work over.
const pixel = new Uint8Array(4);
function drawTime({ gl, scene, camera }) {
  const ctx = gl.getContext();
  ctx.readPixels(0, 0, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, pixel); // whatever is still queued does not count
  const start = performance.now();
  gl.render(scene, camera);
  ctx.readPixels(0, 0, 1, 1, ctx.RGBA, ctx.UNSIGNED_BYTE, pixel);
  return performance.now() - start;
}

// Watches the frame rate. After three slow seconds in a row it times a frame: only if
// drawing is what takes the time does it ask for a lower resolution. When something
// else holds the rate down (a 30 fps power-saving mode, a busy processor, a page
// still loading) fewer pixels would cost sharpness and buy nothing, so it lets it be.
function FrameWatch({ atFloor, onLower }) {
  const win = useRef({ time: 0, frames: 0, slow: 0, rest: 0 });
  useFrame((state, delta) => {
    const w = win.current;
    const dt = Math.min(delta, 0.25); // a tab coming back from a pause must not count as a slow second
    if (w.rest > 0) {
      w.rest -= dt;
      return;
    }
    w.time += dt;
    w.frames += 1;
    if (w.time < 1) return;
    const fps = w.frames / w.time;
    w.time = w.frames = 0;
    w.slow = fps < SLOW_FPS ? w.slow + 1 : 0;
    if (w.slow < 3) return;
    w.slow = 0;
    // drawing counts as the cause when it fills more than 30 % of the time between two frames
    if (!atFloor && Math.min(drawTime(state), drawTime(state)) > 300 / fps) onLower();
    else w.rest = 10;
  });
  return null;
}

// Full-screen stage: picks a quality tier for the device, lowers the render
// resolution if frames get slow, and stops rendering while out of sight.
export default function FaceCanvas({ className = '' }) {
  const wrap = useRef(null);
  const setup = useSyncExternalStore(neverChanges, readDevice, onServer);
  const [lowered, setLowered] = useState(0); // steps the resolution has been taken down
  const [active, setActive] = useState(true);

  useEffect(() => {
    const el = wrap.current;
    let onScreen = true;
    const sync = () => setActive(onScreen && !document.hidden);
    const io = new IntersectionObserver(([entry]) => {
      onScreen = entry.isIntersecting;
      sync();
    });
    io.observe(el);
    document.addEventListener('visibilitychange', sync);
    return () => {
      io.disconnect();
      document.removeEventListener('visibilitychange', sync);
    };
  }, []);

  return (
    <div ref={wrap} className={`relative h-dvh w-full touch-none overflow-hidden bg-black ${className}`}>
      {setup && (
        <Canvas flat dpr={dprAt(setup, lowered)} gl={GL} camera={CAMERA} frameloop={active ? 'always' : 'never'} onCreated={({ gl }) => gl.setClearColor(0x000000, 1)}>
          <FrameWatch atFloor={dprAt(setup, lowered + 1) === dprAt(setup, lowered)} onLower={() => setLowered((n) => n + 1)} />
          <Suspense fallback={null}>
            <FaceScene tier={setup.tier} />
          </Suspense>
        </Canvas>
      )}
    </div>
  );
}
