'use client';

import { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { useFrame, useLoader, useThree } from '@react-three/fiber';
import { FACE } from './config';
import { FaceRig } from './FaceRig';
import { readFlow } from './SweatSim';

// Thin React shell around FaceRig: loads the textures, forwards the pointer and
// the viewport, and ticks the rig once per frame.
export default function FaceScene({ tier }) {
  'use no memo';
  const [albedo, normal, data, beads, iris] = useLoader(THREE.TextureLoader, [
    FACE.assets.albedo,
    FACE.assets.normal,
    FACE.assets.data,
    FACE.assets.beads,
    FACE.assets.iris,
  ]);
  const flowImage = useLoader(THREE.ImageLoader, FACE.assets.flow);
  const gl = useThree((s) => s.gl);
  const camera = useThree((s) => s.camera);
  const size = useThree((s) => s.size);
  const viewport = useThree((s) => s.viewport);

  const rig = useMemo(
    () => new FaceRig({ tier, albedo, normal, data, beads, iris, flow: readFlow(flowImage) }),
    [tier, albedo, normal, data, beads, iris, flowImage],
  );
  useEffect(() => {
    if (process.env.NODE_ENV !== 'production') {
      window.__faceRig = rig; // handy while tuning
      window.__faceStage = { gl, camera };
    }
    return () => rig.dispose();
  }, [rig, gl, camera]);

  useEffect(() => {
    rig.layout(viewport.width, viewport.height, camera, size.height * viewport.dpr, viewport.dpr);
  }, [rig, camera, size.height, viewport.width, viewport.height, viewport.dpr]);

  useEffect(() => {
    const el = gl.domElement;
    const move = (e) => {
      const r = el.getBoundingClientRect();
      if (!r.width || !r.height) return;
      rig.setPointer(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2, e.pointerType === 'touch');
    };
    const up = () => rig.releasePointer();
    const gone = () => rig.releasePointer(true);
    const root = document.documentElement;
    root.addEventListener('pointerleave', gone, { passive: true }); // the mouse has left the page: the torch goes out
    window.addEventListener('pointermove', move, { passive: true });
    window.addEventListener('pointerdown', move, { passive: true });
    window.addEventListener('pointerup', up, { passive: true });
    window.addEventListener('pointercancel', up, { passive: true });
    return () => {
      root.removeEventListener('pointerleave', gone);
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerdown', move);
      window.removeEventListener('pointerup', up);
      window.removeEventListener('pointercancel', up);
    };
  }, [rig, gl]);

  useFrame((state, delta) => rig.update(delta, state.clock.elapsedTime, state.camera, state.gl));

  return <primitive object={rig.root} />;
}
