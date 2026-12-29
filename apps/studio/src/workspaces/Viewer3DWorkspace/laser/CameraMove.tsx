import { useThree } from "@react-three/fiber";
import { useEffect, useRef } from "react";
import { Vector3 } from "three";
import type { Framing } from "./framing";

/** The part of drei's OrbitControls this uses. */
interface Orbit {
  target: Vector3;
  update: () => void;
}

/** Puts the orbit camera to `to` when what it frames changes, and moves it
 * along when only the target moved, keeping the user's orbit. */
export function CameraMove({ to }: { to: Framing | null }) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as unknown as Orbit | null;
  const shown = useRef<Framing | null>(null);
  useEffect(() => {
    // Nothing to frame while a view loads: the next framing follows the last.
    if (!controls || !to || shown.current === to) return;
    const before = shown.current;
    shown.current = to;
    const target = new Vector3(...to.target);
    if (before?.key === to.key) {
      const by = target.clone().sub(new Vector3(...before.target));
      camera.position.add(by);
      controls.target.add(by);
    } else {
      camera.position.set(...to.eye);
      controls.target.copy(target);
    }
    controls.update();
  }, [to, camera, controls]);
  return null;
}
