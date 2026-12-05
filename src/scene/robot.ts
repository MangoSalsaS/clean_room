import * as THREE from 'three';
import { LAYERS } from '../config';
import { materials } from './materials';

function hideFromRobotCamera(root: THREE.Object3D): void {
  root.traverse((node) => {
    node.layers.set(LAYERS.overviewOnly);
  });
}

export function buildRobot(): THREE.Group {
  const robot = new THREE.Group();
  robot.name = 'robot';

  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.22, 16), materials.robot.clone());
  body.name = 'robot_body';
  body.position.y = 0.12;
  body.castShadow = true;

  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.12, 16, 12, 0, Math.PI * 2, 0, Math.PI / 2), materials.robot);
  dome.name = 'robot_dome';
  dome.position.y = 0.23;
  dome.castShadow = true;

  const marker = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.1, 8), materials.robotAccent);
  marker.name = 'robot_marker';
  marker.position.y = 0.36;

  const outline = new THREE.Mesh(
    new THREE.CylinderGeometry(0.2, 0.22, 0.04, 16),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6, emissive: 0x335577, emissiveIntensity: 0.4 }),
  );
  outline.name = 'robot_outline';
  outline.position.y = 0.02;

  const tray = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.03, 0.12), materials.robotAccent);
  tray.name = 'robot_tray';
  tray.position.set(0, 0.3, 0);

  const eyeMat = new THREE.MeshStandardMaterial({
    color: 0xff2a2a,
    emissive: 0xff1a1a,
    emissiveIntensity: 1.4,
    roughness: 0.35,
    metalness: 0.05,
  });
  const eyeGeo = new THREE.SphereGeometry(0.028, 12, 10);
  const eyeL = new THREE.Mesh(eyeGeo, eyeMat);
  eyeL.name = 'robot_eye_l';
  eyeL.position.set(-0.045, 0.16, -0.155);
  const eyeR = new THREE.Mesh(eyeGeo, eyeMat);
  eyeR.name = 'robot_eye_r';
  eyeR.position.set(0.045, 0.16, -0.155);

  const heldMount = new THREE.Group();
  heldMount.name = 'robot_held_mount';
  heldMount.position.set(0, 0.38, 0);

  const shadow = new THREE.Mesh(
    new THREE.CircleGeometry(0.22, 20),
    new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.22 }),
  );
  shadow.name = 'robot_shadow';
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.002;

  robot.add(body, dome, marker, outline, tray, eyeL, eyeR, heldMount, shadow);
  hideFromRobotCamera(robot);
  return robot;
}

/** Held-item overlay only — no chassis or tray in the egocentric feed. */
export function buildFirstPersonRig(camera: THREE.Camera): THREE.Group {
  const rig = new THREE.Group();
  rig.name = 'fp_rig';
  camera.add(rig);

  const held = new THREE.Group();
  held.name = 'fp_held';
  held.position.set(0.12, -0.14, -0.28);
  held.layers.set(LAYERS.robotViewOnly);
  rig.add(held);
  return rig;
}
