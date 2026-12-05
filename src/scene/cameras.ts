import * as THREE from 'three';
import type { Cell, Direction, Layout } from '../layout/types';
import { cellCenter, cellsEqual } from '../layout/types';
import { LAYERS, ROBOT_CAM } from '../config';

export const HEADING_VECTOR: Record<Direction, THREE.Vector3> = {
  north: new THREE.Vector3(0, 0, -1),
  east: new THREE.Vector3(1, 0, 0),
  south: new THREE.Vector3(0, 0, 1),
  west: new THREE.Vector3(-1, 0, 0),
};

/** Yaw that maps the robot mesh's local -Z (eyes / front) onto `heading`. */
export function headingYaw(heading: Direction): number {
  const forward = HEADING_VECTOR[heading];
  return Math.atan2(-forward.x, -forward.z);
}

export function createOverviewCamera(layout: Layout): THREE.PerspectiveCamera {
  const cam = layout.cameras.overview;
  const camera = new THREE.PerspectiveCamera(cam.fov, 1, cam.near, cam.far);
  camera.name = 'overview_camera';
  camera.position.set(...cam.position);
  camera.lookAt(...cam.target);
  camera.layers.enable(LAYERS.shared);
  camera.layers.enable(LAYERS.overviewOnly);
  return camera;
}

export function headingTowardDresser(from: Cell, layout: Layout): Direction | null {
  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  if (!dresser || dresser.footprint.length === 0) return null;
  const toX = dresser.footprint.reduce((s, c) => s + c.x, 0) / dresser.footprint.length;
  const toZ = dresser.footprint.reduce((s, c) => s + c.z, 0) / dresser.footprint.length;
  const dx = toX - from.x;
  const dz = toZ - from.z;
  if (Math.abs(dx) >= Math.abs(dz)) return dx >= 0 ? 'east' : 'west';
  return dz >= 0 ? 'south' : 'north';
}

/** Access-zone tile, turned toward the dresser: cabinet inspection camera. */
export function isDresserInspectView(
  layout: Layout,
  cell: Cell,
  heading: Direction,
): boolean {
  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  if (!dresser) return false;
  if (!dresser.interactionCells.some((c) => cellsEqual(c, cell))) return false;
  return headingTowardDresser(cell, layout) === heading;
}

function dresserInspectPose(
  layout: Layout,
  cell: Cell,
  heading: Direction,
): { position: THREE.Vector3; target: THREE.Vector3; fov: number } {
  const cfg = ROBOT_CAM.inspect;
  const dresser = layout.furniture.find((f) => f.type === 'dresser')!;
  const size = layout.grid.cellSize;
  const stand = cellCenter(cell, size);
  const forward = HEADING_VECTOR[heading];
  const position = new THREE.Vector3(
    stand.x - forward.x * cfg.backOffset,
    cfg.height,
    stand.z - forward.z * cfg.backOffset,
  );
  const xs = dresser.footprint.map((c) => c.x);
  const zs = dresser.footprint.map((c) => c.z);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minZ = Math.min(...zs);
  const maxZ = Math.max(...zs);
  const midX = ((minX + maxX + 1) / 2) * size;
  const midZ = ((minZ + maxZ + 1) / 2) * size;
  let tx = midX;
  let tz = midZ;
  if (heading === 'east') tx = minX * size + cfg.intoCabinet;
  else if (heading === 'west') tx = (maxX + 1) * size - cfg.intoCabinet;
  else if (heading === 'south') tz = minZ * size + cfg.intoCabinet;
  else tz = (maxZ + 1) * size - cfg.intoCabinet;
  return {
    position,
    target: new THREE.Vector3(tx, cfg.targetY, tz),
    fov: cfg.fov,
  };
}

export function robotCameraPose(
  layout: Layout,
  cell: { x: number; z: number },
  heading: Direction,
  aspect = 1,
): { position: THREE.Vector3; target: THREE.Vector3; fov: number } {
  if (isDresserInspectView(layout, cell, heading)) {
    return dresserInspectPose(layout, cell, heading);
  }
  const cfg = layout.cameras.robot;
  const center = cellCenter(cell, layout.grid.cellSize);
  const forward = HEADING_VECTOR[heading];
  const position = new THREE.Vector3(
    center.x + forward.x * cfg.forwardOffset,
    cfg.height,
    center.z + forward.z * cfg.forwardOffset,
  );
  const extraPitch = aspect < 1 ? (1 - aspect) * 20 : 0;
  const pitch = THREE.MathUtils.degToRad(cfg.pitchDeg + extraPitch);
  const lookDist = 1.6;
  const target = new THREE.Vector3(
    position.x + forward.x * lookDist,
    position.y - Math.tan(pitch) * lookDist,
    position.z + forward.z * lookDist,
  );
  return { position, target, fov: cfg.fov };
}

export function createRobotCamera(layout: Layout): THREE.PerspectiveCamera {
  const cfg = layout.cameras.robot;
  const camera = new THREE.PerspectiveCamera(cfg.fov, 1, cfg.near, cfg.far);
  camera.name = 'robot_camera';
  camera.layers.enable(LAYERS.shared);
  camera.layers.enable(LAYERS.robotViewOnly);
  return camera;
}

export function syncRobotCamera(
  camera: THREE.PerspectiveCamera,
  layout: Layout,
  cell: { x: number; z: number },
  heading: Direction,
): void {
  const pose = robotCameraPose(layout, cell, heading, camera.aspect || 1);
  camera.position.copy(pose.position);
  camera.lookAt(pose.target);
  camera.fov = pose.fov;
  camera.updateProjectionMatrix();
}

export function fitOverviewCamera(
  camera: THREE.PerspectiveCamera,
  layout: Layout,
  aspect: number,
): void {
  camera.aspect = aspect;
  const base = layout.cameras.overview;
  camera.fov = aspect < 1 ? base.fov + 14 : base.fov;
  camera.position.set(...base.position);
  if (aspect < 1.2) {
    camera.position.x -= 0.35;
    camera.position.y *= 1.28;
    camera.position.z *= 1.12;
  }
  camera.lookAt(...base.target);
  camera.updateProjectionMatrix();
}
