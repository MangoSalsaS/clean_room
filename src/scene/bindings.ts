import * as THREE from 'three';
import { LAYERS } from '../config';
import type { DrawerId, Layout } from '../layout/types';
import { cellCenter } from '../layout/types';
import type { GroundTruth } from '../sim/state';
import { DRAWER_IDS } from '../sim/state';
import { headingYaw } from './cameras';
import { isColorId } from '../sim/clothingCatalog';
import { applyFillColor, buildFoldedStackItem, syncGarmentVisual } from './garments';

interface Rest {
  node: THREE.Object3D;
  position: THREE.Vector3;
}

function find(root: THREE.Object3D, name: string): THREE.Object3D {
  const found = root.getObjectByName(name);
  if (!found) throw new Error(`bindings: missing node "${name}"`);
  return found;
}

const DRAWER_NODE: Record<DrawerId, string> = {
  top_left: 'drawer_top_left',
  top_right: 'drawer_top_right',
  middle: 'drawer_middle',
  bottom: 'drawer_bottom',
};

export type SceneBinding = (state: Readonly<GroundTruth>) => void;

export function bindScene(
  room: THREE.Group,
  layout: Layout,
  options: { pulseUntil?: () => number } = {},
): SceneBinding {
  const robot = find(room, 'robot');
  const heldMount = find(room, 'robot_held_mount');
  const robotBody = find(room, 'robot_body') as THREE.Mesh;
  const restColor = (robotBody.material as THREE.MeshStandardMaterial).color.clone();
  const drawers: Record<DrawerId, Rest> = {
    top_left: { node: find(room, DRAWER_NODE.top_left), position: find(room, DRAWER_NODE.top_left).position.clone() },
    top_right: {
      node: find(room, DRAWER_NODE.top_right),
      position: find(room, DRAWER_NODE.top_right).position.clone(),
    },
    middle: { node: find(room, DRAWER_NODE.middle), position: find(room, DRAWER_NODE.middle).position.clone() },
    bottom: { node: find(room, DRAWER_NODE.bottom), position: find(room, DRAWER_NODE.bottom).position.clone() },
  };
  const stacks: Record<DrawerId, THREE.Object3D> = {
    top_left: find(room, 'drawer_top_left_contents'),
    top_right: find(room, 'drawer_top_right_contents'),
    middle: find(room, 'drawer_middle_contents'),
    bottom: find(room, 'drawer_bottom_contents'),
  };
  const garmentNodes = new Map<string, THREE.Object3D>();
  find(room, 'garments');
  room.traverse((node) => {
    if (node.name.startsWith('garment_')) {
      garmentNodes.set(node.name.slice('garment_'.length), node);
    }
  });

  const slotPositions = new Map<string, THREE.Vector3>();
  for (const furniture of layout.furniture) {
    for (const slot of furniture.surfaceSlots) {
      slotPositions.set(`${furniture.id}:${slot.id}`, new THREE.Vector3(slot.position.x, slot.position.y, slot.position.z));
    }
  }

  const openOffset = -0.28;

  return (state) => {
    const center = cellCenter(state.robot.cell, layout.grid.cellSize);
    robot.position.set(center.x, 0, center.z);
    robot.traverse((node) => node.layers.set(LAYERS.overviewOnly));
    robot.rotation.y = headingYaw(state.robot.heading);

    const pulseUntil = options.pulseUntil?.() ?? 0;
    const mat = robotBody.material as THREE.MeshStandardMaterial;
    if (performance.now() < pulseUntil) mat.color.set('#ff4d4d');
    else mat.color.copy(restColor);

    for (const id of DRAWER_IDS) {
      const rest = drawers[id];
      rest.node.position.copy(rest.position);
      if (state.drawers[id].open) rest.node.position.x += openOffset;

      const stack = stacks[id];
      while (stack.children.length) stack.remove(stack.children[0]!);
      state.drawers[id].contents.forEach((gid, index) => {
        const garment = state.garments[gid];
        if (!garment) return;
        const colorId = isColorId(garment.appearance.colorId) ? garment.appearance.colorId : 'cobalt';
        stack.add(buildFoldedStackItem(garment.variant, colorId, index));
      });
      stack.visible = state.drawers[id].open && state.drawers[id].contents.length > 0;
    }

    for (const [id, node] of garmentNodes) {
      const garment = state.garments[id];
      if (!garment) {
        node.visible = false;
        continue;
      }
      const colorId = isColorId(garment.appearance.colorId) ? garment.appearance.colorId : 'cobalt';
      syncGarmentVisual(node, garment.variant, colorId);
      node.rotation.y = (Math.PI / 2) * garment.appearance.rotationQuarterTurns;
      applyFillColor(node, garment.appearance.color);

      if (garment.location.kind === 'held') {
        node.visible = true;
        heldMount.add(node);
        node.position.set(0, 0, 0);
        node.traverse((child) => child.layers.set(LAYERS.overviewOnly));
      } else if (garment.location.kind === 'floor') {
        if (node.parent !== room) room.attach(node);
        const c = cellCenter(garment.location.cell, layout.grid.cellSize);
        node.position.set(c.x, 0.04, c.z);
        node.visible = true;
        node.traverse((child) => child.layers.set(LAYERS.shared));
      } else if (garment.location.kind === 'surface') {
        if (node.parent !== room) room.attach(node);
        const pos = slotPositions.get(`${garment.location.surface}:${garment.location.slot}`);
        if (pos) node.position.copy(pos);
        node.visible = true;
        node.traverse((child) => child.layers.set(LAYERS.shared));
      } else {
        node.visible = false;
        if (node.parent !== room) room.attach(node);
      }
    }
  };
}

export const BOUND_NODE_NAMES = [
  'robot',
  'robot_body',
  'robot_held_mount',
  'garments',
  'drawer_top_left',
  'drawer_top_right',
  'drawer_middle',
  'drawer_bottom',
  'dresser_access_zone',
] as const;
