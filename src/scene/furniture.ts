import * as THREE from 'three';
import type { Layout } from '../layout/types';
import { cellCenter } from '../layout/types';
import { materials } from './materials';

function box(
  name: string,
  w: number,
  h: number,
  d: number,
  material: THREE.Material,
  x: number,
  y: number,
  z: number,
): THREE.Mesh {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
  mesh.name = name;
  mesh.position.set(x, y, z);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function footprintCenter(cells: { x: number; z: number }[], cellSize: number) {
  const xs = cells.map((c) => c.x);
  const zs = cells.map((c) => c.z);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minZ = Math.min(...zs);
  const maxZ = Math.max(...zs);
  const a = cellCenter({ x: minX, z: minZ }, cellSize);
  const b = cellCenter({ x: maxX, z: maxZ }, cellSize);
  return {
    x: (a.x + b.x) / 2,
    z: (a.z + b.z) / 2,
    w: (maxX - minX + 1) * cellSize,
    d: (maxZ - minZ + 1) * cellSize,
  };
}

export function buildFurniture(layout: Layout): THREE.Group {
  const group = new THREE.Group();
  group.name = 'furniture';
  for (const item of layout.furniture) {
    if (item.type === 'bed') group.add(buildBed(layout, item.footprint));
    if (item.type === 'couch') group.add(buildCouch(layout, item.footprint));
    if (item.type === 'dresser') group.add(buildDresser(layout, item.footprint));
  }
  return group;
}

function buildBed(layout: Layout, footprint: { x: number; z: number }[]): THREE.Group {
  const g = new THREE.Group();
  g.name = 'bed';
  const f = footprintCenter(footprint, layout.grid.cellSize);
  g.position.set(f.x, 0, f.z);
  g.add(
    box('bed_frame', f.w, 0.18, f.d, materials.wood, 0, 0.09, 0),
    box('bed_mattress', f.w - 0.08, 0.14, f.d - 0.08, materials.mattress, 0, 0.25, 0),
    box('bed_headboard', f.w + 0.04, 0.7, 0.08, materials.woodDark, 0, 0.5, -f.d / 2 + 0.04),
    box('bed_pillow_l', 0.45, 0.1, 0.28, materials.pillow, -0.45, 0.38, -f.d / 2 + 0.28),
    box('bed_pillow_r', 0.45, 0.1, 0.28, materials.pillow, 0.45, 0.38, -f.d / 2 + 0.28),
    box('bed_blanket', f.w - 0.16, 0.04, f.d * 0.55, materials.blanket, 0, 0.34, f.d * 0.12),
  );
  return g;
}

function buildCouch(layout: Layout, footprint: { x: number; z: number }[]): THREE.Group {
  const g = new THREE.Group();
  g.name = 'couch';
  const f = footprintCenter(footprint, layout.grid.cellSize);
  g.position.set(f.x, 0, f.z);
  g.add(
    box('couch_base', f.w, 0.22, f.d, materials.fabric, 0, 0.11, 0),
    box('couch_seat', f.w - 0.28, 0.1, f.d - 0.18, materials.cushion, 0, 0.26, -0.04),
    box('couch_back', f.w, 0.48, 0.14, materials.fabric, 0, 0.46, f.d / 2 - 0.08),
    box('couch_arm_l', 0.12, 0.36, f.d, materials.fabric, -f.w / 2 + 0.06, 0.3, 0),
    box('couch_arm_r', 0.12, 0.36, f.d, materials.fabric, f.w / 2 - 0.06, 0.3, 0),
  );
  return g;
}

function buildDresser(layout: Layout, footprint: { x: number; z: number }[]): THREE.Group {
  const g = new THREE.Group();
  g.name = 'dresser';
  const f = footprintCenter(footprint, layout.grid.cellSize);
  g.position.set(f.x, 0, f.z);

  const h = 1.15;
  const carcass = box('dresser_carcass', f.w, h, f.d, materials.dresser, 0, h / 2, 0);
  g.add(carcass);

  const frontX = -f.w / 2 - 0.01;
  const drawerDepth = f.w * 0.72;
  const topH = 0.22;
  const midH = 0.26;
  const botH = 0.28;

  const topLeft = makeDrawer('drawer_top_left', f.w * 0.46, topH, drawerDepth, materials.labelHeadwear);
  topLeft.position.set(frontX + drawerDepth / 2, 0.92, -f.d * 0.22);
  const topRight = makeDrawer('drawer_top_right', f.w * 0.46, topH, drawerDepth, materials.labelInnerwear);
  topRight.position.set(frontX + drawerDepth / 2, 0.92, f.d * 0.22);
  const middle = makeDrawer('drawer_middle', f.w * 0.92, midH, drawerDepth, materials.labelTops);
  middle.position.set(frontX + drawerDepth / 2, 0.62, 0);
  const bottom = makeDrawer('drawer_bottom', f.w * 0.92, botH, drawerDepth, materials.labelBottoms);
  bottom.position.set(frontX + drawerDepth / 2, 0.3, 0);

  g.add(topLeft, topRight, middle, bottom);
  return g;
}

function makeDrawer(name: string, w: number, h: number, d: number, labelMat: THREE.Material): THREE.Group {
  const drawer = new THREE.Group();
  drawer.name = name;
  const body = box(`${name}_body`, d, h, w, materials.drawer, 0, 0, 0);
  const face = box(`${name}_face`, 0.03, h + 0.02, w + 0.02, materials.woodDark, -d / 2 - 0.015, 0, 0);
  const label = box(`${name}_label`, 0.02, h * 0.45, w * 0.35, labelMat, -d / 2 - 0.03, 0, 0);
  const stack = new THREE.Group();
  stack.name = `${name}_contents`;
  stack.position.set(0.05, 0, 0);
  drawer.add(body, face, label, stack);
  return drawer;
}

export const DRAWER_NODE_NAMES = [
  'drawer_top_left',
  'drawer_top_right',
  'drawer_middle',
  'drawer_bottom',
] as const;
