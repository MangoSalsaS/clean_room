import * as THREE from 'three';
import {
  COLOR_HEX,
  GARMENT_SLOTS,
  RIM_COLOR_IDS,
  markHex,
  type ColorId,
  type GarmentVariant,
} from '../sim/clothingCatalog';

const MARK = 'keepColor';

function fillMat(colorId: ColorId): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: COLOR_HEX[colorId],
    roughness: 0.68,
    metalness: 0.02,
  });
}

function markMat(colorId: ColorId): THREE.MeshBasicMaterial {
  const mat = new THREE.MeshBasicMaterial({ color: markHex(colorId) });
  mat.userData[MARK] = true;
  return mat;
}

function applyCast(root: THREE.Object3D): void {
  root.traverse((node) => {
    if (node instanceof THREE.Mesh) {
      node.castShadow = true;
      node.receiveShadow = true;
      if (node.material instanceof THREE.MeshBasicMaterial) {
        node.userData.keepColor = true;
      }
    }
  });
}

function fill(geo: THREE.BufferGeometry, mat: THREE.Material): THREE.Mesh {
  return new THREE.Mesh(geo, mat);
}

function mark(geo: THREE.BufferGeometry, mat: THREE.Material): THREE.Mesh {
  const mesh = new THREE.Mesh(geo, mat);
  mesh.userData.keepColor = true;
  return mesh;
}

function addRim(root: THREE.Group, colorId: ColorId): void {
  if (!RIM_COLOR_IDS.has(colorId)) return;
  const lineMat = new THREE.LineBasicMaterial({ color: 0x1a1a1a });
  lineMat.userData.keepColor = true;
  root.traverse((node) => {
    if (!(node instanceof THREE.Mesh) || node.userData.keepColor) return;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(node.geometry, 25), lineMat);
    edges.userData.keepColor = true;
    node.add(edges);
  });
}

function hemisphere(radius: number): THREE.SphereGeometry {
  return new THREE.SphereGeometry(radius, 14, 10, 0, Math.PI * 2, 0, Math.PI / 2);
}

export function buildGarmentMesh(variant: string, colorId: ColorId): THREE.Group {
  const g = new THREE.Group();
  const f = fillMat(colorId);
  const m = markMat(colorId);

  switch (variant as GarmentVariant) {
    case 'cap': {
      g.add(fill(new THREE.CylinderGeometry(0.09, 0.1, 0.07, 14), f));
      g.children[0]!.position.y = 0.045;
      const brim = fill(new THREE.BoxGeometry(0.12, 0.016, 0.1), f);
      brim.position.set(0, 0.016, 0.09);
      const badge = mark(new THREE.CircleGeometry(0.035, 12), m);
      badge.rotation.x = -Math.PI / 2;
      badge.position.y = 0.082;
      g.add(brim, badge);
      break;
    }
    case 'beanie': {
      const hat = fill(hemisphere(0.11), f);
      hat.position.y = 0.01;
      const pom = mark(new THREE.SphereGeometry(0.028, 10, 8), m);
      pom.position.y = 0.12;
      g.add(hat, pom);
      break;
    }
    case 'brim_hat': {
      const brim = fill(new THREE.CylinderGeometry(0.14, 0.14, 0.012, 22), f);
      brim.position.y = 0.01;
      const crown = fill(new THREE.CylinderGeometry(0.07, 0.075, 0.06, 14), f);
      crown.position.y = 0.045;
      const badge = mark(new THREE.CircleGeometry(0.03, 12), m);
      badge.rotation.x = -Math.PI / 2;
      badge.position.y = 0.078;
      g.add(brim, crown, badge);
      break;
    }
    case 'scarf': {
      const loop = fill(new THREE.TorusGeometry(0.08, 0.022, 8, 18), f);
      loop.rotation.x = Math.PI / 2.3;
      loop.position.y = 0.05;
      const tail = fill(new THREE.BoxGeometry(0.045, 0.02, 0.12), f);
      tail.position.set(0.02, 0.02, 0.12);
      const badge = mark(new THREE.CircleGeometry(0.022, 10), m);
      badge.rotation.x = -Math.PI / 2;
      badge.position.set(0, 0.075, 0);
      g.add(loop, tail, badge);
      break;
    }
    case 'visor': {
      const ring = fill(new THREE.TorusGeometry(0.08, 0.016, 8, 18), f);
      ring.rotation.x = Math.PI / 2;
      ring.position.y = 0.035;
      const brim = fill(new THREE.BoxGeometry(0.14, 0.014, 0.09), f);
      brim.position.set(0, 0.02, 0.1);
      const badge = mark(new THREE.CircleGeometry(0.022, 10), m);
      badge.rotation.x = -Math.PI / 2;
      badge.position.set(0, 0.052, -0.02);
      g.add(ring, brim, badge);
      break;
    }
    case 'earflap_hat': {
      const hat = fill(hemisphere(0.1), f);
      hat.position.y = 0.01;
      const earL = fill(new THREE.BoxGeometry(0.04, 0.06, 0.03), f);
      const earR = earL.clone();
      earL.position.set(-0.09, 0.03, 0);
      earR.position.set(0.09, 0.03, 0);
      const badge = mark(new THREE.CircleGeometry(0.03, 12), m);
      badge.rotation.x = -Math.PI / 2;
      badge.position.y = 0.105;
      g.add(hat, earL, earR, badge);
      break;
    }
    case 'briefs': {
      const left = fill(new THREE.BoxGeometry(0.055, 0.03, 0.1), f);
      const right = left.clone();
      left.position.set(-0.04, 0.02, 0);
      right.position.set(0.04, 0.02, 0);
      const waist = fill(new THREE.BoxGeometry(0.13, 0.02, 0.04), f);
      waist.position.set(0, 0.035, -0.04);
      const strapL = mark(new THREE.BoxGeometry(0.012, 0.04, 0.012), m);
      const strapR = strapL.clone();
      strapL.position.set(-0.03, 0.055, -0.04);
      strapR.position.set(0.03, 0.055, -0.04);
      g.add(left, right, waist, strapL, strapR);
      break;
    }
    case 'boxers': {
      const legL = fill(new THREE.BoxGeometry(0.07, 0.035, 0.1), f);
      const legR = legL.clone();
      legL.position.set(-0.045, 0.02, 0);
      legR.position.set(0.045, 0.02, 0);
      const waist = fill(new THREE.BoxGeometry(0.15, 0.025, 0.05), f);
      waist.position.set(0, 0.04, -0.02);
      const strapL = mark(new THREE.BoxGeometry(0.012, 0.045, 0.012), m);
      const strapR = strapL.clone();
      strapL.position.set(-0.035, 0.07, -0.02);
      strapR.position.set(0.035, 0.07, -0.02);
      g.add(legL, legR, waist, strapL, strapR);
      break;
    }
    case 'undershirt': {
      const body = fill(new THREE.BoxGeometry(0.14, 0.035, 0.12), f);
      body.position.y = 0.02;
      const strapL = mark(new THREE.BoxGeometry(0.018, 0.055, 0.018), m);
      const strapR = strapL.clone();
      strapL.position.set(-0.045, 0.06, -0.03);
      strapR.position.set(0.045, 0.06, -0.03);
      g.add(body, strapL, strapR);
      break;
    }
    case 'camisole': {
      const body = fill(new THREE.BoxGeometry(0.1, 0.03, 0.11), f);
      body.position.y = 0.02;
      const strapL = mark(new THREE.BoxGeometry(0.012, 0.09, 0.012), m);
      const strapR = strapL.clone();
      strapL.position.set(-0.03, 0.07, -0.02);
      strapR.position.set(0.03, 0.07, -0.02);
      g.add(body, strapL, strapR);
      break;
    }
    case 'socks': {
      const makeSock = (x: number) => {
        const cuff = fill(new THREE.BoxGeometry(0.045, 0.04, 0.05), f);
        cuff.position.set(x, 0.03, -0.03);
        const foot = fill(new THREE.BoxGeometry(0.045, 0.025, 0.08), f);
        foot.position.set(x, 0.015, 0.04);
        const strap = mark(new THREE.BoxGeometry(0.03, 0.01, 0.01), m);
        strap.position.set(x, 0.055, -0.03);
        g.add(cuff, foot, strap);
      };
      makeSock(-0.055);
      makeSock(0.055);
      break;
    }
    case 'long_underwear': {
      const legL = fill(new THREE.BoxGeometry(0.04, 0.03, 0.22), f);
      const legR = legL.clone();
      legL.position.set(-0.035, 0.018, 0);
      legR.position.set(0.035, 0.018, 0);
      const waist = fill(new THREE.BoxGeometry(0.11, 0.025, 0.045), f);
      waist.position.set(0, 0.032, -0.08);
      const strapL = mark(new THREE.BoxGeometry(0.012, 0.04, 0.012), m);
      const strapR = strapL.clone();
      strapL.position.set(-0.025, 0.06, -0.08);
      strapR.position.set(0.025, 0.06, -0.08);
      g.add(legL, legR, waist, strapL, strapR);
      break;
    }
    case 'tshirt': {
      const body = fill(new THREE.BoxGeometry(0.14, 0.04, 0.13), f);
      body.position.y = 0.025;
      const sleeveL = fill(new THREE.BoxGeometry(0.07, 0.03, 0.06), f);
      const sleeveR = sleeveL.clone();
      sleeveL.position.set(-0.1, 0.025, 0.01);
      sleeveR.position.set(0.1, 0.025, 0.01);
      const collar = mark(new THREE.BoxGeometry(0.06, 0.012, 0.025), m);
      collar.position.set(0, 0.05, -0.055);
      g.add(body, sleeveL, sleeveR, collar);
      break;
    }
    case 'longsleeve': {
      const body = fill(new THREE.BoxGeometry(0.13, 0.04, 0.12), f);
      body.position.y = 0.025;
      const sleeveL = fill(new THREE.BoxGeometry(0.12, 0.025, 0.045), f);
      const sleeveR = sleeveL.clone();
      sleeveL.position.set(-0.12, 0.022, 0.01);
      sleeveR.position.set(0.12, 0.022, 0.01);
      const collar = mark(new THREE.BoxGeometry(0.055, 0.012, 0.022), m);
      collar.position.set(0, 0.05, -0.05);
      g.add(body, sleeveL, sleeveR, collar);
      break;
    }
    case 'polo': {
      const body = fill(new THREE.BoxGeometry(0.14, 0.04, 0.13), f);
      body.position.y = 0.025;
      const sleeveL = fill(new THREE.BoxGeometry(0.065, 0.03, 0.055), f);
      const sleeveR = sleeveL.clone();
      sleeveL.position.set(-0.095, 0.025, 0.01);
      sleeveR.position.set(0.095, 0.025, 0.01);
      const colL = mark(new THREE.BoxGeometry(0.03, 0.012, 0.04), m);
      const colR = colL.clone();
      colL.rotation.y = 0.45;
      colR.rotation.y = -0.45;
      colL.position.set(-0.018, 0.05, -0.055);
      colR.position.set(0.018, 0.05, -0.055);
      g.add(body, sleeveL, sleeveR, colL, colR);
      break;
    }
    case 'hoodie': {
      const body = fill(new THREE.BoxGeometry(0.15, 0.045, 0.13), f);
      body.position.y = 0.028;
      const sleeveL = fill(new THREE.BoxGeometry(0.07, 0.032, 0.055), f);
      const sleeveR = sleeveL.clone();
      sleeveL.position.set(-0.1, 0.026, 0.01);
      sleeveR.position.set(0.1, 0.026, 0.01);
      const hood = fill(new THREE.SphereGeometry(0.055, 12, 10), f);
      hood.position.set(0, 0.05, -0.08);
      const collar = mark(new THREE.BoxGeometry(0.05, 0.012, 0.02), m);
      collar.position.set(0, 0.055, -0.04);
      g.add(body, sleeveL, sleeveR, hood, collar);
      break;
    }
    case 'tank': {
      const body = fill(new THREE.BoxGeometry(0.13, 0.038, 0.12), f);
      body.position.y = 0.024;
      const collar = mark(new THREE.BoxGeometry(0.07, 0.014, 0.028), m);
      collar.position.set(0, 0.05, -0.05);
      g.add(body, collar);
      break;
    }
    case 'sweater': {
      const body = fill(new THREE.BoxGeometry(0.16, 0.06, 0.14), f);
      body.position.y = 0.035;
      const sleeveL = fill(new THREE.BoxGeometry(0.055, 0.045, 0.06), f);
      const sleeveR = sleeveL.clone();
      sleeveL.position.set(-0.1, 0.03, 0.01);
      sleeveR.position.set(0.1, 0.03, 0.01);
      const collar = mark(new THREE.BoxGeometry(0.05, 0.014, 0.022), m);
      collar.position.set(0, 0.07, -0.055);
      g.add(body, sleeveL, sleeveR, collar);
      break;
    }
    case 'pants': {
      const legL = fill(new THREE.BoxGeometry(0.055, 0.035, 0.24), f);
      const legR = legL.clone();
      legL.position.set(-0.045, 0.02, 0);
      legR.position.set(0.045, 0.02, 0);
      const yoke = fill(new THREE.BoxGeometry(0.13, 0.035, 0.07), f);
      yoke.position.set(0, 0.02, -0.085);
      g.add(legL, legR, yoke);
      break;
    }
    case 'shorts': {
      const legL = fill(new THREE.BoxGeometry(0.06, 0.035, 0.11), f);
      const legR = legL.clone();
      legL.position.set(-0.045, 0.02, 0);
      legR.position.set(0.045, 0.02, 0);
      const yoke = fill(new THREE.BoxGeometry(0.14, 0.035, 0.055), f);
      yoke.position.set(0, 0.02, -0.035);
      g.add(legL, legR, yoke);
      break;
    }
    case 'jeans': {
      const legL = fill(new THREE.BoxGeometry(0.055, 0.035, 0.24), f);
      const legR = legL.clone();
      legL.position.set(-0.045, 0.02, 0);
      legR.position.set(0.045, 0.02, 0);
      const waist = fill(new THREE.BoxGeometry(0.14, 0.03, 0.05), f);
      waist.position.set(0, 0.035, -0.1);
      const pocket = mark(new THREE.BoxGeometry(0.04, 0.008, 0.04), m);
      pocket.position.set(0.03, 0.052, -0.09);
      g.add(legL, legR, waist, pocket);
      break;
    }
    case 'skirt': {
      const hem = fill(new THREE.CylinderGeometry(0.12, 0.05, 0.06, 12), f);
      hem.position.y = 0.03;
      g.add(hem);
      break;
    }
    case 'sweatpants': {
      const legL = fill(new THREE.BoxGeometry(0.075, 0.04, 0.24), f);
      const legR = legL.clone();
      legL.position.set(-0.05, 0.022, 0);
      legR.position.set(0.05, 0.022, 0);
      const yoke = fill(new THREE.BoxGeometry(0.16, 0.04, 0.07), f);
      yoke.position.set(0, 0.022, -0.085);
      const ankleL = fill(new THREE.BoxGeometry(0.045, 0.03, 0.04), f);
      const ankleR = ankleL.clone();
      ankleL.position.set(-0.05, 0.018, 0.11);
      ankleR.position.set(0.05, 0.018, 0.11);
      g.add(legL, legR, yoke, ankleL, ankleR);
      break;
    }
    case 'cargo_shorts': {
      const legL = fill(new THREE.BoxGeometry(0.06, 0.035, 0.11), f);
      const legR = legL.clone();
      legL.position.set(-0.045, 0.02, 0);
      legR.position.set(0.045, 0.02, 0);
      const yoke = fill(new THREE.BoxGeometry(0.14, 0.035, 0.055), f);
      yoke.position.set(0, 0.02, -0.035);
      const pocketL = fill(new THREE.BoxGeometry(0.035, 0.03, 0.05), f);
      const pocketR = pocketL.clone();
      pocketL.position.set(-0.085, 0.02, 0);
      pocketR.position.set(0.085, 0.02, 0);
      g.add(legL, legR, yoke, pocketL, pocketR);
      break;
    }
    default: {
      g.add(fill(new THREE.BoxGeometry(0.14, 0.04, 0.12), f));
    }
  }

  addRim(g, colorId);
  applyCast(g);
  g.userData.variant = variant;
  g.userData.colorId = colorId;
  return g;
}

export function buildGarments(): THREE.Group {
  const root = new THREE.Group();
  root.name = 'garments';
  for (const slot of GARMENT_SLOTS) {
    const holder = new THREE.Group();
    holder.name = `garment_${slot.id}`;
    root.add(holder);
  }
  return root;
}

export function syncGarmentVisual(node: THREE.Object3D, variant: string, colorId: ColorId): void {
  const key = `${variant}:${colorId}`;
  if (node.userData.visualKey === key && node.children.length > 0) return;
  while (node.children.length) node.remove(node.children[0]!);
  const mesh = buildGarmentMesh(variant, colorId);
  while (mesh.children.length) node.add(mesh.children[0]!);
  node.userData.visualKey = key;
}

export function buildFoldedStackItem(variant: string, colorId: ColorId, index: number): THREE.Group {
  const mesh = buildGarmentMesh(variant, colorId);
  mesh.name = `folded_${index}`;
  mesh.scale.set(0.85, 0.4, 0.85);
  mesh.position.y = 0.01 + index * 0.05;
  return mesh;
}

export function applyFillColor(root: THREE.Object3D, hex: string): void {
  root.traverse((child) => {
    if (child.userData.keepColor) return;
    if (child instanceof THREE.Mesh && child.material instanceof THREE.MeshStandardMaterial) {
      child.material.color.set(hex);
    }
  });
}
