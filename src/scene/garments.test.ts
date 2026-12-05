import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { COLOR_IDS, GARMENT_VARIANTS } from '../sim/clothingCatalog';
import { applyFillColor, buildGarmentMesh, buildGarments, syncGarmentVisual } from './garments';
import { bindScene } from './bindings';
import { DEFAULT_LAYOUT } from '../layout/default';
import { initialState } from '../sim/state';
import { buildFurniture } from './furniture';
import { buildRobot } from './robot';
import { buildRoomShell } from './room';

const allVariants = Object.values(GARMENT_VARIANTS).flat();

describe('garment meshes', () => {
  it('builds a non-empty silhouette for every catalog variant', () => {
    for (const variant of allVariants) {
      const mesh = buildGarmentMesh(variant, 'cobalt');
      expect(mesh.children.length, variant).toBeGreaterThan(0);
    }
  });

  it('does not recolor category-mark meshes', () => {
    const mesh = buildGarmentMesh('cap', 'crimson');
    applyFillColor(mesh, '#00ff00');
    let sawFill = false;
    let sawMark = false;
    mesh.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return;
      if (node.userData.keepColor || node.material instanceof THREE.MeshBasicMaterial) {
        sawMark = true;
        const color = (node.material as THREE.MeshBasicMaterial).color;
        expect(color.getHexString(), 'mark').not.toBe('00ff00');
      } else if (node.material instanceof THREE.MeshStandardMaterial) {
        sawFill = true;
        expect(node.material.color.getHexString()).toBe('00ff00');
      }
    });
    expect(sawFill).toBe(true);
    expect(sawMark).toBe(true);
  });

  it('adds a dark rim on pale and dark fills', () => {
    const lemon = buildGarmentMesh('tshirt', 'lemon');
    const cobalt = buildGarmentMesh('tshirt', 'cobalt');
    const lemonLines = lemon.getObjectsByProperty('type', 'LineSegments');
    const cobaltLines = cobalt.getObjectsByProperty('type', 'LineSegments');
    expect(lemonLines.length).toBeGreaterThan(0);
    expect(cobaltLines.length).toBe(0);
  });

  it('rebuilds when the variant changes and covers every color id', () => {
    const holder = new THREE.Group();
    syncGarmentVisual(holder, 'cap', 'crimson');
    const n = holder.children.length;
    expect(n).toBeGreaterThan(0);
    syncGarmentVisual(holder, 'cap', 'crimson');
    expect(holder.children.length).toBe(n);
    syncGarmentVisual(holder, 'skirt', 'white');
    expect(holder.userData.visualKey).toBe('skirt:white');
    for (const colorId of COLOR_IDS) {
      expect(buildGarmentMesh('socks', colorId).children.length).toBeGreaterThan(0);
    }
  });
});

describe('scene garment holders', () => {
  it('fills empty holders from state on bind', () => {
    const room = new THREE.Group();
    room.add(buildRoomShell(DEFAULT_LAYOUT), buildFurniture(DEFAULT_LAYOUT), buildRobot(), buildGarments());
    const bind = bindScene(room, DEFAULT_LAYOUT);
    const state = initialState(0);
    bind(state);
    for (const id of Object.keys(state.garments)) {
      const node = room.getObjectByName(`garment_${id}`)!;
      expect(node.children.length, id).toBeGreaterThan(0);
    }
  });
});
