import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { DEFAULT_LAYOUT } from '../layout/default';
import { initialState } from '../sim/state';
import { BOUND_NODE_NAMES, bindScene } from './bindings';
import { headingYaw, robotCameraPose } from './cameras';
import { buildFurniture } from './furniture';
import { buildGarments } from './garments';
import { buildRobot } from './robot';
import { buildRoomShell } from './room';

function buildBoundRoom(): THREE.Group {
  const room = new THREE.Group();
  room.add(buildRoomShell(DEFAULT_LAYOUT), buildFurniture(DEFAULT_LAYOUT), buildRobot(), buildGarments());
  return room;
}

describe('scene bindings', () => {
  it('creates every named bound mesh', () => {
    const room = buildBoundRoom();
    for (const name of BOUND_NODE_NAMES) {
      expect(room.getObjectByName(name), name).toBeTruthy();
    }
    for (const id of Object.keys(initialState(0).garments)) {
      expect(room.getObjectByName(`garment_${id}`), id).toBeTruthy();
    }
  });

  it('is idempotent for the same state', () => {
    const room = buildBoundRoom();
    const bind = bindScene(room, DEFAULT_LAYOUT);
    const state = initialState(0);
    bind(state);
    const robot = room.getObjectByName('robot')!;
    const pos1 = robot.position.clone();
    const rot1 = robot.rotation.y;
    bind(state);
    expect(robot.position.equals(pos1)).toBe(true);
    expect(robot.rotation.y).toBe(rot1);
  });
});

describe('robot camera', () => {
  it('maps heading onto world axes', () => {
    const cell = { x: 6, z: 5 };
    const north = robotCameraPose(DEFAULT_LAYOUT, cell, 'north');
    const east = robotCameraPose(DEFAULT_LAYOUT, cell, 'east');
    expect(north.target.z).toBeLessThan(north.position.z);
    expect(east.target.x).toBeGreaterThan(east.position.x);
  });

  it('uses a raised cabinet view only on access tiles facing the dresser', () => {
    const access = DEFAULT_LAYOUT.furniture.find((f) => f.type === 'dresser')!.interactionCells[0]!;
    const inspect = robotCameraPose(DEFAULT_LAYOUT, access, 'east');
    const lookingAway = robotCameraPose(DEFAULT_LAYOUT, access, 'west');
    const hallway = robotCameraPose(DEFAULT_LAYOUT, { x: 6, z: 5 }, 'east');
    expect(inspect.fov).toBeLessThan(lookingAway.fov);
    expect(inspect.position.y).toBeGreaterThan(1.4);
    expect(lookingAway.position.y).toBeCloseTo(DEFAULT_LAYOUT.cameras.robot.height);
    expect(hallway.position.y).toBeCloseTo(DEFAULT_LAYOUT.cameras.robot.height);
    expect(inspect.target.y).toBeLessThan(inspect.position.y - 0.7);
    expect(inspect.target.x).toBeGreaterThan(inspect.position.x);
  });

  it('points the mesh front the same way as the robot camera', () => {
    const front = new THREE.Vector3(0, 0, -1);
    const eastYaw = headingYaw('east');
    front.applyEuler(new THREE.Euler(0, eastYaw, 0));
    expect(front.x).toBeGreaterThan(0.9);
    expect(Math.abs(front.z)).toBeLessThan(0.1);

    const westYaw = headingYaw('west');
    const westFront = new THREE.Vector3(0, 0, -1).applyEuler(new THREE.Euler(0, westYaw, 0));
    expect(westFront.x).toBeLessThan(-0.9);
  });
});
