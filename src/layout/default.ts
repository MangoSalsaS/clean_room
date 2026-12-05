import { CELL_SIZE, OVERVIEW_CAM, ROBOT_CAM } from '../config';
import type { Cell, Layout, SurfaceSlotDef } from './types';
import { cellCenter, rectCells } from './types';

const bedFootprint = rectCells(1, 4, 0, 2);
const couchFootprint = rectCells(2, 6, 7, 8);
const dresserFootprint = rectCells(10, 11, 1, 4);
const dresserAccess = rectCells(9, 9, 1, 4);

function slotY(): number {
  return 0.42;
}

function bedSlot(id: string, cell: Cell, pickupCell: Cell): SurfaceSlotDef {
  return {
    id,
    cell,
    pickupCell,
    position: { ...cellCenter(cell, CELL_SIZE), y: slotY() },
  };
}

function couchSlot(id: string, cell: Cell, pickupCell: Cell): SurfaceSlotDef {
  return {
    id,
    cell,
    pickupCell,
    position: { ...cellCenter(cell, CELL_SIZE), y: 0.38 },
  };
}

export const DEFAULT_LAYOUT: Layout = {
  id: 'default_bedroom',
  version: 3,
  grid: { width: 12, depth: 10, cellSize: CELL_SIZE },
  initialHeading: 'north',
  robotStartCandidates: [
    { x: 6, z: 5 },
    { x: 5, z: 5 },
    { x: 7, z: 5 },
    { x: 6, z: 6 },
    { x: 8, z: 5 },
    { x: 7, z: 3 },
    { x: 5, z: 4 },
    { x: 4, z: 6 },
  ],
  furniture: [
    {
      id: 'bed',
      type: 'bed',
      footprint: bedFootprint,
      interactionCells: [],
      // Only perimeter cells with a walkable neighbor — the north side is against the wall.
      surfaceSlots: [
        bedSlot('bed_south_a', { x: 1, z: 2 }, { x: 1, z: 3 }),
        bedSlot('bed_south_b', { x: 2, z: 2 }, { x: 2, z: 3 }),
        bedSlot('bed_south_c', { x: 3, z: 2 }, { x: 3, z: 3 }),
        bedSlot('bed_south_d', { x: 4, z: 2 }, { x: 4, z: 3 }),
        bedSlot('bed_east_a', { x: 4, z: 0 }, { x: 5, z: 0 }),
        bedSlot('bed_east_b', { x: 4, z: 1 }, { x: 5, z: 1 }),
        bedSlot('bed_west_a', { x: 1, z: 0 }, { x: 0, z: 0 }),
        bedSlot('bed_west_b', { x: 1, z: 1 }, { x: 0, z: 1 }),
      ],
    },
    {
      id: 'couch',
      type: 'couch',
      footprint: couchFootprint,
      interactionCells: [],
      // Front/north seat row only. The south row is the backrest and is not a spawn edge.
      surfaceSlots: [
        couchSlot('couch_a', { x: 3, z: 7 }, { x: 3, z: 6 }),
        couchSlot('couch_b', { x: 4, z: 7 }, { x: 4, z: 6 }),
        couchSlot('couch_c', { x: 5, z: 7 }, { x: 5, z: 6 }),
        couchSlot('couch_d', { x: 2, z: 7 }, { x: 2, z: 6 }),
      ],
    },
    {
      id: 'dresser',
      type: 'dresser',
      footprint: dresserFootprint,
      interactionCells: dresserAccess,
      surfaceSlots: [],
    },
  ],
  garmentSlots: [
    { id: 'floor_a', kind: 'floor', cell: { x: 1, z: 5 } },
    { id: 'floor_b', kind: 'floor', cell: { x: 4, z: 5 } },
    { id: 'floor_c', kind: 'floor', cell: { x: 8, z: 6 } },
    { id: 'floor_d', kind: 'floor', cell: { x: 3, z: 9 } },
    {
      id: 'surface_bed_south_b',
      kind: 'surface',
      surface: 'bed',
      slot: 'bed_south_b',
      pickupCell: { x: 2, z: 3 },
    },
    {
      id: 'surface_bed_east_b',
      kind: 'surface',
      surface: 'bed',
      slot: 'bed_east_b',
      pickupCell: { x: 5, z: 1 },
    },
    {
      id: 'surface_couch_a',
      kind: 'surface',
      surface: 'couch',
      slot: 'couch_a',
      pickupCell: { x: 3, z: 6 },
    },
    {
      id: 'surface_couch_c',
      kind: 'surface',
      surface: 'couch',
      slot: 'couch_c',
      pickupCell: { x: 5, z: 6 },
    },
  ],
  cameras: {
    overview: {
      position: [-0.5, 7.3, 8.4],
      target: [3.5, 0.35, 2.15],
      fov: OVERVIEW_CAM.fov,
      near: OVERVIEW_CAM.near,
      far: OVERVIEW_CAM.far,
    },
    robot: {
      height: ROBOT_CAM.height,
      forwardOffset: ROBOT_CAM.forwardOffset,
      fov: ROBOT_CAM.fov,
      pitchDeg: ROBOT_CAM.pitchDeg,
      near: ROBOT_CAM.near,
      far: ROBOT_CAM.far,
    },
  },
  palette: {
    floor: 0xc4b8a5,
    grid: 0xb0a48f,
    wall: 0xe8e0d4,
    trim: 0x8a7a68,
  },
};

export function dresserAccessCells(layout: Layout = DEFAULT_LAYOUT) {
  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  return dresser?.interactionCells ?? [];
}
