import { DEFAULT_LAYOUT } from '../layout/default';
import type {
  Cell,
  Direction,
  DrawerId,
  GarmentCategory,
  Layout,
  SurfaceId,
} from '../layout/types';
import { cellKey } from '../layout/types';
import { footprintSet, isWalkable } from '../layout/validate';
import { colorHex, sampleEpisodeGarments, type ColorId, type GarmentVariant } from './clothingCatalog';
import { pickIndex, shuffle } from './rng';

export type { Cell, Direction, DrawerId, GarmentCategory, SurfaceId };

export type ItemLocation =
  | { kind: 'floor'; cell: Cell }
  | { kind: 'surface'; surface: SurfaceId; slot: string; pickupCell: Cell }
  | { kind: 'held' }
  | { kind: 'drawer'; drawer: DrawerId };

export interface GarmentState {
  id: string;
  category: GarmentCategory;
  variant: GarmentVariant | string;
  appearance: { colorId: ColorId; color: string; rotationQuarterTurns: 0 | 1 | 2 | 3 };
  location: ItemLocation;
}

export interface DrawerState {
  id: DrawerId;
  open: boolean;
  contents: string[];
}

export interface GroundTruth {
  step: number;
  seed: number;
  rng: number;
  layout: { id: string; version: number };
  robot: {
    cell: Cell;
    heading: Direction;
    heldItemId: string | null;
  };
  garments: Record<string, GarmentState>;
  drawers: Record<DrawerId, DrawerState>;
}

export const DRAWER_IDS: readonly DrawerId[] = ['top_left', 'top_right', 'middle', 'bottom'];

export const DRAWER_FOR_CATEGORY = {
  headwear: 'top_left',
  innerwear: 'top_right',
  tops: 'middle',
  bottoms: 'bottom',
} as const satisfies Record<GarmentCategory, DrawerId>;

export const CATEGORY_COLORS: Record<GarmentCategory, string> = {
  headwear: '#e6c84a',
  innerwear: '#c4a6e0',
  tops: '#2a9d8f',
  bottoms: '#e07a5f',
};

export { GARMENT_SLOTS as GARMENT_TEMPLATES } from './clothingCatalog';
export { nextRng } from './rng';

export function cloneState(state: GroundTruth): GroundTruth {
  return structuredClone(state);
}

function emptyDrawers(): Record<DrawerId, DrawerState> {
  return {
    top_left: { id: 'top_left', open: false, contents: [] },
    top_right: { id: 'top_right', open: false, contents: [] },
    middle: { id: 'middle', open: false, contents: [] },
    bottom: { id: 'bottom', open: false, contents: [] },
  };
}

export function initialState(seed: number, layout: Layout = DEFAULT_LAYOUT): GroundTruth {
  let rng = seed >>> 0;
  const shuffledSlots = shuffle([...layout.garmentSlots], rng);
  rng = shuffledSlots.rng;

  const startPick = pickIndex(rng, layout.robotStartCandidates.length);
  rng = startPick.rng;
  const startCell = layout.robotStartCandidates[startPick.index]!;

  const sampled = sampleEpisodeGarments(rng);
  rng = sampled.rng;

  const garments: Record<string, GarmentState> = {};
  for (let i = 0; i < sampled.items.length; i += 1) {
    const template = sampled.items[i]!;
    const slot = shuffledSlots.items[i]!;
    const rot = pickIndex(rng, 4);
    rng = rot.rng;
    garments[template.id] = {
      id: template.id,
      category: template.category,
      variant: template.variant,
      appearance: {
        colorId: template.colorId,
        color: colorHex(template.colorId),
        rotationQuarterTurns: rot.index as 0 | 1 | 2 | 3,
      },
      location:
        slot.kind === 'floor'
          ? { kind: 'floor', cell: { ...slot.cell } }
          : {
              kind: 'surface',
              surface: slot.surface,
              slot: slot.slot,
              pickupCell: { ...slot.pickupCell },
            },
    };
  }

  return {
    step: 0,
    seed,
    rng,
    layout: { id: layout.id, version: layout.version },
    robot: {
      cell: { ...startCell },
      heading: layout.initialHeading,
      heldItemId: null,
    },
    garments,
    drawers: emptyDrawers(),
  };
}

export function assertInvariants(state: GroundTruth, layout: Layout = DEFAULT_LAYOUT): void {
  const blocked = footprintSet(layout);
  if (!isWalkable(layout, state.robot.cell, blocked)) {
    throw new Error(`robot on non-walkable cell ${cellKey(state.robot.cell)}`);
  }

  const open = DRAWER_IDS.filter((id) => state.drawers[id].open);
  if (open.length > 1) throw new Error('more than one drawer open');

  const held = Object.values(state.garments).filter((g) => g.location.kind === 'held');
  if ((state.robot.heldItemId === null) !== (held.length === 0)) {
    throw new Error('heldItemId does not match held garment locations');
  }
  if (state.robot.heldItemId && !state.garments[state.robot.heldItemId]) {
    throw new Error('heldItemId is unknown');
  }
  if (held.length > 1) throw new Error('multiple held garments');

  const floorCells = new Set<string>();
  const seenInDrawers = new Set<string>();
  for (const id of DRAWER_IDS) {
    const unique = new Set(state.drawers[id].contents);
    if (unique.size !== state.drawers[id].contents.length) {
      throw new Error(`duplicate IDs in drawer ${id}`);
    }
    for (const gid of state.drawers[id].contents) {
      if (!state.garments[gid]) throw new Error(`unknown garment ${gid} in drawer ${id}`);
      if (seenInDrawers.has(gid)) throw new Error(`garment ${gid} in multiple drawers`);
      seenInDrawers.add(gid);
      const loc = state.garments[gid]!.location;
      if (loc.kind !== 'drawer' || loc.drawer !== id) {
        throw new Error(`drawer contents disagree with garment ${gid} location`);
      }
    }
  }

  for (const garment of Object.values(state.garments)) {
    if (garment.location.kind === 'floor') {
      const key = cellKey(garment.location.cell);
      if (floorCells.has(key)) throw new Error(`two floor garments on ${key}`);
      floorCells.add(key);
    }
    if (garment.location.kind === 'drawer') {
      if (!state.drawers[garment.location.drawer].contents.includes(garment.id)) {
        throw new Error(`garment ${garment.id} missing from drawer array`);
      }
    }
    if (garment.location.kind === 'surface') {
      const loc = garment.location;
      const furniture = layout.furniture.find((f) => f.id === loc.surface);
      const slot = furniture?.surfaceSlots.find((s) => s.id === loc.slot);
      if (!slot) throw new Error(`unknown surface slot for ${garment.id}`);
    }
  }

  const ids = Object.keys(state.garments);
  if (new Set(ids).size !== ids.length) throw new Error('duplicate garment keys');
}
