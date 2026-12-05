import { DEFAULT_LAYOUT } from '../layout/default';
import type { Cell, Layout } from '../layout/types';
import { DIRECTION_DELTA, cellKey, cellsEqual } from '../layout/types';
import { DRAWER_FOR_CATEGORY, DRAWER_IDS, type GroundTruth } from './state';

export interface Progress {
  correct: number;
  total: number;
  loose: number;
  misplaced: number;
  sorted: boolean;
  complete: boolean;
}

export function cellAhead(state: GroundTruth): Cell {
  const delta = DIRECTION_DELTA[state.robot.heading];
  return {
    x: state.robot.cell.x + delta.x,
    z: state.robot.cell.z + delta.z,
  };
}

export function isAtDresser(state: GroundTruth, layout: Layout = DEFAULT_LAYOUT): boolean {
  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  if (!dresser) return false;
  return dresser.interactionCells.some((c) => cellsEqual(c, state.robot.cell));
}

export function isFacingDresser(state: GroundTruth, layout: Layout = DEFAULT_LAYOUT): boolean {
  if (!isAtDresser(state, layout)) return false;
  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  if (!dresser) return false;
  const ahead = cellAhead(state);
  return dresser.footprint.some((c) => cellsEqual(c, ahead));
}

export function openDrawerId(state: GroundTruth) {
  return DRAWER_IDS.find((id) => state.drawers[id].open) ?? null;
}

export function isCorrectlyStored(itemId: string, state: GroundTruth): boolean {
  const item = state.garments[itemId];
  if (!item || item.location.kind !== 'drawer') return false;
  return item.location.drawer === DRAWER_FOR_CATEGORY[item.category];
}

export function correctCount(state: GroundTruth): number {
  return Object.values(state.garments).filter((g) => isCorrectlyStored(g.id, state)).length;
}

export function isSorted(state: GroundTruth): boolean {
  if (state.robot.heldItemId !== null) return false;
  return Object.values(state.garments).every((g) => isCorrectlyStored(g.id, state));
}

export function isComplete(state: GroundTruth): boolean {
  return isSorted(state) && DRAWER_IDS.every((id) => !state.drawers[id].open);
}

export function progress(state: GroundTruth): Progress {
  const garments = Object.values(state.garments);
  const correct = garments.filter((g) => isCorrectlyStored(g.id, state)).length;
  const misplaced = garments.filter(
    (g) => g.location.kind === 'drawer' && !isCorrectlyStored(g.id, state),
  ).length;
  const loose = garments.filter(
    (g) => g.location.kind === 'floor' || g.location.kind === 'surface' || g.location.kind === 'held',
  ).length;
  return {
    correct,
    total: garments.length,
    loose,
    misplaced,
    sorted: isSorted(state),
    complete: isComplete(state),
  };
}

export function garmentOnFloorCell(state: GroundTruth, cell: Cell): string | null {
  for (const garment of Object.values(state.garments)) {
    if (garment.location.kind === 'floor' && cellsEqual(garment.location.cell, cell)) {
      return garment.id;
    }
  }
  return null;
}

export function surfaceGarmentsAt(state: GroundTruth, cell: Cell): string[] {
  return Object.values(state.garments)
    .filter((g) => g.location.kind === 'surface' && cellsEqual(g.location.pickupCell, cell))
    .map((g) => g.id)
    .sort();
}

export function surfaceGarmentsAhead(
  state: GroundTruth,
  layout: Layout,
  target: Cell,
): string[] {
  return Object.values(state.garments)
    .filter((g) => {
      if (g.location.kind !== 'surface') return false;
      const location = g.location;
      if (!cellsEqual(location.pickupCell, state.robot.cell)) return false;
      const furniture = layout.furniture.find((f) => f.id === location.surface);
      const slot = furniture?.surfaceSlots.find((s) => s.id === location.slot);
      return !!slot && cellsEqual(slot.cell, target);
    })
    .map((g) => g.id)
    .sort();
}

export function resolvePickupId(state: GroundTruth, layout: Layout = DEFAULT_LAYOUT): string | null {
  const target = cellAhead(state);

  if (isFacingDresser(state, layout)) {
    const open = openDrawerId(state);
    if (open) {
      const contents = state.drawers[open].contents;
      if (contents.length > 0) return contents.at(-1)!;
    }
  }

  const floor = garmentOnFloorCell(state, target);
  if (floor) return floor;

  const surface = surfaceGarmentsAhead(state, layout, target);
  return surface[0] ?? null;
}

export function floorOccupancy(state: GroundTruth): Set<string> {
  const occupied = new Set<string>();
  for (const garment of Object.values(state.garments)) {
    if (garment.location.kind === 'floor') occupied.add(cellKey(garment.location.cell));
  }
  return occupied;
}
