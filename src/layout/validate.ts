import type { Cell, Layout } from './types';
import { cellKey, cellsEqual, inBounds } from './types';

export class LayoutValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'LayoutValidationError';
  }
}

export function footprintSet(layout: Layout): Set<string> {
  const blocked = new Set<string>();
  for (const furniture of layout.furniture) {
    for (const cell of furniture.footprint) {
      const key = cellKey(cell);
      if (blocked.has(key)) {
        throw new LayoutValidationError(`overlapping furniture at ${key}`);
      }
      blocked.add(key);
    }
  }
  return blocked;
}

export function isWalkable(layout: Layout, cell: Cell, blocked = footprintSet(layout)): boolean {
  return inBounds(layout, cell) && !blocked.has(cellKey(cell));
}

export function walkableCells(layout: Layout): Cell[] {
  const blocked = footprintSet(layout);
  const cells: Cell[] = [];
  for (let z = 0; z < layout.grid.depth; z += 1) {
    for (let x = 0; x < layout.grid.width; x += 1) {
      const cell = { x, z };
      if (isWalkable(layout, cell, blocked)) cells.push(cell);
    }
  }
  return cells;
}

const NEIGHBORS: Cell[] = [
  { x: 0, z: -1 },
  { x: 1, z: 0 },
  { x: 0, z: 1 },
  { x: -1, z: 0 },
];

export function connectedComponent(layout: Layout, start: Cell): Set<string> {
  const blocked = footprintSet(layout);
  if (!isWalkable(layout, start, blocked)) return new Set();
  const seen = new Set<string>([cellKey(start)]);
  const queue: Cell[] = [start];
  while (queue.length) {
    const cur = queue.shift()!;
    for (const d of NEIGHBORS) {
      const next = { x: cur.x + d.x, z: cur.z + d.z };
      const key = cellKey(next);
      if (seen.has(key) || !isWalkable(layout, next, blocked)) continue;
      seen.add(key);
      queue.push(next);
    }
  }
  return seen;
}

export function validateLayout(layout: Layout): void {
  const blocked = footprintSet(layout);

  const checkCell = (cell: Cell, label: string) => {
    if (!inBounds(layout, cell)) {
      throw new LayoutValidationError(`${label} out of bounds: ${cellKey(cell)}`);
    }
  };

  for (const furniture of layout.furniture) {
    for (const cell of furniture.footprint) checkCell(cell, `${furniture.id} footprint`);
    for (const cell of furniture.interactionCells) {
      checkCell(cell, `${furniture.id} interaction`);
      if (blocked.has(cellKey(cell))) {
        throw new LayoutValidationError(
          `${furniture.id} interaction cell ${cellKey(cell)} is blocked`,
        );
      }
    }
    for (const slot of furniture.surfaceSlots) {
      checkCell(slot.pickupCell, `${furniture.id} slot ${slot.id} pickup`);
      checkCell(slot.cell, `${furniture.id} slot ${slot.id}`);
      const onFootprint = furniture.footprint.some((c) => cellsEqual(c, slot.cell));
      if (!onFootprint) {
        throw new LayoutValidationError(`surface slot ${slot.id} is not on ${furniture.id}`);
      }
      if (!isWalkable(layout, slot.pickupCell, blocked)) {
        throw new LayoutValidationError(
          `surface slot ${slot.id} pickup cell ${cellKey(slot.pickupCell)} is not walkable`,
        );
      }
      const adjacentToSlot =
        Math.abs(slot.cell.x - slot.pickupCell.x) + Math.abs(slot.cell.z - slot.pickupCell.z) === 1;
      if (!adjacentToSlot) {
        throw new LayoutValidationError(
          `surface slot ${slot.id} pickup cell is not adjacent to its edge cell`,
        );
      }
    }
  }

  for (const start of layout.robotStartCandidates) {
    checkCell(start, 'robot start');
    if (!isWalkable(layout, start, blocked)) {
      throw new LayoutValidationError(`blocked robot start ${cellKey(start)}`);
    }
  }

  if (layout.robotStartCandidates.length === 0) {
    throw new LayoutValidationError('no robot start candidates');
  }

  const walkable = walkableCells(layout);
  if (walkable.length === 0) throw new LayoutValidationError('no walkable cells');

  const originComponent = connectedComponent(layout, layout.robotStartCandidates[0]!);
  if (originComponent.size !== walkable.length) {
    throw new LayoutValidationError('walkable region is disconnected');
  }

  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  if (!dresser || dresser.interactionCells.length === 0) {
    throw new LayoutValidationError('dresser access zone is missing');
  }
  for (const cell of dresser.interactionCells) {
    if (!originComponent.has(cellKey(cell))) {
      throw new LayoutValidationError('dresser access zone cannot reach the rest of the room');
    }
  }

  const slotIds = new Set<string>();
  for (const slot of layout.garmentSlots) {
    if (slotIds.has(slot.id)) throw new LayoutValidationError(`duplicate garment slot ${slot.id}`);
    slotIds.add(slot.id);
    if (slot.kind === 'floor') {
      checkCell(slot.cell, `garment slot ${slot.id}`);
      if (!isWalkable(layout, slot.cell, blocked)) {
        throw new LayoutValidationError(`floor garment slot ${slot.id} is blocked`);
      }
      const hasStandCell = NEIGHBORS.some((d) =>
        isWalkable(layout, { x: slot.cell.x + d.x, z: slot.cell.z + d.z }, blocked),
      );
      if (!hasStandCell) {
        throw new LayoutValidationError(
          `floor garment slot ${slot.id} has no adjacent walkable stand cell`,
        );
      }
    } else {
      const furniture = layout.furniture.find((f) => f.id === slot.surface);
      const def = furniture?.surfaceSlots.find((s) => s.id === slot.slot);
      if (!def) {
        throw new LayoutValidationError(`unknown surface slot ${slot.surface}/${slot.slot}`);
      }
      if (!cellsEqual(def.pickupCell, slot.pickupCell)) {
        throw new LayoutValidationError(`pickup cell mismatch for ${slot.id}`);
      }
    }
  }

  if (layout.garmentSlots.length < 8) {
    throw new LayoutValidationError('default task needs at least eight garment slots');
  }
}
