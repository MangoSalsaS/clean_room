import { DEFAULT_LAYOUT } from '../layout/default';
import type { Cell, Direction, Layout } from '../layout/types';
import { DIRECTION_DELTA, DIRECTIONS, cellKey, cellsEqual } from '../layout/types';
import { isWalkable } from '../layout/validate';
import { rotateHeading, type Action } from './actions';
import { applyAction } from './reducer';
import { isAtDresser, isComplete, isSorted, openDrawerId } from './selectors';
import { DRAWER_FOR_CATEGORY, cloneState, type GroundTruth } from './state';

const NEIGHBORS: Direction[] = ['north', 'east', 'south', 'west'];

export interface InteractionPose {
  cell: Cell;
  heading: Direction;
}

export function headingFromTo(from: Cell, to: Cell): Direction | null {
  const dx = to.x - from.x;
  const dz = to.z - from.z;
  for (const dir of DIRECTIONS) {
    const delta = DIRECTION_DELTA[dir];
    if (delta.x === dx && delta.z === dz) return dir;
  }
  return null;
}

export function turnToward(current: Direction, desired: Direction): Extract<Action, { type: 'turn' }> {
  if (rotateHeading(current, 'right') === desired) return { type: 'turn', direction: 'right' };
  if (rotateHeading(current, 'left') === desired) return { type: 'turn', direction: 'left' };
  return { type: 'turn', direction: 'right' };
}

function shortestPath(layout: Layout, from: Cell, to: Cell): Direction[] | null {
  if (cellsEqual(from, to)) return [];
  if (!isWalkable(layout, to)) return null;

  const queue: Cell[] = [from];
  const came = new Map<string, { cell: Cell; dir: Direction | null }>();
  came.set(cellKey(from), { cell: from, dir: null });

  while (queue.length) {
    const cur = queue.shift()!;
    if (cellsEqual(cur, to)) break;
    for (const dir of NEIGHBORS) {
      const d = DIRECTION_DELTA[dir];
      const next = { x: cur.x + d.x, z: cur.z + d.z };
      const key = cellKey(next);
      if (came.has(key) || !isWalkable(layout, next)) continue;
      came.set(key, { cell: cur, dir });
      queue.push(next);
    }
  }

  if (!came.has(cellKey(to))) return null;

  const steps: Direction[] = [];
  let cursor = to;
  while (!cellsEqual(cursor, from)) {
    const prev = came.get(cellKey(cursor));
    if (!prev || prev.dir === null) return null;
    steps.push(prev.dir);
    cursor = prev.cell;
  }
  steps.reverse();
  return steps;
}

export function firstMoveToward(layout: Layout, from: Cell, to: Cell): Direction | null {
  const path = shortestPath(layout, from, to);
  if (!path || path.length === 0) return null;
  return path[0]!;
}

function pathLength(layout: Layout, from: Cell, to: Cell): number | null {
  const path = shortestPath(layout, from, to);
  return path === null ? null : path.length;
}

function nearestAccess(layout: Layout, from: Cell): Cell {
  const dresser = layout.furniture.find((f) => f.type === 'dresser')!;
  let best = dresser.interactionCells[0]!;
  let bestDist = Infinity;
  for (const cell of dresser.interactionCells) {
    const dist = Math.abs(cell.x - from.x) + Math.abs(cell.z - from.z);
    if (dist < bestDist) {
      best = cell;
      bestDist = dist;
    }
  }
  return best;
}

function moveTo(layout: Layout, state: GroundTruth, dest: Cell): Action {
  const dir = firstMoveToward(layout, state.robot.cell, dest);
  if (!dir) throw new Error(`no path from ${cellKey(state.robot.cell)} to ${cellKey(dest)}`);
  return { type: 'move', direction: dir };
}

function face(state: GroundTruth, heading: Direction): Action | null {
  if (state.robot.heading === heading) return null;
  return turnToward(state.robot.heading, heading);
}

function headingFacingDresser(state: GroundTruth, layout: Layout): Direction | null {
  const dresser = layout.furniture.find((f) => f.type === 'dresser');
  if (!dresser) return null;
  for (const dir of DIRECTIONS) {
    const delta = DIRECTION_DELTA[dir];
    const ahead = { x: state.robot.cell.x + delta.x, z: state.robot.cell.z + delta.z };
    if (dresser.footprint.some((c) => cellsEqual(c, ahead))) return dir;
  }
  return null;
}

function floorStandPose(layout: Layout, from: Cell, garmentCell: Cell): InteractionPose | null {
  let best: InteractionPose | null = null;
  let bestDist = Infinity;
  for (const dir of DIRECTIONS) {
    const delta = DIRECTION_DELTA[dir];
    const neighbor = { x: garmentCell.x + delta.x, z: garmentCell.z + delta.z };
    if (!isWalkable(layout, neighbor)) continue;
    const dist = pathLength(layout, from, neighbor);
    if (dist === null) continue;
    const heading = headingFromTo(neighbor, garmentCell);
    if (!heading) continue;
    if (dist < bestDist) {
      bestDist = dist;
      best = { cell: neighbor, heading };
    }
  }
  return best;
}

function surfaceSlotCell(
  layout: Layout,
  location: { surface: string; slot: string },
): Cell | null {
  const furniture = layout.furniture.find((f) => f.id === location.surface);
  const slot = furniture?.surfaceSlots.find((s) => s.id === location.slot);
  return slot?.cell ?? null;
}

function nextTarget(state: GroundTruth) {
  const garments = Object.values(state.garments).sort((a, b) => a.id.localeCompare(b.id));
  return (
    garments.find((g) => g.location.kind === 'floor' || g.location.kind === 'surface') ??
    garments.find(
      (g) =>
        g.location.kind === 'drawer' && g.location.drawer !== DRAWER_FOR_CATEGORY[g.category],
    ) ??
    null
  );
}

function approachPose(state: GroundTruth, pose: InteractionPose, layout: Layout): Action {
  if (!cellsEqual(state.robot.cell, pose.cell)) return moveTo(layout, state, pose.cell);
  return face(state, pose.heading) ?? { type: 'pickup' };
}

export function nextOracleAction(
  state: GroundTruth,
  layout: Layout = DEFAULT_LAYOUT,
): Action | null {
  if (isComplete(state)) return null;

  const access = nearestAccess(layout, state.robot.cell);
  const atDresser = isAtDresser(state, layout);
  const open = openDrawerId(state);

  if (state.robot.heldItemId) {
    const held = state.garments[state.robot.heldItemId]!;
    const needed = DRAWER_FOR_CATEGORY[held.category];
    if (!atDresser) return moveTo(layout, state, access);
    if (open === needed) return { type: 'drop' };
    if (open) return { type: 'close_drawer' };
    return { type: 'open_drawer', drawer: needed };
  }

  if (isSorted(state)) {
    if (!atDresser) return moveTo(layout, state, access);
    return { type: 'close_drawer' };
  }

  const target = nextTarget(state);
  if (!target) {
    if (open) {
      if (!atDresser) return moveTo(layout, state, access);
      return { type: 'close_drawer' };
    }
    return null;
  }

  if (target.location.kind === 'drawer') {
    if (!atDresser) return moveTo(layout, state, access);
    if (open === target.location.drawer) {
      const desired = headingFacingDresser(state, layout);
      if (desired) {
        const turn = face(state, desired);
        if (turn) return turn;
      }
      return { type: 'pickup' };
    }
    if (open) return { type: 'close_drawer' };
    return { type: 'open_drawer', drawer: target.location.drawer };
  }

  if (target.location.kind === 'floor') {
    const pose = floorStandPose(layout, state.robot.cell, target.location.cell);
    if (!pose) return null;
    return approachPose(state, pose, layout);
  }

  if (target.location.kind === 'surface') {
    const slotCell = surfaceSlotCell(layout, target.location);
    if (!slotCell) return null;
    const heading = headingFromTo(target.location.pickupCell, slotCell);
    if (!heading) return null;
    return approachPose(
      state,
      { cell: target.location.pickupCell, heading },
      layout,
    );
  }
  return { type: 'pickup' };
}

export function oracleTrace(
  start: GroundTruth,
  layout: Layout = DEFAULT_LAYOUT,
  limit = 400,
): Action[] {
  const actions: Action[] = [];
  let state = cloneState(start);
  for (let i = 0; i < limit; i += 1) {
    const action = nextOracleAction(state, layout);
    if (!action) break;
    actions.push(action);
    state = applyAction(state, action, layout).state;
  }
  return actions;
}
