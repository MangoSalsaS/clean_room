import { DEFAULT_LAYOUT } from '../layout/default';
import type { Layout } from '../layout/types';
import { DIRECTION_DELTA, inBounds } from '../layout/types';
import { footprintSet } from '../layout/validate';
import { rotateHeading, type Action, type ActionOutcome, type RejectionReason } from './actions';
import {
  isAtDresser,
  isComplete,
  isSorted,
  openDrawerId,
  resolvePickupId,
  garmentOnFloorCell,
} from './selectors';
import { cloneState, type GroundTruth } from './state';

function reject(
  state: GroundTruth,
  action: Action,
  reason: RejectionReason,
): { state: GroundTruth; outcome: ActionOutcome } {
  const next = cloneState(state);
  next.step += 1;
  return {
    state: next,
    outcome: {
      step: state.step,
      action,
      status: 'rejected',
      reason,
      sorted: isSorted(next),
      complete: isComplete(next),
    },
  };
}

function accept(prev: GroundTruth, next: GroundTruth, action: Action): {
  state: GroundTruth;
  outcome: ActionOutcome;
} {
  next.step = prev.step + 1;
  return {
    state: next,
    outcome: {
      step: prev.step,
      action,
      status: 'accepted',
      sorted: isSorted(next),
      complete: isComplete(next),
    },
  };
}

export function applyAction(
  state: GroundTruth,
  action: Action,
  layout: Layout = DEFAULT_LAYOUT,
): { state: GroundTruth; outcome: ActionOutcome } {
  switch (action.type) {
    case 'move':
      return applyMove(state, action, layout);
    case 'turn':
      return applyTurn(state, action);
    case 'pickup':
      return applyPickup(state, action, layout);
    case 'drop':
      return applyDrop(state, action, layout);
    case 'open_drawer':
      return applyOpen(state, action, layout);
    case 'close_drawer':
      return applyClose(state, action, layout);
  }
}

function applyMove(
  state: GroundTruth,
  action: Extract<Action, { type: 'move' }>,
  layout: Layout,
) {
  const delta = DIRECTION_DELTA[action.direction];
  const dest = { x: state.robot.cell.x + delta.x, z: state.robot.cell.z + delta.z };
  if (!inBounds(layout, dest)) return reject(state, action, 'out_of_bounds');
  if (footprintSet(layout).has(`${dest.x},${dest.z}`)) {
    return reject(state, action, 'cell_blocked');
  }
  const next = cloneState(state);
  next.robot.cell = dest;
  return accept(state, next, action);
}

function applyTurn(
  state: GroundTruth,
  action: Extract<Action, { type: 'turn' }>,
) {
  const next = cloneState(state);
  next.robot.heading = rotateHeading(state.robot.heading, action.direction);
  return accept(state, next, action);
}

function applyPickup(
  state: GroundTruth,
  action: Extract<Action, { type: 'pickup' }>,
  layout: Layout,
) {
  if (state.robot.heldItemId !== null) return reject(state, action, 'already_carrying');
  const itemId = resolvePickupId(state, layout);
  if (!itemId) return reject(state, action, 'nothing_to_pick_up');

  const next = cloneState(state);
  const garment = next.garments[itemId]!;
  if (garment.location.kind === 'drawer') {
    const drawer = next.drawers[garment.location.drawer];
    drawer.contents = drawer.contents.filter((id) => id !== itemId);
  }
  garment.location = { kind: 'held' };
  next.robot.heldItemId = itemId;
  return accept(state, next, action);
}

function applyDrop(
  state: GroundTruth,
  action: Extract<Action, { type: 'drop' }>,
  layout: Layout,
) {
  const heldId = state.robot.heldItemId;
  if (!heldId) return reject(state, action, 'not_carrying');

  const next = cloneState(state);
  const garment = next.garments[heldId]!;
  if (isAtDresser(state, layout)) {
    const open = openDrawerId(state);
    if (open) {
      next.drawers[open].contents.push(heldId);
      garment.location = { kind: 'drawer', drawer: open };
      next.robot.heldItemId = null;
      return accept(state, next, action);
    }
  }

  if (garmentOnFloorCell(state, state.robot.cell)) {
    return reject(state, action, 'floor_cell_occupied');
  }
  garment.location = { kind: 'floor', cell: { ...state.robot.cell } };
  next.robot.heldItemId = null;
  return accept(state, next, action);
}

function applyOpen(
  state: GroundTruth,
  action: Extract<Action, { type: 'open_drawer' }>,
  layout: Layout,
) {
  if (!isAtDresser(state, layout)) return reject(state, action, 'not_at_dresser');
  if (state.drawers[action.drawer].open) return reject(state, action, 'drawer_already_open');
  const other = openDrawerId(state);
  if (other) return reject(state, action, 'another_drawer_open');
  const next = cloneState(state);
  next.drawers[action.drawer].open = true;
  return accept(state, next, action);
}

function applyClose(
  state: GroundTruth,
  action: Extract<Action, { type: 'close_drawer' }>,
  layout: Layout,
) {
  if (!isAtDresser(state, layout)) return reject(state, action, 'not_at_dresser');
  const open = openDrawerId(state);
  if (!open) return reject(state, action, 'no_drawer_open');
  const next = cloneState(state);
  next.drawers[open].open = false;
  return accept(state, next, action);
}
