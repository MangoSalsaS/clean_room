import { DEFAULT_LAYOUT } from '../layout/default';
import type { Layout } from '../layout/types';
import type { Action, ActionOutcome } from './actions';
import { applyAction } from './reducer';
import { isComplete, isSorted, progress, type Progress } from './selectors';
import { assertInvariants, cloneState, initialState, type GroundTruth } from './state';

export class Episode {
  private current: GroundTruth;
  private outcomes: ActionOutcome[] = [];
  readonly layout: Layout;

  constructor(seed = 0, layout: Layout = DEFAULT_LAYOUT) {
    this.layout = layout;
    this.current = initialState(seed, layout);
    assertInvariants(this.current, layout);
  }

  get log(): readonly ActionOutcome[] {
    return this.outcomes;
  }

  act(action: Action): ActionOutcome {
    const { state, outcome } = applyAction(this.current, action, this.layout);
    this.current = state;
    this.outcomes.push(outcome);
    return outcome;
  }

  debugState(): Readonly<GroundTruth> {
    return this.current;
  }

  task(): Progress {
    return progress(this.current);
  }

  isSorted(): boolean {
    return isSorted(this.current);
  }

  isComplete(): boolean {
    return isComplete(this.current);
  }

  digest(): string {
    return fnv1a(stableStringify(this.current));
  }

  reset(seed = this.current.seed, garmentCount?: number): void {
    this.current = initialState(seed, this.layout);
    if (garmentCount !== undefined) {
      const ids = Object.keys(this.current.garments).sort();
      if (!Number.isInteger(garmentCount) || garmentCount < 1 || garmentCount > ids.length) {
        throw new Error(`garmentCount must be in [1, ${ids.length}]`);
      }
      const offset = (seed >>> 0) % ids.length;
      const keep = new Set(Array.from({ length: garmentCount }, (_, i) => ids[(offset + i) % ids.length]!));
      for (const id of ids) if (!keep.has(id)) delete this.current.garments[id];
    }
    this.outcomes = [];
    assertInvariants(this.current, this.layout);
  }

  cloneCurrent(): GroundTruth {
    return cloneState(this.current);
  }
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value) ?? 'null';
  }
  if (Array.isArray(value)) {
    return `[${value.map(stableStringify).join(',')}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>).sort(([a], [b]) =>
    a < b ? -1 : a > b ? 1 : 0,
  );
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${stableStringify(v)}`).join(',')}}`;
}

function fnv1a(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}
