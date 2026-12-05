import type { DrawerId } from '../layout/types';
import type { ActionOutcome } from '../sim/actions';
import type { Progress } from '../sim/selectors';

export interface HudView {
  seed: number;
  step: number;
  heading: string;
  selectedDrawer: DrawerId;
  held: string;
  progress: Progress;
  last: ActionOutcome | undefined;
}

export interface Hud {
  update(view: HudView): void;
}

export function createHud(root: HTMLElement): Hud {
  const selected = root.querySelector<HTMLElement>('[data-selected]');
  const held = root.querySelector<HTMLElement>('[data-held]');
  const progressEl = root.querySelector<HTMLElement>('[data-progress]');
  const last = root.querySelector<HTMLElement>('[data-last]');
  const seed = root.querySelector<HTMLElement>('[data-seed]');
  const step = root.querySelector<HTMLElement>('[data-step]');
  const heading = root.querySelector<HTMLElement>('[data-heading]');
  const tallyCorrect = document.querySelector<HTMLElement>('[data-tally-correct]');
  const tallyUntidy = document.querySelector<HTMLElement>('[data-tally-untidy]');

  return {
    update(view) {
      if (selected) selected.textContent = view.selectedDrawer;
      if (held) held.textContent = view.held;
      if (progressEl) {
        progressEl.textContent = `${view.progress.correct}/${view.progress.total}${
          view.progress.complete ? ' · complete' : view.progress.sorted ? ' · sorted' : ''
        }`;
      }
      if (tallyCorrect) tallyCorrect.textContent = String(view.progress.correct);
      if (tallyUntidy) {
        tallyUntidy.textContent = String(view.progress.total - view.progress.correct);
      }
      if (last) {
        last.textContent =
          view.last === undefined
            ? '—'
            : view.last.status === 'accepted'
              ? `${view.last.action.type} · accepted`
              : `${view.last.action.type} · rejected (${view.last.reason ?? ''})`;
      }
      if (seed) seed.textContent = String(view.seed);
      if (step) step.textContent = String(view.step);
      if (heading) heading.textContent = view.heading;
    },
  };
}
