import type { Action } from '../sim/actions';
import type { DrawerId } from '../layout/types';

export const DRAWER_KEYS: Record<string, DrawerId> = {
  '1': 'top_left',
  '2': 'top_right',
  '3': 'middle',
  '4': 'bottom',
};

export const MOVE_KEYS: Record<string, Action> = {
  ArrowLeft: { type: 'move', direction: 'west' },
  ArrowRight: { type: 'move', direction: 'east' },
  ArrowUp: { type: 'move', direction: 'north' },
  ArrowDown: { type: 'move', direction: 'south' },
};

export const TURN_KEYS: Record<string, Action> = {
  q: { type: 'turn', direction: 'left' },
  Q: { type: 'turn', direction: 'left' },
  e: { type: 'turn', direction: 'right' },
  E: { type: 'turn', direction: 'right' },
};

export interface KeyboardHooks {
  act(action: Action): void;
  reset(): void;
  nextSeed(): void;
  toggleDebug(): void;
  selectDrawer(drawer: DrawerId): void;
}

export interface KeyboardInput {
  dispose(): void;
}

function isTextEntry(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  return ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
}

export function createKeyboardInput(hooks: KeyboardHooks): KeyboardInput {
  let selectedDrawer: DrawerId = 'top_left';

  const onKeyDown = (event: KeyboardEvent) => {
    if (isTextEntry(event.target) || event.metaKey || event.ctrlKey || event.altKey) return;

    const move = MOVE_KEYS[event.key];
    if (move) {
      hooks.act(move);
      event.preventDefault();
      return;
    }

    const turn = TURN_KEYS[event.key];
    if (turn) {
      hooks.act(turn);
      event.preventDefault();
      return;
    }

    const drawer = DRAWER_KEYS[event.key];
    if (drawer) {
      selectedDrawer = drawer;
      hooks.selectDrawer(drawer);
      event.preventDefault();
      return;
    }

    switch (event.key) {
      case 'p':
      case 'P':
      case ' ':
        hooks.act({ type: 'pickup' });
        event.preventDefault();
        break;
      case 'd':
      case 'D':
        hooks.act({ type: 'drop' });
        event.preventDefault();
        break;
      case 'o':
      case 'O':
        hooks.act({ type: 'open_drawer', drawer: selectedDrawer });
        event.preventDefault();
        break;
      case 'c':
      case 'C':
        hooks.act({ type: 'close_drawer' });
        event.preventDefault();
        break;
      case 'r':
      case 'R':
        hooks.reset();
        event.preventDefault();
        break;
      case 'n':
      case 'N':
        hooks.nextSeed();
        event.preventDefault();
        break;
      case 'g':
      case 'G':
        hooks.toggleDebug();
        event.preventDefault();
        break;
      default:
        break;
    }
  };

  window.addEventListener('keydown', onKeyDown);
  return {
    dispose() {
      window.removeEventListener('keydown', onKeyDown);
    },
  };
}
