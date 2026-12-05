import type { Episode } from '../sim/episode';
import { progress } from '../sim/selectors';

type Tone = 'good' | 'warn' | 'bad' | undefined;
type Row = readonly [label: string, value: string, tone?: Tone];

export interface DebugPanel {
  toggle(): void;
  readonly visible: boolean;
  update(episode: Episode): void;
}

export function createDebugPanel(root: HTMLElement): DebugPanel {
  const panel = document.createElement('div');
  panel.id = 'gt-panel';
  panel.hidden = true;
  root.appendChild(panel);

  let visible = false;

  return {
    get visible() {
      return visible;
    },
    toggle() {
      visible = !visible;
      panel.hidden = !visible;
    },
    update(episode) {
      if (!visible) return;
      panel.replaceChildren(...sections(episode).map(buildSection));
    },
  };
}

function sections(episode: Episode): Array<[string, Row[]]> {
  const s = episode.debugState();
  const p = progress(s);
  const last = episode.log.at(-1);
  const garments = Object.values(s.garments).sort((a, b) => a.id.localeCompare(b.id));

  const rows: Array<[string, Row[]]> = [
    [
      'episode',
      [
        ['status', p.complete ? 'complete' : p.sorted ? 'sorted' : 'in progress', p.complete ? 'good' : undefined],
        ['seed', String(s.seed)],
        ['step', String(s.step)],
        ['digest', episode.digest()],
        ['layout', `${s.layout.id} v${s.layout.version}`],
      ],
    ],
    [
      'robot',
      [
        ['cell', `${s.robot.cell.x},${s.robot.cell.z}`],
        ['heading', s.robot.heading],
        ['held', s.robot.heldItemId ?? 'none'],
      ],
    ],
    [
      'progress',
      [
        ['correct', `${p.correct}/${p.total}`],
        ['loose', String(p.loose)],
        ['misplaced', String(p.misplaced), p.misplaced ? 'warn' : undefined],
      ],
    ],
    [
      'drawers',
      Object.values(s.drawers).map((d) => [
        d.id,
        `${d.open ? 'open' : 'closed'} · ${d.contents.join(',') || 'empty'}`,
        d.open ? 'warn' : undefined,
      ]),
    ],
    [
      'garments',
      garments.map((g) => [
        g.id,
        `${g.variant} · ${g.appearance.colorId} · ${loc(g.location)}`,
        g.location.kind === 'drawer' ? undefined : 'warn',
      ]),
    ],
  ];

  if (last) {
    rows.push([
      'last action',
      [
        ['action', JSON.stringify(last.action)],
        last.status === 'rejected'
          ? (['outcome', `rejected · ${last.reason ?? ''}`, 'warn'] as Row)
          : (['outcome', 'accepted', 'good'] as Row),
      ],
    ]);
  }
  return rows;
}

function loc(location: { kind: string; cell?: { x: number; z: number }; drawer?: string; slot?: string }): string {
  if (location.kind === 'floor' && location.cell) return `floor ${location.cell.x},${location.cell.z}`;
  if (location.kind === 'surface') return `surface ${location.slot}`;
  if (location.kind === 'drawer') return `drawer ${location.drawer}`;
  return location.kind;
}

function buildSection([title, rows]: [string, Row[]]): HTMLElement {
  const group = document.createElement('div');
  group.className = 'group';
  const heading = document.createElement('h2');
  heading.textContent = title;
  group.appendChild(heading);
  for (const [label, value, tone] of rows) {
    const row = document.createElement('div');
    row.className = 'row';
    const key = document.createElement('span');
    key.textContent = label;
    const val = document.createElement('span');
    val.textContent = value;
    if (tone) val.className = tone;
    row.append(key, val);
    group.appendChild(row);
  }
  return group;
}
