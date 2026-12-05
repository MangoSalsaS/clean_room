/** Mulberry32: returns the next float in [0, 1) and the updated cursor. */
export function nextRng(rng: number): { value: number; rng: number } {
  let t = (rng + 0x6d2b79f5) | 0;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  const value = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  return { value, rng: (rng + 0x6d2b79f5) >>> 0 };
}

export function pickIndex(rng: number, length: number): { index: number; rng: number } {
  const next = nextRng(rng);
  return { index: Math.floor(next.value * length), rng: next.rng };
}

export function shuffle<T>(items: T[], rng: number): { items: T[]; rng: number } {
  const copy = [...items];
  let cursor = rng;
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const picked = pickIndex(cursor, i + 1);
    cursor = picked.rng;
    const j = picked.index;
    const tmp = copy[i]!;
    copy[i] = copy[j]!;
    copy[j] = tmp;
  }
  return { items: copy, rng: cursor };
}
