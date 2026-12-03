/** Pure helpers for the UI: colour scales, smoothing and keyboard mapping. */

export type ThemeName = "light" | "dark";

/** Moving average with a trailing window; output has the same length. */
export function smooth(xs: readonly number[], window: number): number[] {
  if (window < 1) throw new Error("window must be >= 1");
  const out: number[] = [];
  let sum = 0;
  for (let i = 0; i < xs.length; i++) {
    sum += xs[i] as number;
    if (i >= window) sum -= xs[i - window] as number;
    out.push(sum / Math.min(i + 1, window));
  }
  return out;
}

/**
 * Diverging colour for a value in [lo, hi]: negative values lean red, positive
 * green, zero neutral. Returns a CSS rgb() string. Clamps out-of-range input.
 */
export function valueColor(
  v: number,
  lo: number,
  hi: number,
  theme: ThemeName,
): string {
  const neutral = theme === "dark" ? [38, 42, 52] : [244, 245, 247];
  const neg = [214, 76, 76];
  const pos = [46, 160, 100];
  let t = 0;
  let target = pos;
  if (v >= 0) {
    t = hi > 0 ? Math.min(v / hi, 1) : 0;
  } else {
    t = lo < 0 ? Math.min(v / lo, 1) : 0;
    target = neg;
  }
  const c = neutral.map((n, i) =>
    Math.round(n + ((target[i] as number) - n) * t),
  );
  return `rgb(${c.join(",")})`;
}

export type Shortcut =
  "toggle" | "reset" | "faster" | "slower" | "theme" | null;

export function shortcutFor(key: string): Shortcut {
  switch (key) {
    case " ":
      return "toggle";
    case "r":
    case "R":
      return "reset";
    case "+":
    case "=":
    case "ArrowUp":
      return "faster";
    case "-":
    case "ArrowDown":
      return "slower";
    case "t":
    case "T":
      return "theme";
    default:
      return null;
  }
}

/** Speed levels are episodes per progress report. */
export const SPEEDS = [1, 2, 5, 10, 25, 50] as const;

export function stepSpeed(index: number, dir: 1 | -1): number {
  return Math.min(SPEEDS.length - 1, Math.max(0, index + dir));
}
