import type { DiscreteEnv, StepResult } from "../rl/types";

/** Actions: 0 up, 1 right, 2 down, 3 left. */
export const ACTIONS = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
] as const;

export interface GridSpec {
  width: number;
  height: number;
  start: [number, number];
  goal: [number, number];
  walls: [number, number][];
  /** Cells that end the episode with a large penalty. */
  pits: [number, number][];
}

export const STEP_REWARD = -0.04;
export const GOAL_REWARD = 1;
export const PIT_REWARD = -1;

export function parseGrid(rows: string[]): GridSpec {
  const spec: GridSpec = {
    width: rows[0]?.length ?? 0,
    height: rows.length,
    start: [0, 0],
    goal: [0, 0],
    walls: [],
    pits: [],
  };
  let hasStart = false;
  let hasGoal = false;
  rows.forEach((row, y) => {
    if (row.length !== spec.width)
      throw new Error(`row ${y} has inconsistent width`);
    [...row].forEach((ch, x) => {
      if (ch === "S") {
        spec.start = [x, y];
        hasStart = true;
      } else if (ch === "G") {
        spec.goal = [x, y];
        hasGoal = true;
      } else if (ch === "#") spec.walls.push([x, y]);
      else if (ch === "^") spec.pits.push([x, y]);
      else if (ch !== ".") throw new Error(`unknown cell '${ch}' at ${x},${y}`);
    });
  });
  if (!hasStart || !hasGoal) throw new Error("grid needs one S and one G");
  return spec;
}

export const CLASSIC_GRID = ["...#G", ".#...", ".#.#^", "...#.", "S...."];

/** Deterministic gridworld; bumping into walls or edges leaves you in place. */
export class GridWorld implements DiscreteEnv {
  readonly numActions = 4;
  readonly numStates: number;
  readonly maxSteps: number;
  private x = 0;
  private y = 0;
  private steps = 0;
  private wall: Set<number>;
  private pit: Set<number>;

  constructor(readonly spec: GridSpec) {
    this.numStates = spec.width * spec.height;
    this.maxSteps = this.numStates * 4;
    this.wall = new Set(spec.walls.map(([x, y]) => y * spec.width + x));
    this.pit = new Set(spec.pits.map(([x, y]) => y * spec.width + x));
  }

  stateOf(x: number, y: number): number {
    return y * this.spec.width + x;
  }

  isWall(state: number): boolean {
    return this.wall.has(state);
  }

  reset(): number {
    [this.x, this.y] = this.spec.start;
    this.steps = 0;
    return this.stateOf(this.x, this.y);
  }

  step(action: number): StepResult {
    const d = ACTIONS[action];
    if (!d) throw new Error(`invalid action ${action}`);
    const nx = this.x + d[0];
    const ny = this.y + d[1];
    const inside =
      nx >= 0 && ny >= 0 && nx < this.spec.width && ny < this.spec.height;
    if (inside && !this.wall.has(this.stateOf(nx, ny))) {
      this.x = nx;
      this.y = ny;
    }
    this.steps++;
    const state = this.stateOf(this.x, this.y);
    if (this.x === this.spec.goal[0] && this.y === this.spec.goal[1]) {
      return { state, reward: GOAL_REWARD, done: true };
    }
    if (this.pit.has(state)) return { state, reward: PIT_REWARD, done: true };
    return { state, reward: STEP_REWARD, done: this.steps >= this.maxSteps };
  }
}
