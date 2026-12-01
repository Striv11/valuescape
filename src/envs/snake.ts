import type { VectorEnv } from "../rl/types";
import { Rng } from "../rl/rng";

/** Headings: 0 up, 1 right, 2 down, 3 left. */
const DIRS = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
] as const;

/** Actions are relative to the heading: 0 straight, 1 turn right, 2 turn left. */
export const SNAKE_ACTIONS = 3;
export const SNAKE_OBS = 11;

export const FOOD_REWARD = 1;
export const DEATH_REWARD = -1;
export const SNAKE_STEP_REWARD = -0.01;

export interface SnakeOptions {
  width?: number;
  height?: number;
  /** Steps allowed without eating before the episode is truncated. */
  starveLimit?: number;
}

/** Deterministic (per seed) Snake with a compact 11-feature observation. */
export class Snake implements VectorEnv {
  readonly obsSize = SNAKE_OBS;
  readonly numActions = SNAKE_ACTIONS;
  readonly width: number;
  readonly height: number;
  readonly starveLimit: number;

  /** Head first. */
  body: [number, number][] = [];
  food: [number, number] = [0, 0];
  heading = 1;
  score = 0;
  done = false;
  private sinceFood = 0;

  constructor(
    private rng: Rng,
    opts: SnakeOptions = {},
  ) {
    this.width = opts.width ?? 6;
    this.height = opts.height ?? 6;
    if (this.width < 4 || this.height < 4) throw new Error("grid too small");
    this.starveLimit = opts.starveLimit ?? this.width * this.height * 2;
  }

  reset(): Float64Array {
    const cx = Math.floor(this.width / 2);
    const cy = Math.floor(this.height / 2);
    this.body = [
      [cx, cy],
      [cx - 1, cy],
      [cx - 2, cy],
    ];
    this.heading = 1;
    this.score = 0;
    this.done = false;
    this.sinceFood = 0;
    this.placeFood();
    return this.observe();
  }

  private occupied(x: number, y: number): boolean {
    return this.body.some(([bx, by]) => bx === x && by === y);
  }

  private placeFood(): void {
    const free: [number, number][] = [];
    for (let y = 0; y < this.height; y++)
      for (let x = 0; x < this.width; x++)
        if (!this.occupied(x, y)) free.push([x, y]);
    if (free.length === 0) return;
    this.food = free[this.rng.int(free.length)]!;
  }

  /** True if moving one cell along `heading` from the head is fatal. */
  private danger(heading: number): boolean {
    const [hx, hy] = this.body[0]!;
    const [dx, dy] = DIRS[heading]!;
    const x = hx + dx;
    const y = hy + dy;
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return true;
    // The tail cell will have moved away, so it is not an obstacle.
    const len = this.body.length;
    for (let i = 0; i < len - 1; i++) {
      const [bx, by] = this.body[i]!;
      if (bx === x && by === y) return true;
    }
    return false;
  }

  /** [danger straight/right/left, heading x4, food up/right/down/left]. */
  observe(): Float64Array {
    const h = this.heading;
    const [hx, hy] = this.body[0]!;
    const o = new Float64Array(SNAKE_OBS);
    o[0] = this.danger(h) ? 1 : 0;
    o[1] = this.danger((h + 1) % 4) ? 1 : 0;
    o[2] = this.danger((h + 3) % 4) ? 1 : 0;
    o[3 + h] = 1;
    o[7] = this.food[1] < hy ? 1 : 0;
    o[8] = this.food[0] > hx ? 1 : 0;
    o[9] = this.food[1] > hy ? 1 : 0;
    o[10] = this.food[0] < hx ? 1 : 0;
    return o;
  }

  step(action: number): { obs: Float64Array; reward: number; done: boolean } {
    if (this.done) throw new Error("episode finished; call reset()");
    if (action < 0 || action >= SNAKE_ACTIONS || !Number.isInteger(action))
      throw new Error(`invalid action ${action}`);
    this.heading =
      action === 0
        ? this.heading
        : action === 1
          ? (this.heading + 1) % 4
          : (this.heading + 3) % 4;

    if (this.danger(this.heading)) {
      this.done = true;
      return { obs: this.observe(), reward: DEATH_REWARD, done: true };
    }
    const [hx, hy] = this.body[0]!;
    const [dx, dy] = DIRS[this.heading]!;
    const head: [number, number] = [hx + dx, hy + dy];
    this.body.unshift(head);
    let reward = SNAKE_STEP_REWARD;
    if (head[0] === this.food[0] && head[1] === this.food[1]) {
      this.score++;
      this.sinceFood = 0;
      reward = FOOD_REWARD;
      if (this.body.length === this.width * this.height) {
        this.done = true; // board filled: win
      } else this.placeFood();
    } else {
      this.body.pop();
      this.sinceFood++;
      if (this.sinceFood >= this.starveLimit) this.done = true;
    }
    return { obs: this.observe(), reward, done: this.done };
  }
}
