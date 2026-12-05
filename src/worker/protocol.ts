/** Typed messages between the UI thread and the training worker. */
export type AlgoName = "dqn" | "ppo";
export type EnvName = "gridworld" | "snake";

/** One rendered Snake board state. Cells are [x, y], head first. */
export interface SnakeFrame {
  width: number;
  height: number;
  body: [number, number][];
  food: [number, number];
  score: number;
}

export interface TrainConfig {
  algo: AlgoName;
  env: EnvName;
  seed: number;
  /** Episodes to run per progress report. */
  batch: number;
}

export type Command =
  | { type: "start"; config: TrainConfig }
  | { type: "pause" }
  | { type: "resume" }
  | { type: "reset" }
  /** Change episodes-per-report while running (the UI speed control). */
  | { type: "speed"; batch: number };

export type Event =
  | { type: "ready" }
  | {
      type: "progress";
      episode: number;
      /** Returns of the episodes in this batch. */
      returns: number[];
      /** DQN exploration rate; null for PPO. */
      epsilon: number | null;
      /** PPO mean policy entropy (nats); null for DQN. */
      entropy: number | null;
      /** Gridworld only: max-Q (DQN) or critic value (PPO) per state, else empty. */
      values: number[];
      /** Gridworld only: greedy action per state, else empty. */
      policy: number[];
      /** Snake only: frames of one greedy demo episode (capped), else empty. */
      frames: SnakeFrame[];
    }
  | { type: "status"; running: boolean }
  | { type: "error"; message: string };

export function isCommand(x: unknown): x is Command {
  if (typeof x !== "object" || x === null) return false;
  const t = (x as { type?: unknown }).type;
  if (t === "pause" || t === "resume" || t === "reset") return true;
  if (t === "speed") {
    const b = (x as { batch?: unknown }).batch;
    return Number.isInteger(b) && (b as number) > 0;
  }
  if (t !== "start") return false;
  const c = (x as { config?: Partial<TrainConfig> }).config;
  return (
    !!c &&
    (c.algo === "dqn" || c.algo === "ppo") &&
    (c.env === "gridworld" || c.env === "snake") &&
    Number.isInteger(c.seed) &&
    Number.isInteger(c.batch) &&
    (c.batch as number) > 0
  );
}
