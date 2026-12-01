/** Typed messages between the UI thread and the training worker. */
export type AlgoName = "dqn";
export type EnvName = "gridworld" | "snake";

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
  | { type: "reset" };

export type Event =
  | { type: "ready" }
  | {
      type: "progress";
      episode: number;
      /** Returns of the episodes in this batch. */
      returns: number[];
      epsilon: number;
    }
  | { type: "status"; running: boolean }
  | { type: "error"; message: string };

export function isCommand(x: unknown): x is Command {
  if (typeof x !== "object" || x === null) return false;
  const t = (x as { type?: unknown }).type;
  if (t === "pause" || t === "resume" || t === "reset") return true;
  if (t !== "start") return false;
  const c = (x as { config?: Partial<TrainConfig> }).config;
  return (
    !!c &&
    c.algo === "dqn" &&
    (c.env === "gridworld" || c.env === "snake") &&
    Number.isInteger(c.seed) &&
    Number.isInteger(c.batch) &&
    (c.batch as number) > 0
  );
}
