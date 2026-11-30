import type { DiscreteEnv } from "./types";
import { Rng } from "./rng";

export interface QConfig {
  alpha: number;
  gamma: number;
  epsilon: number;
}

export const DEFAULT_Q: QConfig = { alpha: 0.5, gamma: 0.95, epsilon: 0.2 };

/** Tabular Q-learning with an epsilon-greedy behaviour policy. */
export class QLearner {
  readonly q: Float64Array;

  constructor(
    private env: DiscreteEnv,
    private rng: Rng,
    readonly cfg: QConfig = DEFAULT_Q,
  ) {
    this.q = new Float64Array(env.numStates * env.numActions);
  }

  qValues(state: number): Float64Array {
    const n = this.env.numActions;
    return this.q.subarray(state * n, state * n + n);
  }

  /** V(s) = max_a Q(s, a): feeds the value-function heatmap. */
  value(state: number): number {
    return Math.max(...this.qValues(state));
  }

  greedy(state: number): number {
    const qs = this.qValues(state);
    let best = 0;
    for (let a = 1; a < qs.length; a++) if (qs[a]! > qs[best]!) best = a;
    return best;
  }

  act(state: number): number {
    return this.rng.next() < this.cfg.epsilon
      ? this.rng.int(this.env.numActions)
      : this.greedy(state);
  }

  /** Runs one episode, learning online. Returns the undiscounted return. */
  runEpisode(): number {
    let s = this.env.reset();
    let total = 0;
    for (;;) {
      const a = this.act(s);
      const { state: s2, reward, done } = this.env.step(a);
      const target = reward + (done ? 0 : this.cfg.gamma * this.value(s2));
      const i = s * this.env.numActions + a;
      this.q[i] = this.q[i]! + this.cfg.alpha * (target - this.q[i]!);
      total += reward;
      s = s2;
      if (done) return total;
    }
  }
}
