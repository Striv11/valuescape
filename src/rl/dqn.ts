import { OneHotEnv, isVectorEnv } from "./types";
import type { DiscreteEnv, VectorEnv } from "./types";
import { Rng } from "./rng";
import { Adam, Mlp } from "../nn/mlp";

export interface DqnConfig {
  gamma: number;
  lr: number;
  batchSize: number;
  bufferSize: number;
  /** Env steps before learning starts. */
  warmup: number;
  /** Env steps between target-network syncs. */
  targetSync: number;
  epsStart: number;
  epsEnd: number;
  /** Env steps over which epsilon decays linearly. */
  epsDecaySteps: number;
  hidden: number[];
}

export const DEFAULT_DQN: DqnConfig = {
  gamma: 0.95,
  lr: 0.005,
  batchSize: 32,
  bufferSize: 5000,
  warmup: 200,
  targetSync: 100,
  epsStart: 1,
  epsEnd: 0.05,
  epsDecaySteps: 3000,
  hidden: [32],
};

interface Transition {
  s: Float64Array;
  a: number;
  r: number;
  s2: Float64Array;
  done: boolean;
}

/** Fixed-size ring buffer with uniform sampling. */
export class ReplayBuffer {
  private items: Transition[] = [];
  private head = 0;

  constructor(readonly capacity: number) {}

  get size(): number {
    return this.items.length;
  }

  push(t: Transition): void {
    if (this.items.length < this.capacity) this.items.push(t);
    else {
      this.items[this.head] = t;
      this.head = (this.head + 1) % this.capacity;
    }
  }

  sample(n: number, rng: Rng): Transition[] {
    const out: Transition[] = [];
    for (let i = 0; i < n; i++)
      out.push(this.items[rng.int(this.items.length)]!);
    return out;
  }
}

/** DQN with experience replay and a periodically synced target network. */
export class Dqn {
  readonly online: Mlp;
  private target: Mlp;
  private opt: Adam;
  private buffer: ReplayBuffer;
  private env: VectorEnv;
  private steps = 0;

  constructor(
    env: DiscreteEnv | VectorEnv,
    private rng: Rng,
    readonly cfg: DqnConfig = DEFAULT_DQN,
  ) {
    this.env = isVectorEnv(env) ? env : new OneHotEnv(env);
    const sizes = [this.env.obsSize, ...cfg.hidden, env.numActions];
    this.online = new Mlp(sizes, rng);
    this.target = new Mlp(sizes, rng);
    this.target.copyFrom(this.online);
    this.opt = new Adam(this.online, cfg.lr);
    this.buffer = new ReplayBuffer(cfg.bufferSize);
  }

  get epsilon(): number {
    const f = Math.min(1, this.steps / this.cfg.epsDecaySteps);
    return this.cfg.epsStart + f * (this.cfg.epsEnd - this.cfg.epsStart);
  }

  /** Accepts a raw observation, or a state index for one-hot envs. */
  private encode(obs: number | Float64Array): Float64Array {
    if (typeof obs !== "number") return obs;
    const v = new Float64Array(this.env.obsSize);
    v[obs] = 1;
    return v;
  }

  qValues(state: number | Float64Array): Float64Array {
    return Float64Array.from(this.online.forward(this.encode(state)));
  }

  /** V(s) = max_a Q(s, a): feeds the value-function heatmap. */
  value(state: number | Float64Array): number {
    return Math.max(...this.qValues(state));
  }

  greedy(state: number | Float64Array): number {
    const qs = this.qValues(state);
    let best = 0;
    for (let a = 1; a < qs.length; a++) if (qs[a]! > qs[best]!) best = a;
    return best;
  }

  act(state: number | Float64Array): number {
    return this.rng.next() < this.epsilon
      ? this.rng.int(this.env.numActions)
      : this.greedy(state);
  }

  /** One minibatch update; returns the mean squared TD error. */
  private learn(): number {
    const { batchSize, gamma } = this.cfg;
    const batch = this.buffer.sample(batchSize, this.rng);
    const grad = new Float64Array(this.env.numActions);
    this.online.zeroGrad();
    let loss = 0;
    for (const t of batch) {
      let target = t.r;
      if (!t.done) {
        const next = this.target.forward(this.encode(t.s2));
        target += gamma * Math.max(...next);
      }
      const q = this.online.forward(this.encode(t.s));
      const diff = q[t.a]! - target;
      loss += diff * diff;
      grad.fill(0);
      grad[t.a] = Math.max(-1, Math.min(1, diff)); // Huber gradient
      this.online.backward(grad);
    }
    this.opt.step(1 / batchSize);
    return loss / batchSize;
  }

  /** Runs one episode, learning online. Returns the undiscounted return. */
  runEpisode(): number {
    let s = this.env.reset();
    let total = 0;
    for (;;) {
      const a = this.act(s);
      const { obs: s2, reward, done } = this.env.step(a);
      this.buffer.push({ s, a, r: reward, s2, done });
      this.steps++;
      if (this.steps >= this.cfg.warmup) this.learn();
      if (this.steps % this.cfg.targetSync === 0)
        this.target.copyFrom(this.online);
      total += reward;
      s = s2;
      if (done) return total;
    }
  }
}
