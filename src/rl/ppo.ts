import { OneHotEnv, isVectorEnv } from "./types";
import type { DiscreteEnv, VectorEnv } from "./types";
import { Rng } from "./rng";
import { Adam, Mlp } from "../nn/mlp";

export interface PpoConfig {
  gamma: number;
  /** GAE lambda. */
  lambda: number;
  /** Surrogate clipping range epsilon. */
  clip: number;
  lr: number;
  /** Env steps collected per iteration. */
  rolloutSteps: number;
  epochs: number;
  minibatch: number;
  entropyCoef: number;
  valueCoef: number;
  hidden: number[];
}

export const DEFAULT_PPO: PpoConfig = {
  gamma: 0.99,
  lambda: 0.95,
  clip: 0.2,
  lr: 0.005,
  rolloutSteps: 256,
  epochs: 4,
  minibatch: 64,
  entropyCoef: 0.01,
  valueCoef: 0.5,
  hidden: [32],
};

/**
 * Generalised advantage estimation. `dones[t]` means the episode ended after
 * step t (no bootstrapping across it). `lastValue` bootstraps the final step.
 * Returns advantages and value targets (advantage + value).
 */
export function computeGae(
  rewards: ArrayLike<number>,
  values: ArrayLike<number>,
  dones: ArrayLike<boolean>,
  lastValue: number,
  gamma: number,
  lambda: number,
): { advantages: Float64Array; returns: Float64Array } {
  const n = rewards.length;
  const advantages = new Float64Array(n);
  const returns = new Float64Array(n);
  let gae = 0;
  for (let t = n - 1; t >= 0; t--) {
    const nonTerminal = dones[t] ? 0 : 1;
    const next = t === n - 1 ? lastValue : values[t + 1]!;
    const delta = rewards[t]! + gamma * next * nonTerminal - values[t]!;
    gae = delta + gamma * lambda * nonTerminal * gae;
    advantages[t] = gae;
    returns[t] = gae + values[t]!;
  }
  return { advantages, returns };
}

export function softmax(logits: ArrayLike<number>): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]!);
  const p = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < p.length; i++) {
    p[i] = Math.exp(logits[i]! - max);
    sum += p[i]!;
  }
  for (let i = 0; i < p.length; i++) p[i] = p[i]! / sum;
  return p;
}

/** Shannon entropy (nats) of a categorical distribution. */
export function entropyOf(probs: ArrayLike<number>): number {
  let h = 0;
  for (let i = 0; i < probs.length; i++)
    if (probs[i]! > 0) h -= probs[i]! * Math.log(probs[i]!);
  return h;
}

/**
 * Per-sample PPO actor loss: -min(r A, clip(r, 1±eps) A) - entCoef * H, where
 * r = pi(a) / piOld(a).
 */
export function policyLoss(
  logits: ArrayLike<number>,
  action: number,
  advantage: number,
  oldLogp: number,
  clip: number,
  entropyCoef: number,
): number {
  const p = softmax(logits);
  const ratio = Math.exp(Math.log(p[action]!) - oldLogp);
  const clipped = Math.max(1 - clip, Math.min(1 + clip, ratio));
  return (
    -Math.min(ratio * advantage, clipped * advantage) -
    entropyCoef * entropyOf(p)
  );
}

/** Analytic gradient of `policyLoss` with respect to the logits. */
export function policyLossGrad(
  logits: ArrayLike<number>,
  action: number,
  advantage: number,
  oldLogp: number,
  clip: number,
  entropyCoef: number,
): Float64Array {
  const p = softmax(logits);
  const ratio = Math.exp(Math.log(p[action]!) - oldLogp);
  const clippedAway =
    (advantage > 0 && ratio > 1 + clip) || (advantage < 0 && ratio < 1 - clip);
  const h = entropyOf(p);
  const g = new Float64Array(p.length);
  for (let j = 0; j < g.length; j++) {
    // d ratio / d z_j = ratio * (1[j = a] - p_j)
    const surrogate = clippedAway
      ? 0
      : -advantage * ratio * ((j === action ? 1 : 0) - p[j]!);
    // dH / d z_j = -p_j (log p_j + H)
    const dH = p[j]! > 0 ? -p[j]! * (Math.log(p[j]!) + h) : 0;
    g[j] = surrogate - entropyCoef * dH;
  }
  return g;
}

export interface PpoStats {
  /** Mean undiscounted return of episodes finished this iteration (NaN if none). */
  meanReturn: number;
  episodes: number;
  /** Undiscounted returns of the episodes finished this iteration. */
  returns: number[];
  /** Mean policy entropy over the rollout, in nats. */
  entropy: number;
  valueLoss: number;
}

/** PPO-Clip with GAE, separate actor and critic MLPs, and Adam. */
export class Ppo {
  readonly actor: Mlp;
  readonly critic: Mlp;
  private actorOpt: Adam;
  private criticOpt: Adam;
  private env: VectorEnv;
  private obs: Float64Array;
  private episodeReturn = 0;

  constructor(
    env: DiscreteEnv | VectorEnv,
    private rng: Rng,
    readonly cfg: PpoConfig = DEFAULT_PPO,
  ) {
    this.env = isVectorEnv(env) ? env : new OneHotEnv(env);
    this.actor = new Mlp(
      [this.env.obsSize, ...cfg.hidden, this.env.numActions],
      rng,
    );
    this.critic = new Mlp([this.env.obsSize, ...cfg.hidden, 1], rng);
    this.actorOpt = new Adam(this.actor, cfg.lr);
    this.criticOpt = new Adam(this.critic, cfg.lr);
    this.obs = this.env.reset();
  }

  private encode(obs: number | Float64Array): Float64Array {
    if (typeof obs !== "number") return obs;
    const v = new Float64Array(this.env.obsSize);
    v[obs] = 1;
    return v;
  }

  probs(obs: number | Float64Array): Float64Array {
    return softmax(this.actor.forward(this.encode(obs)));
  }

  /** Policy entropy at an observation, in nats. */
  entropy(obs: number | Float64Array): number {
    return entropyOf(this.probs(obs));
  }

  /** State value estimate from the critic: feeds the value heatmap. */
  value(obs: number | Float64Array): number {
    return this.critic.forward(this.encode(obs))[0]!;
  }

  greedy(obs: number | Float64Array): number {
    const p = this.probs(obs);
    let best = 0;
    for (let a = 1; a < p.length; a++) if (p[a]! > p[best]!) best = a;
    return best;
  }

  private sample(p: Float64Array): number {
    let u = this.rng.next();
    for (let a = 0; a < p.length; a++) {
      u -= p[a]!;
      if (u < 0) return a;
    }
    return p.length - 1;
  }

  /** Collects one rollout, then runs several epochs of clipped updates. */
  iterate(): PpoStats {
    const { rolloutSteps: n, gamma, lambda } = this.cfg;
    const obsBuf: Float64Array[] = [];
    const acts = new Int32Array(n);
    const oldLogp = new Float64Array(n);
    const rewards = new Float64Array(n);
    const values = new Float64Array(n);
    const dones: boolean[] = [];
    const finished: number[] = [];
    let entSum = 0;

    for (let t = 0; t < n; t++) {
      const p = this.probs(this.obs);
      const a = this.sample(p);
      obsBuf.push(this.obs);
      acts[t] = a;
      oldLogp[t] = Math.log(p[a]!);
      values[t] = this.value(this.obs);
      entSum += entropyOf(p);
      const r = this.env.step(a);
      rewards[t] = r.reward;
      dones.push(r.done);
      this.episodeReturn += r.reward;
      if (r.done) {
        finished.push(this.episodeReturn);
        this.episodeReturn = 0;
        this.obs = this.env.reset();
      } else this.obs = r.obs;
    }

    const lastValue = dones[n - 1] ? 0 : this.value(this.obs);
    const { advantages, returns } = computeGae(
      rewards,
      values,
      dones,
      lastValue,
      gamma,
      lambda,
    );
    // Normalise advantages over the rollout.
    let mean = 0;
    for (const a of advantages) mean += a / n;
    let variance = 0;
    for (const a of advantages) variance += (a - mean) ** 2 / n;
    const std = Math.sqrt(variance) + 1e-8;
    for (let t = 0; t < n; t++) advantages[t] = (advantages[t]! - mean) / std;

    const order = Array.from({ length: n }, (_, i) => i);
    let valueLoss = 0;
    let valueCount = 0;
    for (let e = 0; e < this.cfg.epochs; e++) {
      for (let i = n - 1; i > 0; i--) {
        const j = this.rng.int(i + 1);
        [order[i], order[j]] = [order[j]!, order[i]!];
      }
      for (let start = 0; start < n; start += this.cfg.minibatch) {
        const batch = order.slice(start, start + this.cfg.minibatch);
        this.actor.zeroGrad();
        this.critic.zeroGrad();
        for (const t of batch) {
          const x = obsBuf[t]!;
          const logits = this.actor.forward(x);
          this.actor.backward(
            policyLossGrad(
              logits,
              acts[t]!,
              advantages[t]!,
              oldLogp[t]!,
              this.cfg.clip,
              this.cfg.entropyCoef,
            ),
          );
          const v = this.critic.forward(x)[0]!;
          const diff = v - returns[t]!;
          valueLoss += diff * diff;
          valueCount++;
          this.critic.backward([
            this.cfg.valueCoef * Math.max(-10, Math.min(10, diff)),
          ]);
        }
        this.actorOpt.step(1 / batch.length);
        this.criticOpt.step(1 / batch.length);
      }
    }

    return {
      meanReturn: finished.length
        ? finished.reduce((a, b) => a + b, 0) / finished.length
        : NaN,
      episodes: finished.length,
      returns: finished,
      entropy: entSum / n,
      valueLoss: valueLoss / Math.max(1, valueCount),
    };
  }
}
