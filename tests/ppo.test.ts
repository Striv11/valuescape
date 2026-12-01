import { describe, expect, it } from "vitest";
import { CLASSIC_GRID, GridWorld, parseGrid } from "../src/envs/gridworld";
import { CartPole } from "../src/envs/cartpole";
import {
  Ppo,
  computeGae,
  entropyOf,
  policyLoss,
  policyLossGrad,
  softmax,
} from "../src/rl/ppo";
import { Rng } from "../src/rl/rng";

describe("computeGae", () => {
  it("matches hand-computed values", () => {
    // gamma = 0.5, lambda = 0.5 -> gamma*lambda = 0.25
    const rewards = [1, 0, 2];
    const values = [1, 2, 3];
    const dones = [false, false, false];
    const { advantages, returns } = computeGae(
      rewards,
      values,
      dones,
      4,
      0.5,
      0.5,
    );
    // delta2 = 2 + 0.5*4 - 3 = 1;      A2 = 1
    // delta1 = 0 + 0.5*3 - 2 = -0.5;   A1 = -0.5 + 0.25*1 = -0.25
    // delta0 = 1 + 0.5*2 - 1 = 1;      A0 = 1 + 0.25*-0.25 = 0.9375
    expect(advantages[2]).toBeCloseTo(1, 12);
    expect(advantages[1]).toBeCloseTo(-0.25, 12);
    expect(advantages[0]).toBeCloseTo(0.9375, 12);
    expect(returns[0]).toBeCloseTo(1.9375, 12);
    expect(returns[2]).toBeCloseTo(4, 12);
  });

  it("does not bootstrap or propagate across episode ends", () => {
    const { advantages } = computeGae(
      [1, 1, 1],
      [0, 0, 0],
      [false, true, false],
      10,
      1,
      1,
    );
    expect(advantages[1]).toBeCloseTo(1, 12); // terminal: no next value
    expect(advantages[0]).toBeCloseTo(1 + 1, 12); // sees step 1 only
    expect(advantages[2]).toBeCloseTo(1 + 10, 12); // bootstraps lastValue
  });

  it("with lambda = 1 equals discounted return minus value", () => {
    const rewards = [1, 1, 1, 1];
    const { returns } = computeGae(
      rewards,
      [0, 0, 0, 0],
      [false, false, false, true],
      0,
      0.9,
      1,
    );
    expect(returns[0]).toBeCloseTo(1 + 0.9 + 0.81 + 0.729, 12);
  });
});

describe("policy loss gradient", () => {
  const logits = [0.3, -0.8, 1.1];
  const oldLogp = Math.log(softmax([0.1, -0.5, 0.9])[1]!);

  function numeric(adv: number, action: number): number[] {
    const h = 1e-6;
    return logits.map((_, j) => {
      const up = [...logits];
      const dn = [...logits];
      up[j] = up[j]! + h;
      dn[j] = dn[j]! - h;
      return (
        (policyLoss(up, action, adv, oldLogp, 0.2, 0.05) -
          policyLoss(dn, action, adv, oldLogp, 0.2, 0.05)) /
        (2 * h)
      );
    });
  }

  it.each([
    [1.5, 1],
    [-1.5, 1],
    [0.7, 0],
    [-0.4, 2],
  ])("matches finite differences (adv %f, action %i)", (adv, action) => {
    const g = policyLossGrad(logits, action, adv, oldLogp, 0.2, 0.05);
    numeric(adv, action).forEach((n, j) => expect(g[j]).toBeCloseTo(n, 6));
  });

  it("has zero surrogate gradient once the ratio is clipped", () => {
    // ratio ~ huge, advantage > 0 -> clipped; only entropy term remains
    const g = policyLossGrad(logits, 0, 1, Math.log(1e-4), 0.2, 0);
    for (const v of g) expect(v).toBe(0);
  });
});

describe("entropy", () => {
  it("is ln(n) for uniform and 0 for deterministic", () => {
    expect(entropyOf([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(Math.log(4), 12);
    expect(entropyOf([1, 0, 0])).toBe(0);
  });
});

describe("CartPole", () => {
  it("is deterministic per seed", () => {
    const run = (seed: number) => {
      const env = new CartPole(new Rng(seed));
      env.reset();
      const out: number[] = [];
      for (let i = 0; i < 20; i++) out.push(...env.step(i % 2).obs);
      return out;
    };
    expect(run(3)).toEqual(run(3));
    expect(run(3)).not.toEqual(run(4));
  });

  it("falls over when pushed one way, and truncates at maxSteps", () => {
    const env = new CartPole(new Rng(1));
    env.reset();
    let steps = 0;
    for (;;) {
      steps++;
      const r = env.step(1);
      if (r.done) {
        expect(r.reward).toBe(0);
        break;
      }
    }
    expect(steps).toBeLessThan(100);

    const short = new CartPole(new Rng(1), 3);
    short.reset();
    short.step(0);
    short.step(1);
    expect(short.step(0).done).toBe(true);
  });
});

describe("Ppo", () => {
  it("solves the classic gridworld", () => {
    const env = new GridWorld(parseGrid(CLASSIC_GRID));
    const agent = new Ppo(env, new Rng(1));
    for (let i = 0; i < 40; i++) agent.iterate();
    let s = env.reset();
    let steps = 0;
    let total = 0;
    for (; steps < 50; steps++) {
      const r = env.step(agent.greedy(s));
      total += r.reward;
      s = r.state;
      if (r.done) break;
    }
    expect(steps + 1).toBe(8);
    expect(total).toBeGreaterThan(0.7);
  });

  it("learns to balance CartPole", () => {
    const env = new CartPole(new Rng(7));
    const agent = new Ppo(env, new Rng(2), {
      gamma: 0.99,
      lambda: 0.95,
      clip: 0.2,
      lr: 0.01,
      rolloutSteps: 512,
      epochs: 6,
      minibatch: 64,
      entropyCoef: 0.005,
      valueCoef: 0.5,
      hidden: [32],
    });
    const first = agent.iterate();
    let best = 0;
    for (let i = 0; i < 60; i++) {
      const stats = agent.iterate();
      if (!Number.isNaN(stats.meanReturn))
        best = Math.max(best, stats.meanReturn);
    }
    expect(first.meanReturn).toBeLessThan(60); // random policy is poor
    expect(best).toBeGreaterThan(150);
  });

  it("exposes entropy, decreasing as the policy sharpens", () => {
    const env = new GridWorld(parseGrid(CLASSIC_GRID));
    const agent = new Ppo(env, new Rng(3));
    const first = agent.iterate();
    expect(first.entropy).toBeGreaterThan(1.2); // near ln 4 = 1.386
    for (let i = 0; i < 40; i++) agent.iterate();
    expect(agent.entropy(env.reset())).toBeLessThan(first.entropy);
  });

  it("is deterministic per seed", () => {
    const run = () => {
      const agent = new Ppo(new GridWorld(parseGrid(CLASSIC_GRID)), new Rng(5));
      return [agent.iterate(), agent.iterate()];
    };
    expect(run()).toEqual(run());
  });
});
