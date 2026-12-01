import { describe, expect, it } from "vitest";
import { CLASSIC_GRID, GridWorld, parseGrid } from "../src/envs/gridworld";
import { Dqn, ReplayBuffer } from "../src/rl/dqn";
import { Rng } from "../src/rl/rng";

function train(seed: number, episodes = 300) {
  const env = new GridWorld(parseGrid(CLASSIC_GRID));
  const agent = new Dqn(env, new Rng(seed));
  const returns: number[] = [];
  for (let i = 0; i < episodes; i++) returns.push(agent.runEpisode());
  return { env, agent, returns };
}

describe("ReplayBuffer", () => {
  it("overwrites oldest entries once full", () => {
    const buf = new ReplayBuffer(3);
    for (let i = 0; i < 5; i++)
      buf.push({
        s: Float64Array.of(i),
        a: 0,
        r: 0,
        s2: Float64Array.of(0),
        done: false,
      });
    expect(buf.size).toBe(3);
    const seen = new Set(buf.sample(100, new Rng(1)).map((t) => t.s[0]));
    expect([...seen].sort()).toEqual([2, 3, 4]);
  });
});

describe("Dqn", () => {
  it("solves the classic gridworld from one-hot states", () => {
    const { env, agent } = train(1);
    let s = env.reset();
    let total = 0;
    let steps = 0;
    for (; steps < 50; steps++) {
      const r = env.step(agent.greedy(s));
      total += r.reward;
      s = r.state;
      if (r.done) break;
    }
    expect(steps + 1).toBe(8);
    expect(total).toBeCloseTo(1 + 7 * -0.04, 6);
  });

  it("is deterministic per seed", () => {
    expect(train(4, 40).returns).toEqual(train(4, 40).returns);
  });

  it("decays epsilon to its floor", () => {
    const { agent } = train(2, 300);
    expect(agent.epsilon).toBeCloseTo(agent.cfg.epsEnd, 6);
  });
});
