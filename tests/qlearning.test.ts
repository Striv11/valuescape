import { describe, expect, it } from "vitest";
import { CLASSIC_GRID, GridWorld, parseGrid } from "../src/envs/gridworld";
import { QLearner } from "../src/rl/qlearning";
import { Rng } from "../src/rl/rng";

function train(seed: number) {
  const env = new GridWorld(parseGrid(CLASSIC_GRID));
  const agent = new QLearner(env, new Rng(seed));
  const returns: number[] = [];
  for (let i = 0; i < 600; i++) returns.push(agent.runEpisode());
  return { env, agent, returns };
}

describe("QLearner", () => {
  it("learns the optimal path on the classic grid", () => {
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
    // Shortest path from (0,4) to (4,0) avoiding walls is 8 steps.
    expect(steps + 1).toBe(8);
    expect(total).toBeCloseTo(1 + 7 * -0.04, 6);
  });
  it("improves returns over training", () => {
    const { returns } = train(3);
    const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
    expect(avg(returns.slice(-50))).toBeGreaterThan(
      avg(returns.slice(0, 50)) + 0.3,
    );
  });
  it("is deterministic per seed", () => {
    expect(train(5).returns).toEqual(train(5).returns);
  });
  it("value is highest next to the goal", () => {
    const { env, agent } = train(1);
    expect(agent.value(env.stateOf(4, 1))).toBeGreaterThan(0.9);
    expect(agent.value(env.stateOf(0, 4))).toBeLessThan(
      agent.value(env.stateOf(4, 1)),
    );
  });
});
