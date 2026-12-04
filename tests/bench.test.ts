import { describe, expect, it } from "vitest";
import { CLASSIC_GRID, GridWorld, parseGrid } from "../src/envs/gridworld";
import { Snake } from "../src/envs/snake";
import { Dqn } from "../src/rl/dqn";
import { Ppo } from "../src/rl/ppo";
import { Rng } from "../src/rl/rng";

/**
 * Throughput budgets (steps/second). They are deliberately well below (3-40x) what a
 * laptop achieves so shared CI runners do not flake, yet still catch an
 * accidental order-of-magnitude regression (e.g. per-step allocation blowups).
 */
const BUDGET = { snakeEnv: 20_000, dqnGrid: 150, ppoGrid: 1_500 };

function rate(work: () => number): number {
  work(); // warm up the JIT
  const t0 = performance.now();
  const steps = work();
  return steps / ((performance.now() - t0) / 1000);
}

describe("throughput budget", () => {
  it("snake environment steps", () => {
    const env = new Snake(new Rng(1));
    const r = rate(() => {
      env.reset();
      let n = 0;
      for (let i = 0; i < 50_000; i++) {
        if (env.step(i % 3).done) env.reset();
        n++;
      }
      return n;
    });
    expect(r).toBeGreaterThan(BUDGET.snakeEnv);
  });

  it("DQN training steps on the gridworld", () => {
    const rng = new Rng(1);
    const agent = new Dqn(new GridWorld(parseGrid(CLASSIC_GRID)), rng);
    const r = rate(() => {
      let steps = 0;
      const t = performance.now();
      while (performance.now() - t < 300) {
        agent.runEpisode();
        steps += 1;
      }
      return steps * 8; // episodes are at least the 8-step optimum
    });
    expect(r).toBeGreaterThan(BUDGET.dqnGrid);
  });

  it("PPO env steps including updates on the gridworld", () => {
    const agent = new Ppo(new GridWorld(parseGrid(CLASSIC_GRID)), new Rng(1));
    const r = rate(() => {
      for (let i = 0; i < 3; i++) agent.iterate();
      return 3 * agent.cfg.rolloutSteps;
    });
    expect(r).toBeGreaterThan(BUDGET.ppoGrid);
  });
});
