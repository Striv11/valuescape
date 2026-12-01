import { describe, expect, it } from "vitest";
import { DEATH_REWARD, FOOD_REWARD, SNAKE_OBS, Snake } from "../src/envs/snake";
import { Dqn, DEFAULT_DQN } from "../src/rl/dqn";
import { Rng } from "../src/rl/rng";

function make(seed = 1, opts = {}) {
  const env = new Snake(new Rng(seed), opts);
  env.reset();
  return env;
}

describe("Snake", () => {
  it("starts length 3, heading right, with food off the body", () => {
    const env = make();
    expect(env.body.length).toBe(3);
    expect(env.heading).toBe(1);
    expect(
      env.body.some(([x, y]) => x === env.food[0] && y === env.food[1]),
    ).toBe(false);
    expect(env.observe().length).toBe(SNAKE_OBS);
  });

  it("is deterministic per seed", () => {
    const run = (seed: number) => {
      const env = make(seed);
      const out: number[] = [];
      for (let i = 0; i < 30 && !env.done; i++) {
        const r = env.step(i % 3 === 0 ? 1 : 0);
        out.push(r.reward, env.food[0], env.food[1]);
      }
      return out;
    };
    expect(run(7)).toEqual(run(7));
    expect(run(7)).not.toEqual(run(8));
  });

  it("dies on hitting a wall", () => {
    const env = make();
    let r = { reward: 0, done: false };
    for (let i = 0; i < 10 && !r.done; i++) r = env.step(0);
    expect(r.done).toBe(true);
    expect(r.reward).toBe(DEATH_REWARD);
    expect(() => env.step(0)).toThrow();
  });

  it("eats food: grows, scores and respawns the food", () => {
    const env = make();
    const [hx, hy] = env.body[0]!;
    env.food = [hx + 1, hy];
    const r = env.step(0);
    expect(r.reward).toBe(FOOD_REWARD);
    expect(env.score).toBe(1);
    expect(env.body.length).toBe(4);
    expect(
      env.body.some(([x, y]) => x === env.food[0] && y === env.food[1]),
    ).toBe(false);
  });

  it("dies when running into its own body", () => {
    const env = make(1, { width: 8, height: 8 });
    env.body = [
      [3, 3],
      [3, 4],
      [4, 4],
      [4, 3],
      [4, 2],
      [3, 2],
      [2, 2],
    ];
    env.heading = 3; // left; turning right (up) hits [3,2]
    env.food = [0, 0];
    const r = env.step(1);
    expect(r.done).toBe(true);
    expect(r.reward).toBe(DEATH_REWARD);
  });

  it("may move into the cell the tail is vacating", () => {
    const env = make(1, { width: 8, height: 8 });
    env.body = [
      [3, 3],
      [3, 4],
      [4, 4],
      [4, 3],
    ];
    env.heading = 0;
    env.food = [0, 0];
    expect(env.step(1).done).toBe(false); // turn right into the vacating tail cell
  });

  it("truncates when starving", () => {
    const env = make(1, { width: 8, height: 8, starveLimit: 4 });
    env.food = [0, 0];
    env.step(0);
    env.step(0);
    env.step(0);
    expect(env.done).toBe(false);
    env.step(0);
    expect(env.done).toBe(true);
  });

  it("reports danger and food direction in the observation", () => {
    const env = make();
    env.body = [
      [5, 2],
      [4, 2],
      [3, 2],
    ];
    env.heading = 1;
    env.food = [5, 5];
    const o = env.observe();
    expect(o[0]).toBe(1); // wall ahead
    expect(o[1]).toBe(0); // right (down) is free
    expect(o[4]).toBe(1); // heading right
    expect(o[9]).toBe(1); // food is below
    expect(o[7]).toBe(0);
  });
});

describe("DQN on Snake", () => {
  it("beats a random policy by 3x in foods eaten", () => {
    const evalFoods = (policy: (obs: Float64Array) => number, n: number) => {
      const env = new Snake(new Rng(99));
      let total = 0;
      for (let i = 0; i < n; i++) {
        let obs = env.reset();
        while (!env.done) obs = env.step(policy(obs)).obs;
        total += env.score;
      }
      return total / n;
    };

    const rrng = new Rng(5);
    const random = evalFoods(() => rrng.int(3), 200);

    const agent = new Dqn(new Snake(new Rng(3)), new Rng(3), {
      ...DEFAULT_DQN,
      hidden: [32],
      epsDecaySteps: 8000,
      bufferSize: 20000,
    });
    for (let i = 0; i < 700; i++) agent.runEpisode();
    const learned = evalFoods((o) => agent.greedy(o), 200);

    expect(learned).toBeGreaterThan(random * 3);
  }, 60000);
});
