import { describe, expect, it } from "vitest";
import {
  CLASSIC_GRID,
  GOAL_REWARD,
  GridWorld,
  PIT_REWARD,
  STEP_REWARD,
  parseGrid,
} from "../src/envs/gridworld";

describe("parseGrid", () => {
  it("parses the classic grid", () => {
    const s = parseGrid(CLASSIC_GRID);
    expect(s.width).toBe(5);
    expect(s.height).toBe(5);
    expect(s.start).toEqual([0, 4]);
    expect(s.goal).toEqual([4, 0]);
    expect(s.pits).toEqual([[4, 2]]);
    expect(s.walls.length).toBe(5);
  });
  it("rejects malformed grids", () => {
    expect(() => parseGrid(["S.", "."])).toThrow(/width/);
    expect(() => parseGrid(["S?G"])).toThrow(/unknown/);
    expect(() => parseGrid(["S.."])).toThrow(/S and one G/);
  });
});

describe("GridWorld", () => {
  const make = () => new GridWorld(parseGrid(["S.G"]));
  it("moves and rewards the goal", () => {
    const env = make();
    expect(env.reset()).toBe(0);
    expect(env.step(1)).toEqual({ state: 1, reward: STEP_REWARD, done: false });
    expect(env.step(1)).toEqual({ state: 2, reward: GOAL_REWARD, done: true });
  });
  it("blocks at edges and walls", () => {
    const env = new GridWorld(parseGrid(["S#G"]));
    env.reset();
    expect(env.step(3).state).toBe(0);
    expect(env.step(1).state).toBe(0);
  });
  it("ends in pits with a penalty", () => {
    const env = new GridWorld(parseGrid(["S^G"]));
    env.reset();
    expect(env.step(1)).toEqual({ state: 1, reward: PIT_REWARD, done: true });
  });
  it("times out", () => {
    const env = make();
    env.reset();
    let done = false;
    for (let i = 0; i < env.maxSteps && !done; i++) done = env.step(3).done;
    expect(done).toBe(true);
  });
  it("rejects invalid actions", () => {
    const env = make();
    env.reset();
    expect(() => env.step(9)).toThrow();
  });
});
