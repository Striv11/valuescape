import { describe, expect, it } from "vitest";
import { isCommand } from "../src/worker/protocol";
import type { Event, TrainConfig } from "../src/worker/protocol";
import { Session } from "../src/worker/session";

const cfg: TrainConfig = { algo: "dqn", env: "gridworld", seed: 1, batch: 2 };

function setup() {
  const events: Event[] = [];
  return { events, s: new Session((e) => events.push(e)) };
}

describe("isCommand", () => {
  it("accepts well-formed commands and rejects junk", () => {
    expect(isCommand({ type: "start", config: cfg })).toBe(true);
    expect(isCommand({ type: "pause" })).toBe(true);
    expect(isCommand({ type: "start" })).toBe(false);
    expect(isCommand({ type: "start", config: { ...cfg, batch: 0 } })).toBe(
      false,
    );
    expect(isCommand({ type: "start", config: { ...cfg, env: "x" } })).toBe(
      false,
    );
    expect(isCommand(null)).toBe(false);
    expect(isCommand("start")).toBe(false);
    expect(isCommand({ type: "nope" })).toBe(false);
  });
});

describe("Session", () => {
  it("does nothing until started", () => {
    const { s, events } = setup();
    s.tick();
    expect(events).toEqual([]);
  });

  it("reports progress while running and stops when paused", () => {
    const { s, events } = setup();
    s.handle({ type: "start", config: cfg });
    s.tick();
    s.tick();
    const prog = events.filter((e) => e.type === "progress");
    expect(prog.length).toBe(2);
    expect(prog[1]).toMatchObject({ type: "progress", episode: 4 });
    s.handle({ type: "pause" });
    s.tick();
    expect(events.filter((e) => e.type === "progress").length).toBe(2);
    s.handle({ type: "resume" });
    s.tick();
    expect(events.filter((e) => e.type === "progress").length).toBe(3);
  });

  it("reset restarts the same seeded run", () => {
    const { s, events } = setup();
    s.handle({ type: "start", config: cfg });
    s.tick();
    s.handle({ type: "reset" });
    expect(s.isRunning).toBe(false);
    s.handle({ type: "resume" });
    s.tick();
    const prog = events.filter((e) => e.type === "progress");
    expect(prog[1]).toEqual(prog[0]);
  });

  it("errors on resume with nothing built, and runs snake", () => {
    const { s, events } = setup();
    s.handle({ type: "resume" });
    expect(events[0]).toMatchObject({ type: "error" });
    s.handle({ type: "start", config: { ...cfg, env: "snake" } });
    s.tick();
    expect(events.some((e) => e.type === "progress")).toBe(true);
  });
});
