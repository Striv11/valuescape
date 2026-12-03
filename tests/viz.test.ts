import { describe, expect, it } from "vitest";
import {
  SPEEDS,
  shortcutFor,
  smooth,
  stepSpeed,
  valueColor,
} from "../src/ui/viz";

describe("smooth", () => {
  it("uses a trailing window and keeps length", () => {
    expect(smooth([1, 2, 3, 4], 2)).toEqual([1, 1.5, 2.5, 3.5]);
    expect(smooth([], 3)).toEqual([]);
    expect(() => smooth([1], 0)).toThrow();
  });
});

describe("valueColor", () => {
  it("is neutral at zero and saturated at the extremes", () => {
    expect(valueColor(0, -1, 1, "light")).toBe("rgb(244,245,247)");
    expect(valueColor(1, -1, 1, "light")).toBe("rgb(46,160,100)");
    expect(valueColor(-1, -1, 1, "dark")).toBe("rgb(214,76,76)");
  });
  it("clamps and survives degenerate ranges", () => {
    expect(valueColor(9, -1, 1, "light")).toBe(valueColor(1, -1, 1, "light"));
    expect(valueColor(5, 0, 0, "dark")).toBe("rgb(38,42,52)");
  });
});

describe("shortcuts", () => {
  it("maps keys and ignores others", () => {
    expect(shortcutFor(" ")).toBe("toggle");
    expect(shortcutFor("r")).toBe("reset");
    expect(shortcutFor("ArrowUp")).toBe("faster");
    expect(shortcutFor("-")).toBe("slower");
    expect(shortcutFor("t")).toBe("theme");
    expect(shortcutFor("x")).toBeNull();
  });
  it("clamps speed index", () => {
    expect(stepSpeed(0, -1)).toBe(0);
    expect(stepSpeed(SPEEDS.length - 1, 1)).toBe(SPEEDS.length - 1);
    expect(stepSpeed(2, 1)).toBe(3);
  });
});
