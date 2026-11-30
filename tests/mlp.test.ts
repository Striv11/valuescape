import { describe, expect, it } from "vitest";
import { Adam, Mlp } from "../src/nn/mlp";
import { Rng } from "../src/rl/rng";

describe("Mlp", () => {
  it("backprop matches numerical gradients", () => {
    const net = new Mlp([3, 5, 4, 2], new Rng(7));
    const x = [0.3, -0.8, 0.5];
    const target = [0.4, -0.2];
    const loss = () => {
      const out = net.forward(x);
      return 0.5 * out.reduce((s, o, i) => s + (o - target[i]!) ** 2, 0);
    };
    net.zeroGrad();
    const out = net.forward(x);
    net.backward(out.map((o, i) => o - target[i]!));
    const h = 1e-6;
    let checked = 0;
    net.params.forEach((p, k) => {
      for (let i = 0; i < p.length; i++) {
        const orig = p[i]!;
        p[i] = orig + h;
        const up = loss();
        p[i] = orig - h;
        const down = loss();
        p[i] = orig;
        const num = (up - down) / (2 * h);
        const ana = net.grads[k]![i]!;
        const rel =
          Math.abs(num - ana) / Math.max(1e-8, Math.abs(num) + Math.abs(ana));
        // skip near-zero gradients where relative error is meaningless
        if (Math.abs(num) + Math.abs(ana) > 1e-7)
          expect(rel).toBeLessThan(1e-5);
        checked++;
      }
    });
    expect(checked).toBe(3 * 5 + 5 + 5 * 4 + 4 + 4 * 2 + 2);
  });

  it("accumulates gradients across calls until zeroGrad", () => {
    const net = new Mlp([2, 3, 1], new Rng(1));
    net.forward([1, 2]);
    net.backward([1]);
    const once = net.grads.map((g) => Float64Array.from(g));
    net.forward([1, 2]);
    net.backward([1]);
    net.grads.forEach((g, k) =>
      g.forEach((v, i) => expect(v).toBeCloseTo(2 * once[k]![i]!, 12)),
    );
    net.zeroGrad();
    expect(net.grads.every((g) => g.every((v) => v === 0))).toBe(true);
  });

  it("fits XOR with Adam", () => {
    const net = new Mlp([2, 8, 1], new Rng(3));
    const opt = new Adam(net, 0.02);
    const data = [
      [0, 0, 0],
      [0, 1, 1],
      [1, 0, 1],
      [1, 1, 0],
    ] as const;
    for (let epoch = 0; epoch < 600; epoch++) {
      net.zeroGrad();
      for (const [a, b, y] of data) {
        const out = net.forward([a, b]);
        net.backward([out[0]! - y]);
      }
      opt.step(1 / data.length);
    }
    for (const [a, b, y] of data) {
      expect(Math.abs(net.forward([a, b])[0]! - y)).toBeLessThan(0.1);
    }
  });

  it("is deterministic per seed and copyFrom clones parameters", () => {
    const a = new Mlp([2, 4, 1], new Rng(9));
    const b = new Mlp([2, 4, 1], new Rng(9));
    expect(a.forward([1, -1])[0]).toBe(b.forward([1, -1])[0]);
    const c = new Mlp([2, 4, 1], new Rng(10));
    c.copyFrom(a);
    expect(c.forward([0.5, 0.5])[0]).toBe(a.forward([0.5, 0.5])[0]);
  });
});
