import type { Rng } from "../rl/rng";

/**
 * Fully connected network with tanh hidden layers and a linear output,
 * with hand-written backprop. Parameters are stored as a flat list of arrays
 * [W0, b0, W1, b1, ...]; layer l maps sizes[l] -> sizes[l + 1] and W is
 * row-major with shape (out, in).
 */
export class Mlp {
  readonly params: Float64Array[] = [];
  readonly grads: Float64Array[] = [];
  /** acts[0] is the input, acts[l] the output of layer l-1. */
  private acts: Float64Array[];

  constructor(
    readonly sizes: number[],
    rng: Rng,
  ) {
    if (sizes.length < 2) throw new Error("need at least input and output");
    for (let l = 0; l + 1 < sizes.length; l++) {
      const nin = sizes[l]!;
      const nout = sizes[l + 1]!;
      const limit = Math.sqrt(6 / (nin + nout)); // Glorot uniform
      const w = new Float64Array(nin * nout);
      for (let i = 0; i < w.length; i++) w[i] = (rng.next() * 2 - 1) * limit;
      this.params.push(w, new Float64Array(nout));
      this.grads.push(new Float64Array(nin * nout), new Float64Array(nout));
    }
    this.acts = sizes.map((n) => new Float64Array(n));
  }

  get numInputs(): number {
    return this.sizes[0]!;
  }

  get numOutputs(): number {
    return this.sizes[this.sizes.length - 1]!;
  }

  /** Forward pass. The returned array is reused by the next call: copy to keep. */
  forward(x: ArrayLike<number>): Float64Array {
    if (x.length !== this.numInputs) throw new Error("bad input size");
    this.acts[0]!.set(x);
    const layers = this.sizes.length - 1;
    for (let l = 0; l < layers; l++) {
      const nin = this.sizes[l]!;
      const nout = this.sizes[l + 1]!;
      const w = this.params[2 * l]!;
      const b = this.params[2 * l + 1]!;
      const a = this.acts[l]!;
      const out = this.acts[l + 1]!;
      for (let o = 0; o < nout; o++) {
        let s = b[o]!;
        for (let i = 0; i < nin; i++) s += w[o * nin + i]! * a[i]!;
        out[o] = l < layers - 1 ? Math.tanh(s) : s;
      }
    }
    return this.acts[layers]!;
  }

  /**
   * Backward pass for the most recent forward(): accumulates dLoss/dParam into
   * `grads` given dLoss/dOutput. Call zeroGrad() between optimiser steps.
   */
  backward(gradOut: ArrayLike<number>): void {
    const layers = this.sizes.length - 1;
    let delta = Float64Array.from(gradOut);
    for (let l = layers - 1; l >= 0; l--) {
      const nin = this.sizes[l]!;
      const nout = this.sizes[l + 1]!;
      const w = this.params[2 * l]!;
      const gw = this.grads[2 * l]!;
      const gb = this.grads[2 * l + 1]!;
      const a = this.acts[l]!;
      const prev = new Float64Array(nin);
      for (let o = 0; o < nout; o++) {
        const d = delta[o]!;
        gb[o] = gb[o]! + d;
        for (let i = 0; i < nin; i++) {
          gw[o * nin + i] = gw[o * nin + i]! + d * a[i]!;
          prev[i] = prev[i]! + d * w[o * nin + i]!;
        }
      }
      if (l > 0) {
        // a is tanh output, so tanh'(z) = 1 - a^2
        for (let i = 0; i < nin; i++) prev[i] = prev[i]! * (1 - a[i]! * a[i]!);
      }
      delta = prev;
    }
  }

  zeroGrad(): void {
    for (const g of this.grads) g.fill(0);
  }

  copyFrom(other: Mlp): void {
    other.params.forEach((p, i) => this.params[i]!.set(p));
  }
}

/** Adam optimiser (Kingma & Ba) with bias correction. */
export class Adam {
  private m: Float64Array[];
  private v: Float64Array[];
  private t = 0;

  constructor(
    private net: Mlp,
    private lr = 1e-3,
    private beta1 = 0.9,
    private beta2 = 0.999,
    private eps = 1e-8,
  ) {
    this.m = net.params.map((p) => new Float64Array(p.length));
    this.v = net.params.map((p) => new Float64Array(p.length));
  }

  /** Applies one update using net.grads scaled by `scale` (e.g. 1/batch). */
  step(scale = 1): void {
    this.t++;
    const c1 = 1 - this.beta1 ** this.t;
    const c2 = 1 - this.beta2 ** this.t;
    this.net.params.forEach((p, k) => {
      const g = this.net.grads[k]!;
      const m = this.m[k]!;
      const v = this.v[k]!;
      for (let i = 0; i < p.length; i++) {
        const gi = g[i]! * scale;
        m[i] = this.beta1 * m[i]! + (1 - this.beta1) * gi;
        v[i] = this.beta2 * v[i]! + (1 - this.beta2) * gi * gi;
        p[i] =
          p[i]! - (this.lr * (m[i]! / c1)) / (Math.sqrt(v[i]! / c2) + this.eps);
      }
    });
  }
}
