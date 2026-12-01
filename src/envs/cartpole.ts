import type { VectorEnv } from "../rl/types";
import { Rng } from "../rl/rng";

/**
 * Classic cart-pole balancing (Barto, Sutton & Anderson) with Euler
 * integration. Actions: 0 push left, 1 push right. Reward is +1 per step the
 * pole stays up; the episode ends on failure or after `maxSteps`.
 * Observation: [x, xDot, theta, thetaDot], lightly scaled to O(1).
 */
export class CartPole implements VectorEnv {
  readonly obsSize = 4;
  readonly numActions = 2;
  private static readonly GRAVITY = 9.8;
  private static readonly CART_MASS = 1;
  private static readonly POLE_MASS = 0.1;
  private static readonly HALF_LEN = 0.5;
  private static readonly FORCE = 10;
  private static readonly DT = 0.02;
  static readonly X_LIMIT = 2.4;
  static readonly THETA_LIMIT = (12 * Math.PI) / 180;

  private s = new Float64Array(4);
  private steps = 0;

  constructor(
    private rng: Rng,
    readonly maxSteps = 200,
  ) {}

  /** The raw (unscaled) physical state; for rendering and tests. */
  get state(): Float64Array {
    return Float64Array.from(this.s);
  }

  private observe(): Float64Array {
    return Float64Array.of(
      this.s[0]! / CartPole.X_LIMIT,
      this.s[1]!,
      this.s[2]! / CartPole.THETA_LIMIT,
      this.s[3]!,
    );
  }

  reset(): Float64Array {
    for (let i = 0; i < 4; i++) this.s[i] = (this.rng.next() - 0.5) * 0.1;
    this.steps = 0;
    return this.observe();
  }

  step(action: number) {
    if (action !== 0 && action !== 1)
      throw new Error(`invalid action ${action}`);
    const C = CartPole;
    const x = this.s[0]!;
    const xDot = this.s[1]!;
    const theta = this.s[2]!;
    const thetaDot = this.s[3]!;
    const force = action === 1 ? C.FORCE : -C.FORCE;
    const totalMass = C.CART_MASS + C.POLE_MASS;
    const poleMassLen = C.POLE_MASS * C.HALF_LEN;
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    const temp = (force + poleMassLen * thetaDot * thetaDot * sin) / totalMass;
    const thetaAcc =
      (C.GRAVITY * sin - cos * temp) /
      (C.HALF_LEN * (4 / 3 - (C.POLE_MASS * cos * cos) / totalMass));
    const xAcc = temp - (poleMassLen * thetaAcc * cos) / totalMass;
    this.s[0] = x + C.DT * xDot;
    this.s[1] = xDot + C.DT * xAcc;
    this.s[2] = theta + C.DT * thetaDot;
    this.s[3] = thetaDot + C.DT * thetaAcc;
    this.steps++;
    const failed =
      Math.abs(this.s[0]!) > C.X_LIMIT || Math.abs(this.s[2]!) > C.THETA_LIMIT;
    return {
      obs: this.observe(),
      reward: failed ? 0 : 1,
      done: failed || this.steps >= this.maxSteps,
    };
  }
}
