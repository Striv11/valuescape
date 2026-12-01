export interface StepResult {
  state: number;
  reward: number;
  done: boolean;
}

/** A discrete-state, discrete-action environment. */
export interface DiscreteEnv {
  readonly numStates: number;
  readonly numActions: number;
  reset(): number;
  step(action: number): StepResult;
}

/** An environment with a fixed-size real-valued observation vector. */
export interface VectorEnv {
  readonly obsSize: number;
  readonly numActions: number;
  reset(): Float64Array;
  step(action: number): { obs: Float64Array; reward: number; done: boolean };
}

/** Adapts a discrete-state env to one-hot observations. */
export class OneHotEnv implements VectorEnv {
  readonly obsSize: number;
  readonly numActions: number;

  constructor(private env: DiscreteEnv) {
    this.obsSize = env.numStates;
    this.numActions = env.numActions;
  }

  private encode(state: number): Float64Array {
    const v = new Float64Array(this.obsSize);
    v[state] = 1;
    return v;
  }

  reset(): Float64Array {
    return this.encode(this.env.reset());
  }

  step(action: number) {
    const r = this.env.step(action);
    return { obs: this.encode(r.state), reward: r.reward, done: r.done };
  }
}

export function isVectorEnv(e: DiscreteEnv | VectorEnv): e is VectorEnv {
  return "obsSize" in e;
}
