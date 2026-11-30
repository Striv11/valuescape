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
