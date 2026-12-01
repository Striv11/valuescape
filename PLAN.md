# Plan

Seven-day arc. Every milestone has acceptance criteria that can be checked by a test or a command.

| Day | Milestone                                           | Acceptance criteria                                                                                                                                           | Status |
| --- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 1   | Scaffold, seeded RNG, gridworld, tabular Q-learning | `bash check.sh` passes in CI; Q-learning finds the 8-step optimal path on the classic grid; same seed gives identical returns                                 | [x]    |
| 2   | Tensor/MLP with manual backprop + Adam; DQN         | Numerical gradient check matches backprop (rel. error < 1e-5); MLP fits XOR; DQN solves the gridworld from one-hot states in a test                           | [x]    |
| 3   | Snake env, worker training loop                     | Snake is deterministic per seed with tested collision/food rules; DQN on Snake beats a random baseline by 3x in a test; worker protocol typed and unit-tested | [x]    |
| 4   | PPO                                                 | GAE matches hand-computed values; PPO solves the gridworld and a CartPole-like task in tests; policy entropy exposed                                          | [ ]    |
| 5   | UI: gridworld canvas, value heatmap, reward curves  | Controls (algo, seed, speed, reset), keyboard shortcuts, light/dark theme, empty state; runs on a 375px viewport                                              | [ ]    |
| 6   | Snake UI, landing section, Pages deploy, benchmark  | pages.yml deploys; steps/sec benchmark with a budget enforced in CI; error and loading states                                                                 | [ ]    |
| 7   | Playwright e2e, screenshots, polish                 | e2e covers train, pause, reset, theme; screenshots in README; README demo section finalized                                                                   | [ ]    |

## Stretch

- Shareable URL for a seed + config; policy-arrow overlay; SARSA/Expected SARSA comparison.
