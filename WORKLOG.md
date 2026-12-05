# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-11-30 (Day 1)

- Chose valuescape (RL playground, TypeScript) from the Cognition & AI section of the backlog.
- Scaffolded Vite + TypeScript + Vitest + ESLint + Prettier; `check.sh` runs format check, lint, typecheck and tests; CI and a Pages workflow are in place.
- Implemented the seeded `Rng`, a parseable `GridWorld` environment, and tabular Q-learning with tests.
- Learned: my first sample grid had its goal reachable only through the pit; the optimal-path test caught it immediately.
- Next: tensor/MLP with manual backprop, gradient checks, then DQN.

## 2026-11-30 (Day 2)

- Added `src/nn/mlp.ts`: tanh MLP with hand-written backprop (gradients accumulate until `zeroGrad`) and an Adam optimiser with bias correction.
- Added `src/rl/dqn.ts`: replay ring buffer, target network with periodic sync, linear epsilon decay, Huber-clipped TD gradient, one-hot state encoding.
- Tests: numerical gradient check over every parameter (rel. error < 1e-5), gradient accumulation, XOR fit, determinism; DQN finds the 8-step optimal path on the classic grid and is reproducible per seed.
- Learned: since tanh' = 1 - a², backprop needs only cached activations, no pre-activations.
- Next: Snake environment and a typed worker protocol for training off the main thread.

## 2026-12-01 (Day 3)

- Added `VectorEnv` (real-valued observations) and a `OneHotEnv` adapter; `Dqn` now accepts either, so gridworld tests are unchanged apart from the replay buffer holding observation vectors.
- Added `src/envs/snake.ts`: seeded Snake with relative-turn actions, an 11-feature observation (danger ahead/right/left, heading, food direction), tail-vacating rule, starvation truncation.
- Added `src/worker`: typed `Command`/`Event` protocol with a runtime `isCommand` guard, a Node-testable `Session` controller (start/pause/resume/reset, batched progress) and a thin `worker.ts` that only forwards messages.
- Tests: collision, food, wall, self-collision, tail rule, starvation, determinism; DQN on Snake eats more than 3x the foods of a random policy; session lifecycle and reset reproducibility.
- Learned: two of my own collision tests were wrong about the tail cell, which is vacated on the move, so the rule needed explicit tests in both directions.
- Next: PPO with GAE, entropy exposed, solving gridworld and a CartPole-like task.

## 2026-12-02 (Day 4)

- Added `src/rl/ppo.ts`: PPO-Clip with GAE (`computeGae`), separate actor/critic MLPs, advantage normalisation, shuffled minibatch epochs, and per-iteration stats (mean return, entropy, value loss). `entropy()`, `probs()` and `value()` are exposed for the UI.
- Added `src/envs/cartpole.ts`: seeded cart-pole physics as a `VectorEnv`, 200-step cap.
- Tests: GAE against hand-computed values (including episode boundaries and the lambda=1 case), analytic policy-loss gradient vs finite differences (clipped and unclipped), entropy, CartPole determinism and failure, PPO solving the gridworld in 8 steps and reaching mean return >150 on CartPole, determinism per seed.
- Learned: the clipped-surrogate gradient w.r.t. logits is just `-A * r * (onehot - p)` when unclipped and zero otherwise, so it plugs into the existing `Mlp.backward` with no new autodiff.
- Known limitation: time-limit truncation is treated as terminal (no bootstrap), a small bias on CartPole.
- Next: gridworld canvas UI with value heatmap, reward curves, controls and themes (Day 5).

## 2026-12-03 (Day 5)

- Worker protocol: `progress` events now carry per-state `values` and greedy `policy` (gridworld only), and a new `speed` command changes episodes-per-report mid-run. Both covered by session tests.
- Added the UI: `src/main.ts` (canvas heatmap with policy arrows, reward curve, controls for seed/speed/train/reset, error and empty states, worker crash handling), `src/ui/style.css` (light/dark themes, responsive flex layout for 375px) and pure helpers in `src/ui/viz.ts` (smoothing, diverging colour scale, key mapping) with unit tests.
- Learned: keeping drawing code thin and the maths in pure helpers is the only part of a canvas UI I can test in Node without a browser; e2e comes on Day 7.
- Not verified: no browser was available here, so layout at 375px is by construction (wrapping flex, canvas width 100%), not by screenshot. Algo select only offers DQN until PPO is wired into the worker.
- Next: Snake UI, landing section, Pages deploy, steps/sec benchmark with a CI budget (Day 6); wire PPO into the session.

## 2026-12-04 (Day 6, partial)

- PPO now runs in the worker `Session` and is selectable in the UI; the heatmap shows the critic value, and the status line shows entropy instead of epsilon. `PpoStats` exposes the finished-episode returns; progress events carry `epsilon | null` and `entropy | null`. Changing algorithm starts a fresh run.
- Added `tests/bench.test.ts`: steps/sec budgets for Snake env, DQN and PPO training, run by `check.sh` in CI. Measured here: ~800k Snake env steps/s, ~900+ DQN steps/s (conservative estimate), ~17k PPO steps/s; budgets are set 3-40x below to avoid flaking on shared runners.
- Learned: DQN training is by far the slowest path (per-step backprop on a one-hot input), so it is the budget with the thinnest margin.
- Not done: Snake UI (needs a board renderer), landing section, loading state, confirming the Pages deploy. Not verified in a browser.
- Next: Snake canvas renderer and env selector, landing copy, loading state; then Day 7 e2e.

## 2026-12-05 (Day 6, continued)

- Snake UI: new Environment selector; the worker `Session` now plays one greedy demo episode on a private Snake (separate RNG, so training streams are untouched) and attaches up to 150 `SnakeFrame`s to each `progress` event (`frames`, empty for gridworld). The UI replays them on a canvas board at a fixed 150 ms/frame regardless of training speed.
- Tests: demo frames are in-bounds, capped, start with a 3-segment snake, and are deterministic per seed; gridworld reports no frames.
- Learned: sending frames rather than raw env state keeps the worker protocol the only coupling, and the replay stays testable in Node.
- Not verified in a browser (none available). Day 6 still open: landing copy, confirming the Pages deploy runs, a loading state beyond the status text.
- Next: finish Day 6 leftovers, then Playwright e2e and screenshots (Day 7).
