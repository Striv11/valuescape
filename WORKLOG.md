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
