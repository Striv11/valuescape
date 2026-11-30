# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-11-30 (Day 1)

- Chose valuescape (RL playground, TypeScript) from the Cognition & AI section of the backlog.
- Scaffolded Vite + TypeScript + Vitest + ESLint + Prettier; `check.sh` runs format check, lint, typecheck and tests; CI and a Pages workflow are in place.
- Implemented the seeded `Rng`, a parseable `GridWorld` environment, and tabular Q-learning with tests.
- Learned: my first sample grid had its goal reachable only through the pit; the optimal-path test caught it immediately.
- Next: tensor/MLP with manual backprop, gradient checks, then DQN.
