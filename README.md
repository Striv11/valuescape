# valuescape

**Live demo: https://striv11.github.io/valuescape/** (planned: deploys from Day 6)

> An RL playground where DQN and PPO, written from scratch, learn Snake and gridworlds live in your browser, with reward curves and a value-function heatmap.

![CI](https://github.com/Striv11/valuescape/actions/workflows/ci.yml/badge.svg)

## Problem

Reinforcement learning is hard to build intuition for. Textbook plots show final curves, not the moment an agent's value estimates spread backwards from the goal, or the point where a policy collapses. Existing playgrounds are either server-backed, locked to one algorithm, or hide the maths in a framework.

## Motivation

Everything is hand-written TypeScript with no ML dependencies: a seeded PRNG, environments, tabular Q-learning, a tensor/MLP library with manual backprop and Adam, DQN with replay and target networks, and PPO with GAE. Training runs in a Web Worker, entirely on-device, with no API keys and no data leaving the browser. Seeded runs are reproducible, so results can be shared and tested.

## Architecture

```
 UI (canvas, charts)  <--messages-->  Web Worker (training loop)
                                           |
              +----------------------------+----------------+
              |                            |                |
        envs/ (GridWorld, Snake)   rl/ (Q, DQN, PPO)   nn/ (tensor, MLP, Adam)
                                           |
                                      rl/rng (seeded)
```

Invariants: environments are deterministic given a seed; agents only see the `DiscreteEnv`/observation interface; the same code runs in Node (tests, benchmarks) and in the worker.

## Setup

Requires Node 22+.

```
npm ci
npm run dev      # local dev server
bash check.sh    # format check, lint, typecheck, tests
npm run build    # static build in dist/
```

## Demo

Planned. The core library is tested headless: `npm test` trains tabular Q-learning and a from-scratch DQN (MLP, manual backprop, Adam, replay, target network) on the classic gridworld and asserts both find the shortest (8-step) path. PPO (clipped surrogate, GAE, separate actor/critic, entropy exposed) solves the gridworld and a CartPole task. Snake (11-feature observation, relative turns) is also trained with DQN in tests and beats a random policy by over 3x. Training runs behind a typed worker protocol (`src/worker`). The browser UI (`npm run dev`) trains DQN on the gridworld in a worker and draws a value heatmap with greedy-policy arrows and a smoothed reward curve. Keys: Space train/pause, R reset, +/- speed, T theme. PPO is selectable in the UI (the heatmap then shows the critic value); Snake is selectable too: the worker plays a greedy demo episode after each report and the UI replays it on a canvas board. `tests/bench.test.ts` enforces steps/sec budgets in CI.

## Design decisions & trade-offs

- Zero ML dependencies: more code, but every gradient is inspectable and gradient-checked in tests.
- Seeded `mulberry32` PRNG instead of `Math.random` so experiments replay exactly.
- Vite + vanilla TypeScript (no framework) to keep the static bundle small.

## Roadmap

- [x] Seeded RNG, gridworld, tabular Q-learning (Day 1)
- [x] MLP with backprop and Adam, DQN (Day 2)
- [x] Snake and worker-based training protocol (Day 3)
- [x] PPO (Day 4)
- [x] Gridworld UI, heatmap, reward curves (Day 5)
- [ ] Pages deploy, landing, benchmarks (Day 6)
- [ ] Playwright e2e, screenshots, polish (Day 7)

## License

MIT. See [LICENSE](LICENSE).
