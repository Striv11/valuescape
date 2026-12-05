import { CLASSIC_GRID, GridWorld, parseGrid } from "../envs/gridworld";
import { Snake } from "../envs/snake";
import { Dqn } from "../rl/dqn";
import { Ppo } from "../rl/ppo";
import { Rng } from "../rl/rng";
import type { Command, Event, SnakeFrame, TrainConfig } from "./protocol";

/** Cap on PPO rollouts per tick so a tick stays responsive. */
const MAX_ITER = 20;
/** Cap on frames in a Snake demo episode. */
export const MAX_FRAMES = 150;

/**
 * Worker-independent training controller. The worker script only forwards
 * messages, so all behaviour is unit-testable in Node.
 */
export class Session {
  private agent: Dqn | Ppo | null = null;
  private config: TrainConfig | null = null;
  private running = false;
  private episode = 0;
  private gridStates = 0;

  constructor(private emit: (e: Event) => void) {}

  get isRunning(): boolean {
    return this.running;
  }

  handle(cmd: Command): void {
    switch (cmd.type) {
      case "start":
        this.build(cmd.config);
        this.setRunning(true);
        break;
      case "pause":
        this.setRunning(false);
        break;
      case "resume":
        if (!this.agent)
          this.emit({ type: "error", message: "nothing to resume" });
        else this.setRunning(true);
        break;
      case "speed":
        if (this.config) this.config = { ...this.config, batch: cmd.batch };
        break;
      case "reset":
        if (this.config) this.build(this.config);
        this.setRunning(false);
        break;
    }
  }

  private setRunning(running: boolean): void {
    this.running = running;
    this.emit({ type: "status", running });
  }

  private build(config: TrainConfig): void {
    const rng = new Rng(config.seed);
    const env =
      config.env === "snake"
        ? new Snake(rng)
        : new GridWorld(parseGrid(CLASSIC_GRID));
    this.gridStates = env instanceof GridWorld ? env.numStates : 0;
    this.agent = config.algo === "ppo" ? new Ppo(env, rng) : new Dqn(env, rng);
    this.config = config;
    this.episode = 0;
  }

  /** Runs one batch of episodes if running; the worker calls this in a loop. */
  tick(): void {
    if (!this.running || !this.agent || !this.config) return;
    const agent = this.agent;
    const returns: number[] = [];
    let entropy: number | null = null;
    if (agent instanceof Ppo) {
      // PPO learns per rollout; run rollouts until a batch of episodes finished.
      let iterations = 0;
      while (returns.length < this.config.batch && iterations++ < MAX_ITER) {
        const stats = agent.iterate();
        returns.push(...stats.returns);
        entropy = stats.entropy;
      }
    } else {
      for (let i = 0; i < this.config.batch; i++)
        returns.push(agent.runEpisode());
    }
    this.episode += returns.length;
    this.emit({
      type: "progress",
      episode: this.episode,
      returns,
      epsilon: agent instanceof Dqn ? agent.epsilon : null,
      entropy,
      values: this.stateTable((s) => agent.value(s)),
      policy: this.stateTable((s) => agent.greedy(s)),
      frames: this.config.env === "snake" ? this.demo(agent) : [],
    });
  }

  /**
   * Plays one greedy episode on a private Snake (own RNG, so training streams
   * are not disturbed) and records each board for the UI to animate.
   */
  private demo(agent: Dqn | Ppo): SnakeFrame[] {
    const env = new Snake(new Rng((this.config?.seed ?? 0) + 7919));
    const frames: SnakeFrame[] = [];
    const snap = (): void => {
      frames.push({
        width: env.width,
        height: env.height,
        body: env.body.map(([x, y]) => [x, y]),
        food: [env.food[0], env.food[1]],
        score: env.score,
      });
    };
    let obs = env.reset();
    snap();
    while (!env.done && frames.length < MAX_FRAMES) {
      obs = env.step(agent.greedy(obs)).obs;
      snap();
    }
    return frames;
  }

  private stateTable(f: (state: number) => number): number[] {
    return Array.from({ length: this.gridStates }, (_, s) => f(s));
  }
}
