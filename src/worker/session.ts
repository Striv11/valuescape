import { CLASSIC_GRID, GridWorld, parseGrid } from "../envs/gridworld";
import { Snake } from "../envs/snake";
import { Dqn } from "../rl/dqn";
import { Rng } from "../rl/rng";
import type { Command, Event, TrainConfig } from "./protocol";

/**
 * Worker-independent training controller. The worker script only forwards
 * messages, so all behaviour is unit-testable in Node.
 */
export class Session {
  private agent: Dqn | null = null;
  private config: TrainConfig | null = null;
  private running = false;
  private episode = 0;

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
    this.agent = new Dqn(env, rng);
    this.config = config;
    this.episode = 0;
  }

  /** Runs one batch of episodes if running; the worker calls this in a loop. */
  tick(): void {
    if (!this.running || !this.agent || !this.config) return;
    const returns: number[] = [];
    for (let i = 0; i < this.config.batch; i++) {
      returns.push(this.agent.runEpisode());
      this.episode++;
    }
    this.emit({
      type: "progress",
      episode: this.episode,
      returns,
      epsilon: this.agent.epsilon,
    });
  }
}
