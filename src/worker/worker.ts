import { isCommand } from "./protocol";
import type { Event } from "./protocol";
import { Session } from "./session";

const post = (e: Event) => postMessage(e);
const session = new Session(post);

function loop(): void {
  if (session.isRunning) session.tick();
  setTimeout(loop, 0);
}

onmessage = (ev: MessageEvent<unknown>) => {
  if (!isCommand(ev.data)) {
    post({ type: "error", message: "malformed command" });
    return;
  }
  try {
    session.handle(ev.data);
  } catch (err) {
    post({ type: "error", message: String(err) });
  }
};

post({ type: "ready" });
loop();
