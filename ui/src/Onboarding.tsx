// The chat's "Give NEO a brain" card (see ./onboard.ts): in NEO's window and in the notch alike.
import { useEffect, useRef, useState } from "react";
import { hasShell, openExternal } from "./shell";
import { inNotch } from "./host";
import { ALSO, BODY, COMMAND, GEMINI_KEY_URL, GET_KEY, SET_UP, TITLE, afterOpenKeys, afterSetupNeeded, cardNote, type CardState } from "./onboard";
import type { OpenKeysResult } from "./ws";
import type { SetupNeeded } from "./keys/types";

const OPENING_GIVE_UP_MS = 6000; // an older core never answers open_keys: the button comes back

/** All three entry points share one request. A second click cannot race the first
 *  one, and two identical failures still get separate feedback timers. */
export function useOpenKeys({ send, openKeys, connected }: {
  send: (cmd: Record<string, unknown>) => boolean;
  openKeys: OpenKeysResult | null;
  connected: boolean;
}) {
  const [notice, setNotice] = useState<{ phase: CardState }>({ phase: "idle" });
  const asked = useRef<number | null>(null);
  const request = () => {
    if (asked.current !== null) return false;
    asked.current = Date.now();
    const sent = send({ cmd: "open_keys" });
    if (!sent) asked.current = null;
    setNotice({ phase: sent ? "opening" : "offline" });
    return sent;
  };
  useEffect(() => {
    if (asked.current === null) return;
    if (connected && (!openKeys || openKeys.at < asked.current)) return;
    asked.current = null;
    setNotice({ phase: connected ? afterOpenKeys(openKeys) : "offline" });
  }, [openKeys, connected]);
  useEffect(() => {
    if (notice.phase === "idle") return;
    const t = window.setTimeout(() => {
      if (notice.phase === "opening") {
        if (asked.current === null) return;
        asked.current = null;
        setNotice({ phase: "timeout" });
      } else setNotice({ phase: "idle" });
    }, notice.phase === "opening" ? OPENING_GIVE_UP_MS : 8000);
    return () => clearTimeout(t);
  }, [notice]);
  return { request, phase: notice.phase };
}

/** `tail`: under the chat's last lines (a chat already under way), rather than as the empty chat. */
export function Onboarding({ setUp, phase, setup, tail = false }: {
  tail?: boolean;
  setUp: () => void;
  phase: CardState;
  setup: SetupNeeded | null;
}) {
  const [initial, setInitial] = useState<CardState>(() => afterSetupNeeded(setup));
  // A request that needed a model: the core opened the window itself, or there's no NEO.app.
  useEffect(() => {
    const s = afterSetupNeeded(setup);
    setInitial(s);
    if (s !== "opened") return;
    const t = window.setTimeout(() => setInitial("idle"), 8000);
    return () => clearTimeout(t);
  }, [setup]);
  const state = phase === "idle" ? initial : phase;
  const getKey = () => {
    if (hasShell) void openExternal(GEMINI_KEY_URL).catch(() => {});
    else window.open(GEMINI_KEY_URL, "_blank", "noopener");
  };
  const note = cardNote(state);

  return (
    <section className={"onboard" + (tail ? " tail" : "")} aria-labelledby="onboard-title">
      <div className="onboard-title" id="onboard-title">{TITLE}</div>
      <p className="onboard-body">{BODY}</p>
      <div className="onboard-btns">
        <button className="primary" onClick={setUp} disabled={state === "opening"}>{state === "opening" ? "Opening…" : SET_UP}</button>
        <button onClick={getKey}>{GET_KEY} <span aria-hidden>↗</span></button>
      </div>
      {note && (
        <div className={"onboard-note" + (state === "terminal" ? " cli" : "")} role="status">
          {state === "terminal" ? <>In a terminal, run: <code>{COMMAND}</code></> : note}
        </div>
      )}
      {!inNotch || state !== "terminal" ? <p className="onboard-also">{ALSO}</p> : null}
    </section>
  );
}
