"use strict";
const $ = (id) => document.getElementById(id);
const token = location.hash.slice(1) || "";
const api = (path, body) => fetch("/api/" + path, {
  method: body === undefined ? "GET" : "POST",
  headers: { "X-Dumb-Token": token, "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

const SUGGESTIONS = ["Why is the sky blue?", "12 * 7", "Should I get a cat?", "What time is it?", "Tell me a joke",
  "Explain gravity", "How do magnets work?", "Flip a coin", "Who created you?", "Where is my phone?"];
const TOOLS = { bad_calculator: "Bad calculator", leaky_memory: "Leaky memory", potato_clock: "Potato clock",
  coin_flip: "Coin", dice_roll: "Dice", rubber_duck: "Rubber duck", joke_drawer: "Joke drawer",
  dialog_memory: "Dialogue memory" };
const log = $("log"), input = $("text"), send = $("send"), mouth = $("mouth");
let busy = null, talking = false;

/* ---- small helpers ---- */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
const load = (key) => { try { return localStorage.getItem(key); } catch { return null; } };
const save = (key, value) => { try { localStorage.setItem(key, value); } catch { /* private mode */ } };
function mood(name) { document.body.dataset.mood = name; }
/* The button stops the bot while it thinks or talks, unless there is a new message ready to send. */
function button() {
  const stops = Boolean(busy || talking) && !input.value.trim();
  send.textContent = stops ? "Stop" : "Send";
  send.classList.toggle("stop", stops);
}
function scroll() { log.scrollTop = log.scrollHeight; }

/* ---- face ---- */
function flap() {
  if (!talking) { mouth.setAttribute("ry", "5"); return; }
  mouth.setAttribute("ry", String(4 + Math.random() * 15));
  setTimeout(flap, 85);
}
Voice.onState((on) => {
  const was = talking;
  talking = on;
  if (on && document.body.dataset.mood !== "serious") mood("talking");
  if (!on && !busy) mood("idle");
  if (on && !was) flap();
  button();
});

/* ---- one message ---- */
async function ask(text) {
  text = text.trim();
  if (!text) return;
  if (busy) busy.abort();
  Voice.cancel();
  const run = busy = new AbortController();
  Sfx.unlock();
  Sfx.play("send");
  log.append(el("div", "msg you", text));
  const msg = el("div", "msg bot-msg"), bubble = el("div", "bubble caret");
  msg.append(bubble);
  log.append(msg);
  scroll();
  mood("thinking");
  button();

  const started = performance.now();
  let first = 0, full = "", serious = false, voice = Voice.stream(), mode = "";
  const handle = (e) => {
    if (e.type === "serious") { serious = true; msg.classList.add("serious"); mood("serious"); voice = Voice.stream(true); }
    else if (e.type === "tool") {
      const chip = el("div", "tool");
      chip.append(el("b", "", TOOLS[e.name] || e.name), ` ${e.note}`);
      msg.insertBefore(chip, bubble);
    } else if (e.type === "sfx") Sfx.play(e.name);
    else if (e.type === "token") {
      first = first || performance.now() - started;
      full += e.text;
      bubble.textContent = full;
      voice.push(e.text);
    } else if (e.type === "error") {
      msg.classList.add("error");
      bubble.textContent = e.text;
      Sfx.play("splat");
    } else if (e.type === "done") mode = e.mode;
    scroll();
  };

  try {
    const res = await fetch("/api/chat", { method: "POST", signal: run.signal,
      headers: { "X-Dumb-Token": token, "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "The bot refused. Restart the app.");
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let rest = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      rest += decoder.decode(value, { stream: true });
      const lines = rest.split("\n");
      rest = lines.pop();
      for (const line of lines) if (line) handle(JSON.parse(line));
    }
    voice.end();
  } catch (err) {
    if (err.name === "AbortError") mode = "stopped";
    else {
      handle({ type: "error", text: err instanceof TypeError
        ? "I lost my own brain. Close the app and open it again." : err.message });
    }
  }
  bubble.classList.remove("caret");
  if (!bubble.textContent) bubble.textContent = "(stopped mid-thought)";
  if (full) {
    const meta = el("div", "meta");
    const replay = el("button", "", "Say it again");
    replay.type = "button";
    replay.addEventListener("click", () => { Voice.cancel(); Voice.say(full, serious, true); });
    meta.append(el("span", "", mode === "stopped" ? "stopped" : `started in ${Math.max(1, Math.round(first))} ms`), replay);
    msg.append(meta);
  }
  scroll();
  if (busy === run) {
    busy = null;
    button();
    if (!talking) mood("idle");
    suggest();
  }
}

function stop() {
  if (busy) busy.abort();
  api("stop", {}).catch(() => {});
  Voice.cancel();
}

/* ---- controls ---- */
input.addEventListener("input", button);
$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value;
  // While it talks, an empty box means "stop"; typed text interrupts with a new question.
  if (!text.trim()) { if (busy || talking) stop(); return; }
  input.value = "";
  ask(text);
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") stop(); });

function toggle(button, key, target) {
  const set = (on) => { button.setAttribute("aria-pressed", String(on)); target.enabled = on; save(key, on ? "1" : "0"); };
  set(load(key) !== "0");
  button.addEventListener("click", () => set(!target.enabled));
}
toggle($("voiceBtn"), "voice", Voice);
toggle($("sfxBtn"), "sfx", Sfx);

$("newBtn").addEventListener("click", async () => {
  stop();
  await api("reset", {}).catch(() => {});
  log.replaceChildren();
  hello();
  input.focus();
});
for (const name of Sfx.names) {
  const b = el("button", "", name);
  b.type = "button";
  b.addEventListener("click", () => Sfx.play(name, true));
  $("board").append(b);
}
function suggest() {
  const picks = [...SUGGESTIONS].sort(() => Math.random() - 0.5).slice(0, 4);
  $("chips").replaceChildren(...picks.map((text) => {
    const b = el("button", "", text);
    b.type = "button";
    b.addEventListener("click", () => ask(text));
    return b;
  }));
}
function hello() {
  const msg = el("div", "msg bot-msg");
  msg.append(el("div", "bubble", "Hi, I'm Dumb Chatbot. Ask me anything and I'll answer fast, loudly and wrong."));
  log.append(msg);
  suggest();
}

/* ---- status ---- */
const STATUS = { loading: "Brain warming up, you can already chat", ready: "Brain ready",
  missing: "No model found, using old memories", failed: "Brain failed to load, using old memories",
  offline: "Disconnected. Reopen the app." };
async function poll() {
  let state = "offline", detail = "";
  try {
    const res = await api("status");
    if (res.ok) ({ status: state, detail } = await res.json());
  } catch { /* shown as offline */ }
  document.body.dataset.status = state;
  const extra = state === "ready" && Voice.enabled && !Voice.available ? " (no offline voice installed)" : "";
  $("statusText").textContent = (STATUS[state] || state) + extra;
  $("status").title = detail || (Voice.name ? "Voice: " + Voice.name : "");
  setTimeout(poll, state === "ready" ? 5000 : 1000);
}
addEventListener("pagehide", () => { Voice.cancel(); navigator.sendBeacon("/api/bye", token); });

hello();
poll();
