"use strict";
/* Dumb sound effects, synthesized on the fly (no files, no loading), and the talking voice. */

const Sfx = (() => {
  let ctx, out;
  let enabled = true;

  function audio() {
    if (!ctx) {
      ctx = new AudioContext({ latencyHint: "interactive" });
      out = ctx.createDynamicsCompressor();
      const master = ctx.createGain();
      master.gain.value = 0.5;
      out.connect(master).connect(ctx.destination);
    }
    if (ctx.state === "suspended") ctx.resume();
    return ctx;
  }

  /* One swept note: frequency points are [seconds, hertz]. */
  function note(type, points, gain, start = 0, wobble = 0) {
    const t0 = ctx.currentTime + start, end = points[points.length - 1][0];
    const osc = ctx.createOscillator(), amp = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(points[0][1], t0);
    for (const [t, f] of points.slice(1)) osc.frequency.exponentialRampToValueAtTime(f, t0 + t);
    if (wobble) {
      const lfo = ctx.createOscillator(), depth = ctx.createGain();
      lfo.frequency.value = wobble;
      depth.gain.value = points[0][1] * 0.06;
      lfo.connect(depth).connect(osc.frequency);
      lfo.start(t0); lfo.stop(t0 + end);
    }
    amp.gain.setValueAtTime(0.0001, t0);
    amp.gain.exponentialRampToValueAtTime(gain, t0 + 0.012);
    amp.gain.setValueAtTime(gain, t0 + end * 0.55);
    amp.gain.exponentialRampToValueAtTime(0.0001, t0 + end);
    osc.connect(amp).connect(out);
    osc.start(t0); osc.stop(t0 + end + 0.02);
  }

  function noise(length, freq, gain, start = 0) {
    const t0 = ctx.currentTime + start;
    const buf = ctx.createBuffer(1, Math.ceil(ctx.sampleRate * length), ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / data.length);
    const src = ctx.createBufferSource(), filter = ctx.createBiquadFilter(), amp = ctx.createGain();
    src.buffer = buf; filter.type = "bandpass"; filter.frequency.value = freq; amp.gain.value = gain;
    src.connect(filter).connect(amp).connect(out);
    src.start(t0);
  }

  const bank = {
    boing: () => note("sine", [[0, 130], [0.08, 420], [0.5, 170]], 0.7, 0, 17),
    honk: () => { for (const s of [0, 0.19]) { note("sawtooth", [[0, 233], [0.15, 208]], 0.4, s); note("square", [[0, 349], [0.15, 311]], 0.18, s); } },
    quack: () => { for (const s of [0, 0.2]) note("sawtooth", [[0, 420], [0.04, 620], [0.16, 230]], 0.45, s, 40); },
    kazoo: () => [[392, 0], [523, 0.13], [466, 0.26], [587, 0.39]].forEach(([f, s]) => note("sawtooth", [[0, f], [0.15, f * 1.02]], 0.28, s, 34)),
    whistle: () => note("sine", [[0, 1500], [0.1, 1650], [0.7, 260]], 0.45, 0, 7),
    trombone: () => [[311, 0, .26], [293, .28, .26], [277, .56, .26], [261, .84, .7]].forEach(([f, s, d]) => note("sawtooth", [[0, f], [d, f * 0.97]], 0.3, s, d > .5 ? 6 : 0)),
    pop: () => note("sine", [[0, 260], [0.09, 950]], 0.6),
    ding: () => { note("sine", [[0, 1319], [0.5, 1319]], 0.35); note("sine", [[0, 2637], [0.35, 2637]], 0.15); },
    drumroll: () => { for (let i = 0; i < 12; i++) noise(0.05, 240, 0.9, i * 0.045); noise(0.4, 6000, 0.7, 0.58); note("sine", [[0, 160], [0.15, 60]], 0.7, 0.56); },
    send: () => note("triangle", [[0, 500], [0.06, 760]], 0.25),
    splat: () => { noise(0.22, 500, 1.2); note("sawtooth", [[0, 110], [0.3, 55]], 0.4, 0, 24); },
  };

  return {
    names: ["boing", "honk", "quack", "kazoo", "whistle", "trombone", "drumroll", "ding", "splat"],
    set enabled(v) { enabled = v; },
    get enabled() { return enabled; },
    unlock: () => { try { audio(); } catch { /* no audio device */ } },
    play(name, force = false) {
      if ((!enabled && !force) || !bank[name]) return false;
      try { audio(); bank[name](); return true; } catch { return false; }
    },
  };
})();

const Voice = (() => {
  const synth = window.speechSynthesis;
  let enabled = true, pending = 0, voice = null, onState = () => {}, generation = 0;

  /* Offline voices only: "online" voices would send every reply to a cloud service. */
  function pick() {
    const local = (synth ? synth.getVoices() : []).filter((v) => v.localService);
    const english = local.filter((v) => v.lang.toLowerCase().startsWith("en"));
    voice = english.find((v) => /david|mark|ravi|george/i.test(v.name)) || english[0] || local[0] || null;
  }
  if (synth) { pick(); synth.addEventListener("voiceschanged", pick); }

  return {
    set enabled(v) { enabled = v; if (!v) this.cancel(); },
    get enabled() { return enabled; },
    get available() { if (!voice) pick(); return Boolean(voice); },
    get name() { return voice ? voice.name : ""; },
    onState(fn) { onState = fn; },
    cancel() {
      generation++;
      pending = 0;
      if (synth) synth.cancel();
      onState(false);
    },
    say(text, serious = false, force = false) {
      if ((!enabled && !force) || !text.trim() || !this.available) return;
      const mine = generation, u = new SpeechSynthesisUtterance(text.trim());
      u.voice = voice; u.lang = voice.lang;
      u.pitch = serious ? 1 : 1.45 + Math.random() * 0.3;
      u.rate = serious ? 1 : 1.12;
      pending++;
      const done = () => {
        if (mine !== generation) return;
        pending = Math.max(0, pending - 1);
        if (!pending) onState(false);
      };
      u.onstart = () => { if (mine === generation) onState(true); };
      u.onend = u.onerror = done;
      synth.speak(u);
    },
    /* Turns a token stream into speech as early as possible: the opener first, then whole sentences. */
    stream(serious = false) {
      const mine = generation;
      let buffer = "", first = true;
      const self = this;
      return {
        push(text) {
          if (mine !== generation) return;
          buffer += text;
          for (;;) {
            const m = buffer.match(first ? /^(?:[^]{6,}?[,:]|[^]*?[.!?])["']?(?=\s)/ : /^[^]*?[.!?]["']?(?=\s)/);
            if (!m) break;
            self.say(m[0], serious);
            buffer = buffer.slice(m[0].length);
            first = false;
          }
        },
        end() { if (mine === generation) { self.say(buffer, serious); buffer = ""; } },
      };
    },
  };
})();
