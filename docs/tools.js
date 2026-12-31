// One undo step per gesture, including a two-finger Q adjustment.
const historyStack = [];
let filePreamp = null;
function snapshot() {
  return JSON.stringify({ bands, preset, selected, filePreamp });
}
let previous = snapshot(),
  gesture = false,
  remembered = false;
function beginGesture() {
  if (!gesture) remembered = false;
  gesture = true;
}
document.addEventListener("eqchange", () => {
  // An imported headroom setting belongs only to the imported curve.
  if (filePreamp && filePreamp.curve !== JSON.stringify(bands))
    filePreamp = null;
  const now = snapshot();
  if (now === previous) return;
  if (!gesture || !remembered) {
    historyStack.push(previous);
    if (historyStack.length > 60) historyStack.shift();
    remembered = true;
  }
  $("undo").disabled = false;
  previous = now;
  $("sharing").hidden = true;
});
$("undo").onclick = () => {
  if (!historyStack.length) return;
  previous = historyStack.pop();
  ({ bands, preset, selected, filePreamp } = JSON.parse(previous));
  $("undo").disabled = !historyStack.length;
  rebuild();
};
document.addEventListener("keydown", (e) => {
  if (
    (e.metaKey || e.ctrlKey) &&
    e.key.toLowerCase() === "z" &&
    e.target.tagName !== "INPUT"
  ) {
    e.preventDefault();
    $("undo").click();
  }
});
const fingers = new Map();
let startQ, distance;
function separation() {
  const [a, b] = fingers.values();
  return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
}
$("plot").addEventListener("pointerdown", (e) => {
  beginGesture();
  fingers.set(e.pointerId, e);
  if (fingers.size === 2) {
    pinching = true;
    distance = separation();
    startQ = bands[selected].q;
  }
});
window.addEventListener("pointermove", (e) => {
  if (!fingers.has(e.pointerId)) return;
  fingers.set(e.pointerId, e);
  if (fingers.size === 2 && !$("q").disabled) {
    bands[selected].q = clamp(
      Math.round(((startQ * separation()) / distance) * 100) / 100,
      0.1,
      20,
    );
    edit();
  }
});
for (const event of ["pointerup", "pointercancel"])
  window.addEventListener(event, (e) => {
    fingers.delete(e.pointerId);
    if (!fingers.size) gesture = pinching = false;
  });
// Limit touch interception to the graph. Page zoom still works elsewhere.
$("plot").addEventListener(
  "touchmove",
  (e) => {
    if (e.touches.length > 1) e.preventDefault();
  },
  { passive: false },
);

const kinds = ["peak", "lowshelf", "highshelf", "lowpass", "highpass"];
$("link").onclick = () => {
  const code = bands
    .map((b) => [kinds.indexOf(b.type), b.hz, b.gain, b.q].join(","))
    .join("_");
  $("address").value = location.href.split("#")[0] + "#eq1=" + code;
  $("sharing").hidden = false;
  $("copy").textContent = "Copy";
  $("address").select();
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("address").value);
    $("copy").textContent = "Copied";
  } catch {
    $("address").select();
    $("copy").textContent = "Select & copy";
  }
};
function restore() {
  if (!location.hash.startsWith("#eq1=")) return;
  const data = location.hash.slice(5);
  const parsed = data.split("_").map((row) => {
    const [type, hz, gain, q] = row.split(",").map(Number);
    return { type: kinds[type], hz, gain, q };
  });
  if (
    data.length > 250 ||
    parsed.length > 6 ||
    !parsed.every(
      (b) =>
        b.type &&
        b.hz >= 20 &&
        b.hz <= 20000 &&
        Math.abs(b.gain) <= 12 &&
        b.q >= 0.1 &&
        b.q <= 20,
    )
  ) {
    $("notice").textContent = "Invalid preset link.";
    return;
  }
  bands = parsed;
  selected = 0;
  preset = null;
  rebuild();
}
window.addEventListener("hashchange", restore);
restore();

// Keep the mic graph separate from playback, file rendering and storage.
let stream,
  micInput,
  mute,
  micRequest = 0;
function disconnectMic() {
  micRequest++;
  stream?.getTracks().forEach((t) => t.stop());
  micInput?.disconnect();
  micAnalyser?.disconnect();
  mute?.disconnect();
  micInput = mute = null;
  stream = null;
  micAnalyser = null;
  pressed($("mic"), false);
  $("notice").textContent = "";
  draw();
}
$("mic").onclick = async () => {
  if ($("mic").getAttribute("aria-pressed") === "true") return disconnectMic();
  unlock();
  pressed($("mic"), true);
  const id = ++micRequest;
  $("notice").textContent =
    "Waiting for microphone permission. Tap Mic to cancel.";
  try {
    const input = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (id !== micRequest) {
      input.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = input;
    micAnalyser = ctx.createAnalyser();
    micAnalyser.fftSize = 4096;
    bins.fill(0);
    // WebKit may stop pulling an unconnected analyser. Silence the sink
    // before connecting anything, so speakers never monitor the mic.
    micInput = ctx.createMediaStreamSource(stream);
    mute = ctx.createGain();
    mute.gain.value = 0;
    micInput.connect(micAnalyser).connect(mute).connect(ctx.destination);
    stream.getAudioTracks()[0].onended = disconnectMic;
    $("spectrum").checked = true;
    $("notice").textContent =
      "● Live microphone · spectrum only. Tap Mic to stop.";
  } catch {
    if (id === micRequest) {
      disconnectMic();
      $("notice").textContent =
        "Mic unavailable. Allow microphone access on HTTPS or localhost.";
    }
  }
};
window.addEventListener("pagehide", disconnectMic);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) disconnectMic();
});

// Ear training uses its own short, level-matched buffer pair.
let wins = 0,
  attempts = 0,
  answer,
  changed,
  gameSource,
  clips;
function readScore() {
  const stats = JSON.parse(localStorage.getItem("ear-v1"));
  if (
    Array.isArray(stats) &&
    stats.length === 2 &&
    stats.every(Number.isSafeInteger) &&
    stats[0] >= 0 &&
    stats[0] <= stats[1]
  ) {
    [wins, attempts] = stats;
  }
}
try {
  readScore();
} catch {}
window.addEventListener("storage", (e) => {
  if (e.key !== "ear-v1") return;
  try {
    readScore();
    score();
  } catch {}
});
function recordGuess(correct) {
  const save = () => {
    try {
      readScore();
    } catch {}
    attempts++;
    wins += Number(correct);
    try {
      localStorage.setItem("ear-v1", JSON.stringify([wins, attempts]));
    } catch {}
    score();
  };
  // Serialize read-modify-write across same-origin tabs on secure origins.
  if (navigator.locks)
    navigator.locks.request("eq-ear-score", save).catch(save);
  else save();
}
function score() {
  $("score").textContent = wins + " / " + attempts + " correct";
}
function audition(i) {
  unlock();
  gameSource?.stop();
  gameSource = ctx.createBufferSource();
  gameSource.buffer = clips[i];
  gameSource.connect(ctx.destination);
  gameSource.start();
}
function round() {
  const level = Math.min(2, Math.floor(wins / 3));
  const options = [
    [100, 1000, 6000],
    [100, 300, 900, 2500, 7000],
    [80, 150, 300, 600, 1200, 2400, 4800, 9600, 14000],
  ][level];
  answer = options[Math.floor(Math.random() * options.length)];
  changed = [10, 7, 4][level] * (Math.random() < 0.5 ? -1 : 1);
  const raw = generate(false)
    .getChannelData(0)
    .slice(0, 44100 * 2);
  const pair = render([raw], 44100, [
    { type: "peak", hz: answer, gain: changed, q: 1 + level * 0.4 },
  ]);
  clips = [raw.map((x) => x * pair.dryGain), pair.channels[0]].map((ch) => {
    const buf = new AudioBuffer({
      length: ch.length,
      sampleRate: 44100,
      numberOfChannels: 1,
    });
    buf.copyToChannel(ch, 0);
    return buf;
  });
  $("level").textContent = "LEVEL 0" + (level + 1) + "  /  EAR TRAINING";
  $("question").textContent =
    changed > 0 ? "Where’s the boost?" : "Where’s the cut?";
  $("feedback").textContent = "";
  $("next").disabled = true;
  $("answers").replaceChildren();
  for (const hz of options) {
    const el = button(hz + " Hz", () => {
      if (!$("next").disabled) return;
      recordGuess(hz === answer);
      for (const choice of $("answers").children) {
        choice.disabled = true;
        if (Number(choice.value) === answer) choice.className = "correct";
      }
      $("feedback").textContent =
        (hz === answer ? "Correct! " : "It was ") +
        answer +
        " Hz · " +
        (changed > 0 ? "+" : "") +
        changed +
        " dB";
      $("next").disabled = false;
    });
    el.value = hz;
    $("answers").append(el);
  }
  score();
  audition(1);
}
for (let i = 0; i < 39; i++) {
  const bar = document.createElement("i");
  bar.style.height =
    12 + Math.sin(i * 0.8) ** 2 * 80 * Math.sin((i * Math.PI) / 39) + "%";
  $("pulse").append(bar);
}
$("game").onclick = () => {
  stop();
  disconnectMic();
  unlock();
  $("round").showModal();
  round();
};
$("round").onclose = () => gameSource?.stop();
$("close").onclick = () => $("round").close();
$("next").onclick = round;
$("plain").onclick = () => audition(0);
$("hiddenEQ").onclick = () => audition(1);

// Estimate spectral shape over evenly spaced excerpts. Separate channel
// energies avoid cancellation when stereo channels are out of phase.
function profile(buf, centres) {
  const sr = buf.sampleRate;
  const size = Math.min(buf.length, Math.round(0.1 * sr));
  const count = Math.min(16, Math.ceil(buf.length / size));
  const block = new Float32Array(size);
  const power = centres.map(() => 0);
  const filters = centres.map((hz) =>
    ["highpass", "lowpass"].map((type, i) =>
      section(
        {
          type,
          hz: Math.min(0.49 * sr, hz * (i ? 1.5 : 1 / 1.5)),
          q: Math.SQRT1_2,
          gain: 0,
        },
        sr,
      ),
    ),
  );
  const scratch = new Float64Array(size);
  for (let ch = 0; ch < buf.numberOfChannels; ch++)
    for (let i = 0; i < count; i++) {
      buf.copyFromChannel(
        block,
        ch,
        Math.floor(((buf.length - size) * (i + 0.5)) / count),
      );
      filters.forEach((pair, index) => {
        scratch.set(block);
        for (const [b0, b1, b2, , a1, a2] of pair) {
          let z = 0,
            v = 0;
          for (let j = 0; j < size; j++) {
            const x = scratch[j],
              y = b0 * x + z;
            z = b1 * x - a1 * y + v;
            v = b2 * x - a2 * y;
            scratch[j] = y;
          }
        }
        for (let j = Math.floor(size * 0.2); j < size; j++)
          power[index] += scratch[j] ** 2;
      });
    }
  const total = power.reduce((sum, v) => sum + v, 0);
  if (total < 1e-10) return null;
  return power.map((v) => 10 * Math.log10(Math.max(v / total, 1e-6)));
}
let suggestions = [];
$("match").onclick = () => $("reference").click();
$("dismiss").onclick = () => ($("suggestion").hidden = true);
$("strength").oninput = () =>
  ($("percent").textContent = $("strength").value + "%");
$("reference").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  const track = source;
  $("suggestion").hidden = false;
  $("warning").textContent = "Comparing frequency balance…";
  $("apply").disabled = true;
  try {
    const ref = await decode(file);
    if (track !== source) return;
    const centres = [80, 200, 500, 1250, 3150, 8000].filter(
      (f) => f < 0.43 * Math.min(ref.sampleRate, rate()),
    );
    const from = profile(track, centres),
      to = profile(ref, centres);
    if (!from || !to) throw Error();
    const delta = from.map((db, i) => to[i] - db);
    const mean = delta.reduce((a, b) => a + b) / delta.length;
    const tooDifferent =
      Math.max(...delta) - Math.min(...delta) > 19 ||
      [from, to].some((p) => p.filter((x) => x > -25).length < 3);
    suggestions = centres.map((hz, i) => ({
      hz,
      type: "peak",
      q: 1.2,
      gain: clamp(delta[i] - mean, -8, 8),
    }));
    $("warning").className = tooDifferent ? "warn" : "";
    $("warning").textContent = tooDifferent
      ? "Too different for a reliable match. Try a similar recording or a low strength."
      : centres.length +
        " suggested bands · replaces the current EQ. Undo to revert.";
    $("apply").disabled = false;
  } catch {
    $("warning").className = "warn";
    $("warning").textContent =
      "Can't match silence or unreadable audio. Try another reference.";
  }
};
$("apply").onclick = () => {
  bands = suggestions.map((b) => ({
    ...b,
    gain: Math.round((b.gain * $("strength").value) / 10) / 10,
  }));
  selected = 0;
  preset = null;
  $("suggestion").hidden = true;
  rebuild();
};
