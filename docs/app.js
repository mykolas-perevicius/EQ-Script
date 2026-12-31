const $ = (id) => document.getElementById(id);
const colors = [
  "#ff986f",
  "#ffce62",
  "#bdff70",
  "#5cd7ff",
  "#be9aff",
  "#ff88bd",
];
const presets = {
  "Clearer voice": [
    ["highpass", 85, 0, 0.71],
    ["peak", 320, -3],
    ["peak", 3100, 4],
    ["highshelf", 9000, 2],
  ],
  "Less boom": [
    ["lowshelf", 110, -6],
    ["peak", 230, -3, 1.5],
    ["peak", 2300, 1],
  ],
  Warmer: [
    ["lowshelf", 120, 4],
    ["peak", 450, -2],
    ["peak", 1800, 3],
    ["highshelf", 6500, -4],
  ],
  "Phone speaker": [
    ["highpass", 400, 0, 0.71],
    ["peak", 1500, 4],
    ["lowpass", 3400, 0, 0.71],
  ],
};
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
const pressed = (el, on) => el.setAttribute("aria-pressed", on);
let micAnalyser = null,
  pinching = false,
  ctx,
  analyser,
  source,
  result,
  playing = false,
  offset = 0,
  start = 0,
  active,
  original = false;
let bands = [],
  selected = 0,
  preset,
  limit,
  version = 0,
  busy = false,
  newSource = false;
const rate = () => source.sampleRate;
const position = () =>
  playing ? (ctx.currentTime - start) % source.duration : offset;
const workerCode =
  [section, render, wav, workerMain].map((f) => f.toString()).join("\n") +
  "\nworkerMain()";
const worker = new Worker(
  URL.createObjectURL(new Blob([workerCode], { type: "text/javascript" })),
);

function generate(tone) {
  const sr = 44100,
    buf = new AudioBuffer({
      length: sr * 6,
      sampleRate: sr,
      numberOfChannels: 1,
    });
  const x = buf.getChannelData(0);
  let seed = 17,
    noise = 0;
  for (let i = 0; i < x.length; i++) {
    const t = i / sr,
      beat = t % 0.5,
      hat = t % 0.125;
    seed = (seed * 16807) % 2147483647;
    const white = seed / 1073741824 - 1;
    noise = 0.92 * noise + 0.08 * white;
    const kick =
      0.46 *
      Math.sin(2 * Math.PI * (62 * beat - 2 * Math.exp(-50 * beat))) *
      Math.exp(-12 * beat);
    const snare = t % 1 >= 0.5 ? noise * 1.4 * Math.exp(-16 * beat) : 0;
    const tick = white * Math.exp(-100 * hat) * (0.06 + 0.14 * (beat >= 0.25));
    x[i] = tone
      ? 0.15 * Math.sin(880 * Math.PI * t)
      : kick + snare + tick + 0.19 * noise;
  }
  return buf;
}

function load(buf, title, button) {
  stop();
  $("suggestion").hidden = true;
  offset = 0;
  source = buf;
  const raw = buf.getChannelData(0);
  overview = Float32Array.from(
    { length: 32768 },
    (_, i) => raw[Math.floor((i * raw.length) / 32768)],
  );
  result = null;
  newSource = true;
  limit = Math.min(20000, Math.floor(rate() * 0.49));
  $("hz").max = limit;
  $("name").textContent = title;
  for (const el of [$("demo"), $("tone"), $("open")])
    pressed(el, el === button);

  update();
}
$("demo").onclick = () =>
  load(generate(false), "Studio drums · 44.1 kHz", $("demo"));
$("tone").onclick = () =>
  load(generate(true), "440 Hz sine · 44.1 kHz", $("tone"));
$("open").onclick = () => $("file").click();
$("file").onchange = (e) => openFile(e.target.files[0]);
document.ondragover = (e) => {
  e.preventDefault();
  document.body.className = "drag";
};
document.ondragleave = () => (document.body.className = "");
document.ondrop = (e) => {
  e.preventDefault();
  document.body.className = "";
  openFile(e.dataTransfer.files[0]);
};
async function decode(file) {
  const bytes = await file.arrayBuffer(),
    view = new DataView(bytes);
  // Decode WAV at its native rate even on hardware set to a different rate.
  let sr = 48000;
  if (view.getUint32(8) === 0x57415645) {
    for (let p = 12; p + 8 <= bytes.byteLength;) {
      if (view.getUint32(p) === 0x666d7420) {
        sr = view.getUint32(p + 12, true);
        break;
      }
      const len = view.getUint32(p + 4, true);
      p += 8 + len + (len % 2);
    }
  }
  const buf = await new OfflineAudioContext(2, 1, sr).decodeAudioData(bytes);
  if (buf.numberOfChannels > 2) throw Error();
  return buf;
}
async function openFile(file) {
  if (!file) return;
  try {
    const buf = await decode(file);
    load(buf, file.name + " · " + buf.sampleRate / 1000 + " kHz", $("open"));
  } catch {
    alert("Cannot decode this file. Try a mono or stereo PCM WAV.");
  }
  $("file").value = "";
}

function audibleBands() {
  return bands.map((b) => ({ ...b, hz: Math.min(b.hz, limit) }));
}
const blockSize = 262144;
const yieldUI = () => new Promise((resolve) => setTimeout(resolve, 0));
async function requestRender() {
  if (busy) return;
  busy = true;
  // For long clips, let the worker overwrite its input copy and transfer
  // ownership back. Only short clips retain a dry cache for the next edit.
  const inPlace = source.length * source.numberOfChannels > 4000000;
  if (newSource || inPlace) {
    const track = source;
    newSource = false;
    for (let offset = 0; offset < track.length; offset += blockSize) {
      const chunk = Array.from({ length: track.numberOfChannels }, (_, i) => {
        const block = new Float32Array(
          Math.min(blockSize, track.length - offset),
        );
        track.copyFromChannel(block, i, offset);
        return block;
      });
      worker.postMessage(
        { chunk, offset, length: track.length },
        chunk.map((ch) => ch.buffer),
      );
      if (offset && offset % (blockSize * 8) === 0) await yieldUI();
      if (track !== source) {
        busy = false;
        return requestRender();
      }
    }
  }
  worker.postMessage({
    id: version,
    inPlace,
    bands: audibleBands(),
    rate: rate(),
  });
}
worker.onmessage = async ({ data }) => {
  if (data.id === version) {
    const buf = new AudioBuffer({
      numberOfChannels: data.channels.length,
      length: source.length,
      sampleRate: rate(),
    });
    for (
      let offset = 0;
      offset < buf.length && data.id === version;
      offset += blockSize
    ) {
      data.channels.forEach((ch, i) =>
        buf.copyToChannel(ch.subarray(offset, offset + blockSize), i, offset),
      );
      if (offset && offset % (blockSize * 8) === 0) await yieldUI();
    }
    if (data.id === version) {
      result = {
        buf,
        dryGain: data.dryGain,
        wetGain: data.wetGain,
        file: data.file,
        wetPeak: data.wetPeak,
      };
      $("save").disabled = $("blind").disabled = $("exportEQ").disabled = false;
      $("status").textContent = "RMS matched";
      if (playing) route();
    }
  }
  busy = false;
  if (data.id !== version) requestRender();
};
$("save").onclick = async () => {
  const file = new File([result.file], "eq-lab.wav", { type: "audio/wav" });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file] });
      return;
    } catch (error) {
      if (error.name === "AbortError") return;
    }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(file);
  a.download = file.name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
};
function fadeOut() {
  if (!active) return;
  const now = ctx.currentTime;
  const param = active.level.gain;
  if (param.cancelAndHoldAtTime) param.cancelAndHoldAtTime(now);
  else {
    const value = param.value;
    param.cancelScheduledValues(now);
    param.setValueAtTime(value, now);
  }
  active.level.gain.linearRampToValueAtTime(0, now + 0.012);
  active.node.stop(now + 0.013);
  active = null;
}
function route() {
  fadeOut();
  const node = ctx.createBufferSource(),
    level = ctx.createGain(),
    now = ctx.currentTime;
  const ready = result && !$("save").disabled;
  node.buffer = original || !ready ? source : result.buf;
  node.loop = true;
  let last = node,
    gain = original ? (result?.dryGain ?? 1) : 1;
  // Preview edits immediately while the worker measures the whole track.
  if (!ready && !original) {
    for (const b of audibleBands()) {
      const co = section(b, rate());
      // Native IIRs operate at the output device rate.
      const hw =
        ctx.sampleRate === rate()
          ? co
          : section(
              { ...b, hz: Math.min(b.hz, ctx.sampleRate * 0.49) },
              ctx.sampleRate,
            );
      last = last.connect(ctx.createIIRFilter(hw.slice(0, 3), hw.slice(3)));
    }
    gain = result?.wetGain ?? 0.5;
  }
  last.connect(level).connect(analyser);
  level.gain.setValueAtTime(0, now);
  level.gain.linearRampToValueAtTime(gain, now + 0.012);
  node.start(now, position());
  active = { node, level };
}
function stop() {
  if (playing) {
    offset = position();
    fadeOut();
  }
  playing = false;
  $("play").className = "";
  $("play").setAttribute("aria-label", "Play");
}
$("play").onclick = () => {
  if (playing) {
    stop();
    return;
  }
  unlock();
  playing = true;
  start = ctx.currentTime - offset;
  route();
  $("play").className = "on";
  $("play").setAttribute("aria-label", "Pause");
};
$("seek").oninput = (e) => {
  offset = (source.duration * Number(e.target.value)) % source.duration;
  if (playing) {
    start = ctx.currentTime - offset;
    route();
  }
};
function compare(a) {
  original = a;
  pressed($("dry"), a);
  pressed($("wet"), !a);
  if (playing) route();
}
$("dry").onclick = () => compare(true);
$("wet").onclick = () => compare(false);
compare(false);

function choose(name) {
  preset = name;
  selected = name ? Math.min(2, presets[name].length - 1) : 0;
  bands = (
    presets[name] || [
      ["peak", 120, 0],
      ["peak", 1000, 0],
      ["peak", 6000, 0],
    ]
  ).map(([type, hz, gain, q = 1]) => ({
    type,
    hz,
    gain,
    q,
  }));
  rebuild();
}
function button(text, action) {
  const el = document.createElement("button");
  el.textContent = text;
  el.onclick = action;
  return el;
}
for (const name of Object.keys(presets))
  $("presets").append(button(name, () => choose(name)));
$("reset").onclick = () => choose(null);
$("remove").onclick = () => {
  bands.splice(selected, 1);
  selected = 0;
  preset = null;
  rebuild();
};
function select(i) {
  selected = i;
  const b = bands[i];
  for (const id of ["type", "hz", "gain", "q"])
    $(id).value = id === "hz" ? Math.min(limit, b.hz) : b[id];
  $("gain").disabled = b.type.endsWith("pass");
  $("q").disabled = b.type.endsWith("shelf");
  document
    .querySelectorAll(".point,.band")
    .forEach((el) => pressed(el, Number(el.dataset.i) === i));
}
function rebuild() {
  $("points").replaceChildren();
  $("bands").replaceChildren();
  bands.forEach((b, i) => {
    for (const point of [true, false]) {
      const el = button(i + 1, () => select(i));
      el.className = point ? "point" : "band";
      el.dataset.i = i;
      el.style.setProperty("--color", colors[i]);
      el.setAttribute("aria-label", "Band " + (i + 1));
      $(point ? "points" : "bands").append(el);
      if (!point) continue;
      el.onfocus = () => select(i);
      el.onpointerdown = (e) => {
        select(i);
        el.setPointerCapture(e.pointerId);
      };
      el.onpointermove = (e) => {
        if (pinching || !el.hasPointerCapture(e.pointerId)) return;
        const rect = $("plot").getBoundingClientRect();
        b.hz = Math.round(
          freq(clamp((e.clientX - rect.left - left) / width, 0, 1)),
        );
        if (!b.type.endsWith("pass")) {
          const target = (0.5 - (e.clientY - rect.top - topPad) / height) * 24;
          const others = response(
            filters.filter((_, j) => j !== i),
            b.hz,
            rate(),
          );
          b.gain = clamp(
            Math.round(
              (target - others) * (b.type.endsWith("shelf") ? 20 : 10),
            ) / 10,
            -12,
            12,
          );
        }
        edit();
      };
      el.onkeydown = (e) => {
        if (!e.key.startsWith("Arrow")) return;
        e.preventDefault();
        const delta = e.shiftKey ? 10 : 1;
        if (["ArrowLeft", "ArrowRight"].includes(e.key))
          b.hz = clamp(
            b.hz +
              (e.key === "ArrowLeft" ? -1 : 1) * Math.ceil(b.hz * 0.01) * delta,
            20,
            limit,
          );
        else if (!b.type.endsWith("pass"))
          b.gain = clamp(
            b.gain + (e.key === "ArrowUp" ? 1 : -1) * delta * 0.5,
            -12,
            12,
          );
        edit();
      };
    }
  });
  const add = button("+", () => {
    selected = bands.length;
    bands.push({ type: "peak", hz: Math.min(1000, limit), gain: 0, q: 1 });
    preset = null;
    rebuild();
  });
  add.setAttribute("aria-label", "Add band");
  add.disabled = bands.length >= 6;
  add.className = "band";
  $("bands").append(add);
  $("remove").disabled = bands.length === 1;
  update();
}
function edit() {
  preset = null;
  update();
}
for (const id of ["type", "gain", "hz", "q"])
  $(id).onchange = (e) => {
    const el = e.target;
    if (id === "type") bands[selected].type = el.value;
    else if (el.value) bands[selected][id] = clamp(+el.value, +el.min, +el.max);
    edit();
  };
let filters = [];
function update() {
  if (!bands.length) return;
  document.dispatchEvent(new Event("eqchange"));
  select(selected);
  for (const el of $("presets").children)
    pressed(el, el.textContent === preset);
  filters = audibleBands().map((b) => section(b, rate()));
  version++;
  if (result && source.length * source.numberOfChannels > 4000000) {
    result.buf = null;
    result.file = null;
  }
  $("save").disabled = $("blind").disabled = $("exportEQ").disabled = true;
  $("status").textContent = "Matching…";
  requestRender();
  if (playing && !original) route();
  draw();
}
let left = 44,
  topPad = 22,
  width,
  height;
const freq = (x) => 20 * (limit / 20) ** x;
const xPos = (f) => left + (width * Math.log(f / 20)) / Math.log(limit / 20);
const yPos = (db) => topPad + height * (0.5 - clamp(db, -12, 12) / 24);
function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    d = devicePixelRatio;
  if (el.width !== Math.round(w * d) || el.height !== Math.round(h * d)) {
    el.width = w * d;
    el.height = h * d;
  }
  const c = el.getContext("2d");
  c.setTransform(d, 0, 0, d, 0, 0);
  c.clearRect(0, 0, w, h);
  return [c, w, h];
}
const bins = new Uint8Array(2048);
function draw() {
  const [c, w, h] = canvas("graph");
  width = w - left - 24;
  height = h - topPad - 36;
  const bottom = topPad + height,
    right = left + width;
  c.lineWidth = 1;
  c.font = "11px monospace";
  c.textBaseline = "middle";
  function line(x, y, x2, y2, color) {
    c.strokeStyle = color;
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(x2, y2);
    c.stroke();
  }
  c.fillStyle = "#a1a8ae";
  c.textAlign = "right";
  c.fillText("dB", left - 10, topPad - 15);
  c.fillText("Hz", left - 10, bottom + 18);
  for (let db = -12; db <= 12; db += 6) {
    const y = yPos(db);
    line(left, y, right, y, db ? "#30363a" : "#555e63");
    c.fillText((db > 0 ? "+" : "") + db, left - 10, y);
  }
  c.textAlign = "center";
  let last = -100;
  for (const f of [
    20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200, 300, 400, 500, 600, 700, 800,
    900, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
    15000, 20000,
  ]) {
    if (f > limit) break;
    const x = xPos(f),
      major = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].includes(
        f,
      );
    line(x, topPad, x, bottom, major ? "#31363b" : "#22272b");
    if (major && x - last > 32) {
      c.fillText(f >= 1000 ? f / 1000 + "k" : f, x, bottom + 18);
      last = x;
    }
  }
  if ((micAnalyser || (playing && analyser)) && $("spectrum").checked) {
    (micAnalyser || analyser).getByteFrequencyData(bins);
    const grad = c.createLinearGradient(0, topPad, 0, bottom);
    grad.addColorStop(0, "#91caffaa");
    grad.addColorStop(1, "#6296e125");
    c.fillStyle = grad;
    for (let x = 0; x < width; x += 3) {
      const bin = (f) => Math.floor((f * 4096) / ctx.sampleRate);
      let value = 0;
      for (
        let j = bin(freq(x / width));
        j <= bin(freq((x + 3) / width)) && j < bins.length;
        j++
      )
        value = Math.max(value, bins[j]);
      c.fillRect(left + x, bottom, 2, (-height * 0.86 * value) / 255);
    }
  }
  c.beginPath();
  for (let i = 0; i <= width; i++)
    c.lineTo(left + i, yPos(response(filters, freq(i / width), rate())));
  c.lineWidth = 2.6;
  c.strokeStyle = "#c2fc68";
  c.stroke();
  c.lineTo(right, bottom);
  c.lineTo(left, bottom);
  const fill = c.createLinearGradient(0, topPad, 0, bottom);
  fill.addColorStop(0, "#baff6640");
  fill.addColorStop(1, "#baff6600");
  c.fillStyle = fill;
  c.fill();
  audibleBands().forEach((b, i) => {
    const el = $("points").children[i];
    el.style.left = xPos(b.hz) + "px";
    el.style.top = yPos(response(filters, b.hz, rate())) + "px";
    el.setAttribute(
      "aria-label",
      "Band " +
        (i + 1) +
        ", " +
        b.type +
        ", " +
        b.hz +
        " Hz" +
        (b.type.endsWith("pass") ? "" : ", " + b.gain + " dB"),
    );
  });
}
function clock(t) {
  return Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
}
let overview,
  lastFrame = "";
function frame() {
  requestAnimationFrame(frame);
  const key = [
    version,
    offset,
    innerWidth,
    innerHeight,
    $("spectrum").checked,
    playing,
  ].join();
  if (!playing && !micAnalyser && key === lastFrame) return;
  lastFrame = key;
  const t = position(),
    fraction = t / source.duration;
  $("time").textContent = clock(t) + " / " + clock(source.duration);
  $("seek").value = fraction;
  const [c, w, h] = canvas("wave"),
    samples = overview;
  for (let i = 0; i < w; i += 4) {
    let peak = 0;
    for (let j = 0; j < 48; j++)
      peak = Math.max(
        peak,
        Math.abs(samples[Math.floor(((i + j / 12) * samples.length) / w)] || 0),
      );
    const size = Math.max(2, Math.min(h, peak * h * 1.7));
    c.fillStyle = i / w <= fraction ? "#c2fc68" : "#88939c";
    c.fillRect(i, (h - size) / 2, 2, size);
  }
  draw();
}
$("demo").click();
choose("Warmer");
frame();

function unlock() {
  try {
    if (navigator.audioSession) navigator.audioSession.type = "playback";
  } catch {}
  if (!ctx) {
    ctx = new AudioContext();
    analyser = ctx.createAnalyser();
    analyser.fftSize = 4096;
    // Bound transient preview levels during edits.
    const ceiling = ctx.createWaveShaper();
    ceiling.curve = new Float32Array([-0.99, 0, 0.99]);
    analyser.connect(ceiling).connect(ctx.destination);
  }
  ctx.resume().catch(() => {
    $("notice").textContent = "Tap Play to resume audio.";
    stop();
  });
  ctx.onstatechange = () => {
    if (ctx.state === "interrupted" || ctx.state === "suspended") stop();
  };
}
