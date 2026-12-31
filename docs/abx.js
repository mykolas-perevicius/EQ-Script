// The test has no persistent state, global answer key or analyser connection.
(() => {
  const dialog = $("abx"),
    listen = [...$("listen").children],
    guesses = [...$("guess").children];
  const trials = 10;
  function chance(hits) {
    // Exact upper tail. With ten trials all coefficients and 2^10 are exact integers.
    let term = 1,
      sum = 0;
    for (let i = 0; i <= trials; i++) {
      if (i >= hits) sum += term;
      term = (term * (trials - i)) / (i + 1);
    }
    return sum;
  }

  function excerpt(buf, first, length) {
    const audio = new AudioBuffer({
      length,
      numberOfChannels: buf.numberOfChannels,
      sampleRate: buf.sampleRate,
    });
    const fade = Math.min(
      Math.floor(buf.sampleRate * 0.015),
      Math.floor(length / 2),
    );
    let power = 0,
      peak = 0;
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const samples = audio.getChannelData(c);
      buf.copyFromChannel(samples, c, first);
      for (let j = 0; j < fade; j++) {
        const factor = 0.5 - 0.5 * Math.cos((Math.PI * j) / fade);
        samples[j] *= factor;
        samples[length - 1 - j] *= factor;
      }
      for (let j = 0; j < length; j++) {
        power += samples[j] ** 2;
        peak = Math.max(peak, Math.abs(samples[j]));
      }
    }
    return { audio, power, peak };
  }
  function pair() {
    const length = Math.min(source.length, rate() * 8);
    if (length < rate() * 0.05) return null;
    const first = Math.min(Math.floor(offset * rate()), source.length - length);
    const clips = [source, result.buf].map((buf) =>
      excerpt(buf, first, length),
    );
    const target = Math.min(...clips.map((c) => c.power));
    if (!Number.isFinite(target) || target / length < 1e-14) return null;
    const gains = clips.map((c) => Math.sqrt(target / c.power));
    const ceiling = Math.max(
      1,
      ...clips.map((c, i) => (c.peak * gains[i]) / 0.95),
    );
    clips.forEach(({ audio }, i) => {
      for (let c = 0; c < audio.numberOfChannels; c++) {
        const x = audio.getChannelData(c);
        for (let j = 0; j < length; j++) x[j] *= gains[i] / ceiling;
      }
    });
    $("clip").textContent =
      clock(first / rate()) +
      " · " +
      (length / rate()).toFixed(1) +
      " s loop · RMS matched";
    return clips.map((c) => c.audio);
  }

  let clips,
    paths = [],
    order,
    key,
    completed,
    hits,
    heard,
    current = -1,
    available = 0;
  function start() {
    paths = clips.map((audio) => {
      const node = ctx.createBufferSource(),
        gain = ctx.createGain();
      node.buffer = audio;
      node.loop = true;
      gain.gain.value = 0;
      node.connect(gain).connect(ctx.destination);
      return { node, param: gain.gain };
    });
    // Both signals always run at the same sample position.
    const at = ctx.currentTime + 0.025;
    paths.forEach(({ node }) => node.start(at));
    available = at;
  }
  function switchTo(index, finish = false) {
    if (!paths.length) return;
    const t = Math.max(ctx.currentTime + 0.008, available);
    // Every tap, even a repeat of the current signal, dips through silence.
    // Schedule both envelopes every time, without data-dependent restarts.
    paths.forEach(({ node, param }, i) => {
      param.setValueAtTime(Number(i === current), t);
      param.linearRampToValueAtTime(0, t + 0.018);
      param.setValueAtTime(0, t + 0.026);
      param.linearRampToValueAtTime(Number(i === index), t + 0.044);
      param.setValueAtTime(Number(i === index), t + 0.045);
      if (finish) node.stop(t + 0.046);
    });
    current = index;
    available = t + 0.045;
    if (finish) paths = [];
  }
  function next() {
    const bits = crypto.getRandomValues(new Uint8Array(2));
    order = bits[0] & 1;
    key = bits[1] & 1;
    heard = 0;
    $("progress").textContent = "TRIAL " + (completed + 1) + " / " + trials;
    listen.forEach((el) => pressed(el, false));
    guesses.forEach((el) => (el.disabled = true));
  }
  listen.forEach(
    (el, i) =>
      (el.onclick = () => {
        unlock();
        // Bound the automation backlog even with key repeat or a stalled clock.
        if (paths.length && available > ctx.currentTime + 0.15) return;
        if (!paths.length) start();
        switchTo(order ^ (i === 2 ? key : i));
        heard |= 1 << i;
        listen.forEach((b) => pressed(b, b === el));
        guesses.forEach((b) => (b.disabled = heard !== 7));
      }),
  );
  guesses.forEach(
    (el, i) =>
      (el.onclick = () => {
        if (heard !== 7 || completed >= trials) return;
        hits += Number(i === key);
        completed++;
        const done = completed === trials;
        switchTo(-1, done);
        if (!done) {
          next();
          return;
        }
        clips = null;
        $("trial").hidden = true;
        $("progress").textContent = "TEST COMPLETE";
        $("abxTitle").textContent = hits + " / " + trials + " correct";
        const n = chance(hits),
          den = 2 ** trials;
        $("verdict").textContent =
          "Chance of at least this many correct by guessing: " +
          n +
          "/" +
          den +
          " (" +
          (100 * n) / den +
          "%).";
      }),
  );
  $("blind").onclick = () => {
    stop();
    disconnectMic();
    clips = pair();
    if (!clips) {
      $("notice").textContent =
        "Choose a non-silent passage of at least 50 ms.";
      return;
    }
    hits = completed = 0;
    $("trial").hidden = false;
    $("abxTitle").textContent = "Which one matches X?";
    $("verdict").textContent = "";
    next();
    dialog.showModal();
  };
  function leave() {
    if (!dialog.open) return;
    switchTo(-1, true);
    clips = null;
    dialog.close();
  }
  $("leave").onclick = leave;
  dialog.oncancel = (e) => {
    e.preventDefault();
    leave();
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) leave();
  });
  document.addEventListener("eqchange", leave);
  window.addEventListener("pagehide", leave);
})();
