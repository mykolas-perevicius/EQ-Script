// Robert Bristow-Johnson, Audio EQ Cookbook. Shelf slope S = 1.
function section({ type, hz, gain, q }, rate) {
  const w = (2 * Math.PI * hz) / rate,
    c = Math.cos(w),
    s = Math.sin(w),
    a = 10 ** (gain / 40),
    alpha = s / (2 * q);
  let num,
    den = [1 + alpha, -2 * c, 1 - alpha];
  if (type === "peak") {
    num = [1 + alpha * a, -2 * c, 1 - alpha * a];
    den = [1 + alpha / a, -2 * c, 1 - alpha / a];
  } else if (type.endsWith("pass")) {
    const sign = type === "highpass" ? 1 : -1,
      k = (1 + sign * c) / 2;
    num = [k, -2 * sign * k, k];
  } else {
    const sign = type === "highshelf" ? 1 : -1,
      p = a + 1,
      m = a - 1,
      beta = Math.sqrt(2 * a) * s;
    const top = p + sign * m * c,
      bottom = p - sign * m * c;
    num = [top + beta, -2 * (c * p + sign * m), top - beta].map((v) => v * a);
    den = [bottom + beta, 2 * (sign * m - c * p), bottom - beta];
  }
  return [...num, ...den].map((v) => v / den[0]);
}

function response(sections, hz, rate) {
  const w = (2 * Math.PI * hz) / rate;
  function mag(b0, b1, b2) {
    return Math.hypot((b0 + b2) * Math.cos(w) + b1, (b0 - b2) * Math.sin(w));
  }
  return sections.reduce(
    (db, [b, c, d, e, f, g]) =>
      db + 20 * Math.log10(mag(b, c, d) / mag(e, f, g)),
    0,
  );
}

function render(channels, rate, bands) {
  let input = 0,
    output = 0,
    dryPeak = 0,
    wetPeak = 0;
  const filters = bands.map((b) => section(b, rate));
  const wet = channels.map((src) => {
    const data = new Float64Array(src);
    for (let i = 0; i < src.length; i++) {
      input += src[i] ** 2;
      dryPeak = Math.max(dryPeak, Math.abs(src[i]));
    }
    for (const [b0, b1, b2, , a1, a2] of filters) {
      let z1 = 0,
        z2 = 0;
      for (let i = 0; i < data.length; i++) {
        const x = data[i],
          y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        data[i] = y;
      }
    }
    for (let i = 0; i < data.length; i++) {
      output += data[i] ** 2;
      wetPeak = Math.max(wetPeak, Math.abs(data[i]));
    }
    return data;
  });
  const match = output ? Math.sqrt(input / output) : 1;
  const dryGain = 1 / Math.max(1, dryPeak / 0.99, (wetPeak * match) / 0.99);
  const wetGain = dryGain * match;
  return {
    dryGain,
    wetGain,
    channels: wet.map((ch) => Float32Array.from(ch, (x) => x * wetGain)),
  };
}

function wav(channels, rate) {
  const n = channels.length,
    size = channels[0].length * n * 2;
  const view = new DataView(new ArrayBuffer(44 + size));
  function ascii(offset, str) {
    for (let i = 0; i < str.length; i++)
      view.setUint8(offset + i, str.charCodeAt(i));
  }
  ascii(0, "RIFF");
  ascii(8, "WAVEfmt ");
  ascii(36, "data");
  for (const [offset, value] of [
    [4, size + 36],
    [16, 16],
    [24, rate],
    [28, rate * n * 2],
    [40, size],
  ])
    view.setUint32(offset, value, true);
  for (const [offset, value] of [
    [20, 1],
    [22, n],
    [32, n * 2],
    [34, 16],
  ])
    view.setUint16(offset, value, true);
  let pos = 44;
  for (let i = 0; i < channels[0].length; i++)
    for (const ch of channels) {
      view.setInt16(pos, Math.round(ch[i] * 32768), true);
      pos += 2;
    }
  return view.buffer;
}
function workerMain() {
  let source;
  self.onmessage = ({ data }) => {
    if (data.source) source = data.source;
    const result = render(source, data.rate, data.bands);
    self.postMessage(
      { ...result, id: data.id },
      result.channels.map((c) => c.buffer),
    );
  };
}
