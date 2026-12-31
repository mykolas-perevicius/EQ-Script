(() => {
  const dialog = $("exchange");
  const codes = {
    peak: "PK",
    lowshelf: "LSC",
    highshelf: "HSC",
    lowpass: "LPQ",
    highpass: "HPQ",
  };
  const types = new Map(Object.entries(codes).map(([k, v]) => [v, k]));
  const header = "type,frequency_hz,gain_db,q";
  const filenames = {
    apo: "EQ-Lab-APO.txt",
    auto: "EQ-Lab ParametricEQ.txt",
    plain: "EQ-Lab.csv",
  };
  function preamp() {
    // Search on the bilinear transform's frequency axis, including peaks near
    // Nyquist. Reserve 0.1 dB beyond the larger of response and actual file peak.
    let max = Math.max(0, 20 * Math.log10(result.wetPeak));
    for (let i = -16 * 2048; i <= 16 * 2048; i++) {
      const hz = (Math.atan(Math.exp(i / 2048)) * rate()) / Math.PI;
      max = Math.max(max, response(filters, hz, rate()));
    }
    const safe = -Math.ceil((max + 0.1) * 100) / 100;
    return Math.min(safe, filePreamp?.db ?? 0);
  }
  function normalized(b) {
    return {
      ...b,
      gain: b.type.endsWith("pass") ? 0 : b.gain,
      q: b.type.endsWith("shelf") ? Math.SQRT1_2 : b.q,
    };
  }
  function encode(format, db) {
    const plain = format === "plain";
    const rows = plain
      ? ["preamp_db," + db, header]
      : ["Preamp: " + db + " dB"];
    if (format === "apo")
      rows.push("# EQ Lab reference rate: " + rate() + " Hz");
    audibleBands()
      .map(normalized)
      .forEach(({ type, hz, gain, q }, i) => {
        if (plain) rows.push([type, hz, gain, q].join(","));
        else {
          const level = type.endsWith("pass") ? "" : " Gain " + gain + " dB";
          rows.push(
            "Filter " +
              (i + 1) +
              ": ON " +
              codes[type] +
              " Fc " +
              hz +
              " Hz" +
              level +
              " Q " +
              q,
          );
        }
      });
    return rows.join("\r\n") + "\r\n";
  }
  function fail(message) {
    throw new Error(message);
  }
  function numeric(token, min, max, label) {
    if (
      !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(token) ||
      !(Number(token) >= min && Number(token) <= max)
    )
      fail(label + " must be " + min + " to " + max + ".");
    return Number(token);
  }
  function band(type, hz, gain, q) {
    if (!Object.hasOwn(codes, type)) fail("Unsupported filter type.");
    const b = {
      type,
      hz: numeric(hz, 20, limit, "Frequency (Hz)"),
      gain: numeric(gain, -12, 12, "Gain (dB)"),
      q: numeric(q, 0.1, 20, "Q"),
    };
    if (type.endsWith("shelf") && Math.abs(b.q - Math.SQRT1_2) > 0.0005)
      fail("Only slope 1 shelves (Q 0.707) are supported.");
    if (type.endsWith("pass") && b.gain !== 0)
      fail("Pass filters must have zero gain.");
    return normalized(b);
  }
  function parse(text) {
    const lines = text
      .split(/\r?\n/)
      .map((row) => row.trim())
      .filter((row) => row && !row.startsWith("#"));
    const first = lines.shift() || "";
    const plain = first.startsWith("preamp_db,");
    const match = first.match(
      plain ? /^preamp_db,([^,]+)$/ : /^Preamp:\s+(\S+)\s+dB$/i,
    );
    if (!match) fail("Expected a Preamp line or preamp_db CSV header.");
    const db = numeric(match[1], -200, 24, "Preamp (dB)");
    if (plain && lines.shift() !== header)
      fail("Expected CSV columns: " + header);
    if (lines.length < 1 || lines.length > 6)
      fail("Choose a file with 1 to 6 filters.");
    const curve = lines.map((row, i) => {
      if (plain) {
        const fields = row.split(",").map((x) => x.trim());
        if (fields.length !== 4)
          fail("Expected four columns on filter " + (i + 1) + ".");
        return band(...fields);
      }
      const m = row.match(
        /^Filter\s+(\d+):\s+ON\s+(PK|LSC|HSC|LPQ|HPQ)\s+Fc\s+(\S+)\s+Hz(?:\s+Gain\s+(\S+)\s+dB)?\s+Q\s+(\S+)$/i,
      );
      if (!m || Number(m[1]) !== i + 1)
        fail(
          "Invalid or unsupported filter " +
            (i + 1) +
            ". Check type, order and units.",
        );
      const type = types.get(m[2].toUpperCase());
      if (type.endsWith("pass") !== (m[4] === undefined))
        fail("Check gain on filter " + (i + 1) + ".");
      return band(type, m[3], m[4] ?? "0", m[5]);
    });
    return { db, curve };
  }
  let db,
    revision,
    request = 0;
  function open(exporting) {
    request++;
    revision = version;
    $("exchangeTitle").textContent = exporting ? "Export EQ" : "Import EQ";
    $("imports").hidden = exporting;
    $("exports").hidden = !exporting;
    $("problem").textContent = "";
    dialog.showModal();
  }
  $("exportEQ").onclick = () => {
    db = preamp();
    $("headroom").textContent =
      "Preamp " + db + " dB · " + rate() + " Hz · " + bands.length + " bands";
    open(true);
  };
  $("importEQ").onclick = () => open(false);
  $("dismissEQ").onclick = () => dialog.close();

  for (const el of $("exports").querySelectorAll("button"))
    el.onclick = () => {
      if (revision !== version) return dialog.close();
      const format = el.dataset.format;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(
        new Blob([encode(format, db)], { type: "text/plain" }),
      );
      a.download = filenames[format];
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    };
  $("eqFile").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    $("problem").textContent = "";
    const id = ++request;
    try {
      if (file.size > 16384) fail("EQ files must be 16 KiB or smaller.");
      const text = await file.text();
      if (id !== request || !dialog.open) return;
      if (revision !== version) fail("Audio or EQ changed. Reopen Import EQ.");
      const parsed = parse(text);
      // Commit only after validating every row.
      filePreamp = { curve: JSON.stringify(parsed.curve), db: parsed.db };
      bands = parsed.curve;
      selected = 0;
      preset = null;
      rebuild();
      dialog.close();
      $("notice").textContent =
        "Imported " +
        bands.length +
        " bands. File preamp " +
        parsed.db +
        " dB. Playback stays RMS matched.";
    } catch (err) {
      if (id === request)
        $("problem").textContent = "EQ unchanged. " + err.message;
    }
  };
})();
