import csv
import re
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import expect
from scipy.signal import sosfreqz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_peak_eq import coefficients


def read(path, rate):
    """Read actual downloads independently of the browser's parser."""
    lines = [row for row in path.read_text().splitlines() if not row.startswith("#")]
    sections = []
    if path.suffix == ".csv":
        pre = float(lines[0].split(",")[1])
        for row in csv.DictReader(lines[1:]):
            sections.append(
                coefficients(
                    row["type"],
                    float(row["frequency_hz"]),
                    float(row["gain_db"]),
                    float(row["q"]),
                    rate,
                )
            )
    else:
        pre = float(re.fullmatch(r"Preamp: ([-.\d]+) dB", lines[0])[1])
        types = {
            "PK": "peak",
            "LSC": "lowshelf",
            "HSC": "highshelf",
            "LPQ": "lowpass",
            "HPQ": "highpass",
        }
        for i, line in enumerate(lines[1:], 1):
            m = re.fullmatch(
                rf"Filter {i}: ON (\w+) Fc ([.\d]+) Hz(?: Gain ([-.\d]+) dB)? Q ([.\d]+)",
                line,
            )
            kind = types[m[1]]
            q = float(m[4])
            if kind.endswith("shelf"):
                assert abs(q - 2**-0.5) < 1e-6
            sections.append(coefficients(kind, float(m[2]), float(m[3] or 0), q, rate))
    return pre, np.array(sections)


def exchange(page, root, rate):
    frequencies = np.geomspace(20, min(20000, 0.49 * rate), 4096)

    def response():
        return np.array(
            page.evaluate(
                "xs=>xs.map(x=>response(filters,x,rate()))", frequencies.tolist()
            )
        )

    original = response()
    for fmt in ["apo", "plain", "auto"]:
        page.tap("#exportEQ")
        with page.expect_download() as download:
            page.tap(f'[data-format="{fmt}"]')
        path = root / download.value.suggested_filename
        download.value.save_as(path)
        pre, sos = read(path, rate)
        assert len(sos) == 6
        db = 20 * np.log10(abs(sosfreqz(sos, worN=frequencies, fs=rate)[1]))
        error = max(abs(original - db))
        assert error < 0.1
        assert pre <= 0 and max(db) + pre <= 0
        assert page.evaluate("result.wetPeak") * 10 ** (pre / 20) <= 1
        page.tap("#dismissEQ")
        page.tap("#reset")
        page.tap("#importEQ")
        page.locator("#eqFile").set_input_files(path)
        expect(page.locator("#exchange")).not_to_be_visible()
        assert max(abs(original - response())) < 0.1
        print(fmt, rate, "dB error", error, "preamp", pre)
    page.tap("#importEQ")
    before = page.evaluate("[snapshot(),version,historyStack.length]")
    for bad in [
        "",
        "NaN",
        "x" * 16385,
        "Preamp: -1 dB\nFilter 1: ON PK Fc 500 Hz Gain 1 dB Q 1\ninvalid",
        "preamp_db,-1\ntype,frequency_hz,gain_db,q\npeak,440,NaN,1",
        "preamp_db,-1\ntype,frequency_hz,gain_db,q\npeak,440,1,0",
        "preamp_db,-1\ntype,frequency_hz,gain_db,q\npeak,50000,1,1",
        "preamp_db,-1\ntype,frequency_hz,gain_db,q\n" + "peak,440,1,1\n" * 7,
    ]:
        page.evaluate("document.getElementById('problem').textContent=''")
        page.locator("#eqFile").set_input_files(
            {"name": "bad.txt", "mimeType": "text/plain", "buffer": bad.encode()}
        )
        expect(page.locator("#problem")).to_contain_text("EQ unchanged")
        assert page.evaluate("[snapshot(),version,historyStack.length]") == before
    page.tap("#dismissEQ")


def stress(page, root):
    # Close a slow read and reopen. A late valid file must not beat a rejected file.
    page.tap("#importEQ")
    page.evaluate("""()=>{
        const text = File.prototype.text
        File.prototype.text = function(){
            if(this.name!=='slow.txt')return text.call(this)
            return new Promise(resolve=>{window.release=()=>resolve('Preamp: -12 dB\\nFilter 1: ON PK Fc 500 Hz Gain 1 dB Q 1')})
        }
    }""")
    picker = page.locator("#eqFile")
    original = page.evaluate("snapshot()")
    picker.set_input_files(
        {"name": "slow.txt", "mimeType": "text/plain", "buffer": b"slow"}
    )
    page.wait_for_function("()=>typeof window.release==='function'")
    page.tap("#dismissEQ")
    page.tap("#importEQ")
    picker.set_input_files(
        {"name": "bad.txt", "mimeType": "text/plain", "buffer": b"bad"}
    )
    expect(page.locator("#problem")).to_contain_text("EQ unchanged")
    page.evaluate("window.release()")
    assert page.evaluate("snapshot()") == original
    # Extreme coincident peaks just below the editor's upper bound.
    data = "preamp_db,-1\ntype,frequency_hz,gain_db,q\n" + "peak,19999.75,12,20\n" * 6
    picker.set_input_files(
        {"name": "peaks.csv", "mimeType": "text/csv", "buffer": data.encode()}
    )
    expect(page.locator("#exchange")).not_to_be_visible()
    page.tap("#exportEQ")
    with page.expect_download() as dl:
        page.tap('[data-format="apo"]')
    path = root / "peak-test.txt"
    dl.value.save_as(path)
    pre, sos = read(path, 48000)
    peak = 20 * np.log10(abs(sosfreqz(sos, worN=[19999.75], fs=48000)[1][0]))
    print("Narrow boost", peak, "dB, preamp", pre)
    assert abs(peak - 72) < 0.001 and pre + peak <= 0
    page.tap("#dismissEQ")
    page.tap("#undo")
    assert page.evaluate("snapshot()") == original
