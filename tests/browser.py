"""Offline touch browser smoke test and sample-by-sample comparison with CLI."""

import functools
import os
import subprocess
import sys
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
from blind import blind_test
from exchange import exchange, stress
from features import features
from long_file import benchmark
from playwright.sync_api import expect, sync_playwright


def check(page, root, sr, n):
    src = root / "probe.wav"
    x = np.random.default_rng(sr).uniform(-0.7, 0.7, (sr, n))
    sf.write(src, x, sr, subtype="PCM_16")
    if sr == 22050:
        drop = page.evaluate_handle(
            """bytes => {
            const data=new DataTransfer()
            data.items.add(new File([new Uint8Array(bytes)],"probe.wav",{type:"audio/wav"}))
            return data
        }""",
            list(src.read_bytes()),
        )
        page.dispatch_event("body", "drop", {"dataTransfer": drop})
    else:
        page.locator("#file").set_input_files(src)
    expect(page.locator("#name")).to_contain_text(
        str(sr / 1000).rstrip("0").rstrip(".") + " kHz"
    )
    page.get_by_text("Warmer").click()
    page.get_by_label("Add band").click()
    page.select_option("#type", "lowpass")
    page.fill("#hz", "8000")
    page.press("#hz", "Enter")
    page.get_by_label("Add band").click()
    page.select_option("#type", "highpass")
    page.fill("#hz", "50")
    page.press("#hz", "Enter")
    bands = [
        "lowshelf:120:4:1",
        "peak:450:-2:1",
        "peak:1800:3:1",
        "highshelf:6500:-4:1",
        "lowpass:8000:0:1",
        "highpass:50:0:1",
    ]
    with page.expect_download() as dl:
        page.click("#save")
    dl.value.save_as(root / "web.wav")
    subprocess.run(
        [
            sys.executable,
            "audio_peak_eq.py",
            src,
            root / "cli.wav",
            "--before",
            root / "dry.wav",
            *[f"--band={b}" for b in bands],
        ],
        check=True,
    )

    def read(name):
        data, rate = sf.read(root / name, always_2d=True, dtype="int32")
        assert rate == sr and data.shape == x.shape and abs(data).max() < 0.991 * 2**31
        return data.astype(float) / 65536

    web, cli, dry = map(read, ["web.wav", "cli.wav", "dry.wav"])
    delta = abs(web - cli).max()
    print(sr, n, "max PCM16 difference", delta)
    assert delta <= 1
    assert abs(10 * np.log10(np.mean(web**2) / np.mean(dry**2))) < 0.01


with (
    tempfile.TemporaryDirectory() as tmp,
    sync_playwright() as pw,
    ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(SimpleHTTPRequestHandler, directory="docs")
    ) as server,
):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    browser = getattr(pw, os.environ.get("ENGINE", "chromium")).launch()
    context = browser.new_context(
        has_touch=True, viewport={"width": 402, "height": 874}
    )
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: (print(e), errors.append(str(e))))
    url = f"http://127.0.0.1:{server.server_port}/"
    context.on(
        "request",
        lambda req: (
            None if req.url.startswith((url, "blob:")) else errors.append(req.url)
        ),
    )
    page.goto(url)
    second = page.context.new_page()
    second.on("pageerror", lambda e: (print(e), errors.append(str(e))))
    second.goto(url)
    page.set_default_timeout(10000)
    page.context.set_offline(True)
    blind_test(second)
    assert second.evaluate("localStorage.getItem('ear-v1')") is None
    second.tap("#reset")
    page.bring_to_front()
    assert page.evaluate("!ctx && preset==='Warmer' && bands.length===4")
    page.get_by_text("Clearer voice").click()
    probe = Path(tmp) / "low.wav"
    sf.write(probe, np.zeros(8000), 8000)
    page.locator("#file").set_input_files(probe)
    expect(page.locator("#name")).to_contain_text("low.wav")
    expect(page.locator("#save")).to_be_enabled()
    assert page.evaluate("bands[3].hz===9000 && audibleBands()[3].hz===3920")
    page.tap("#exportEQ")
    page.tap("#dismissEQ")
    page.click("#demo")
    page.locator(".bands .band").nth(3).click()
    assert page.input_value("#hz") == "9000", page.input_value("#hz")
    assert page.evaluate("!ctx && !micAnalyser")
    page.tap("#play")
    page.wait_for_function(
        "()=>ctx.state==='running' && bins.some(x=>x>0)", timeout=8000
    )
    print(
        "audio",
        page.evaluate(
            "() => [ctx.state, typeof AudioParam.prototype.cancelAndHoldAtTime]"
        ),
    )
    page.click("#dry")
    page.click("#wet")
    page.click("#tone")
    page.tap("#play")
    print(
        "audio",
        page.evaluate(
            "() => [ctx.state, typeof AudioParam.prototype.cancelAndHoldAtTime]"
        ),
    )
    for name in ["Phone speaker", "Less boom", "Clearer voice", "Warmer"]:
        page.get_by_text(name).click()
    point = page.locator(".point").nth(2)
    point.press("ArrowUp")
    expect(page.locator("#gain")).to_have_value("3.5")
    box = point.bounding_box()
    page.mouse.move(box["x"] + 13, box["y"] + 13)
    page.mouse.down()
    page.mouse.move(box["x"] + 32, box["y"] + 40, steps=6)
    page.mouse.up()
    assert float(page.input_value("#hz")) > 1800
    assert page.evaluate("document.documentElement.scrollWidth") <= 402
    features(page, Path(tmp))
    second.bring_to_front()
    second.tap("#game")
    expect(second.locator("#score")).to_have_text("6 / 6 correct")
    second.locator(f'#answers button[value="{second.evaluate("answer")}"]').tap()
    expect(second.locator("#score")).to_have_text("7 / 7 correct")
    second.tap("#close")
    assert second.evaluate("bands.length===3 && !preset")
    second.close()
    page.bring_to_front()
    page.wait_for_function("()=>wins===7 && attempts===7")
    for sr, n in [(22050, 2), (44100, 1), (48000, 2)]:
        check(page, Path(tmp), sr, n)
        exchange(page, Path(tmp), sr)
    stress(page, Path(tmp))
    page.get_by_text("Warmer").click()
    benchmark(page, Path(tmp))
    browser.close()
    server.shutdown()
    assert not errors, errors
