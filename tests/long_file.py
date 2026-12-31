"""Exercise a full-length stereo render, including worker WAV encoding."""

import threading
import time

import numpy as np
import psutil
import soundfile as sf


def benchmark(page, root):
    sr = 44100
    path = root / "ten-minutes.wav"
    t = np.arange(sr) / sr
    channels = np.column_stack([0.25 * np.sin(2 * np.pi * t * f) for f in [220, 880]])
    with sf.SoundFile(path, "w", sr, 2, subtype="PCM_16") as output:
        for _ in range(600):
            output.write(channels)
    parent = psutil.Process()

    def memory():
        total = 0
        for process in parent.children(recursive=True):
            try:
                total += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total / (1024**2)

    samples = [memory()]
    done = threading.Event()

    def sample():
        while not done.wait(0.05):
            samples.append(memory())

    thread = threading.Thread(target=sample, daemon=True)
    page.evaluate("""() => {
        window.gaps=[]
        let last=performance.now()
        window.tick=setInterval(()=>{
            const now=performance.now()
            gaps.push(now-last)
            last=now
        },50)
    }""")
    thread.start()
    start = time.monotonic()
    try:
        page.locator("#file").set_input_files(path, timeout=90000)
        page.wait_for_function(
            """() => document.querySelector('#name').textContent.includes("ten-minutes") && !document.querySelector('#save').disabled""",
            timeout=120000,
        )
        elapsed = time.monotonic() - start
        page.wait_for_timeout(120)
        beats, gap = page.evaluate(
            "() => {clearInterval(tick);return [gaps.length,Math.max(...gaps)]}"
        )
        print(
            f"10 min 44.1k stereo file to save-ready {elapsed:.2f}s, tree RSS baseline {samples[0]:.0f} MiB, peak {max(samples):.0f} MiB, {beats} UI ticks, max gap {gap:.0f} ms"
        )
        assert beats >= 3 and gap < 2000
        assert page.evaluate("() => result.file.size") == 44 + sr * 600 * 4
    finally:
        done.set()
        thread.join()
