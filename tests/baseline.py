"""Run the original CLI on synthetic PCM16 probes, from the repo root."""

import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

freqs = [100, 500, 1000, 5000]
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    script = root / "original.py"
    script.write_bytes(
        subprocess.check_output(["git", "show", "1e94d9d:audio_peak_eq.py"])
    )
    legacy = runpy.run_path(str(script))
    impulse = np.zeros(44100)
    impulse[0] = 1
    sos = legacy["create_peak_filter"](1000, 44100, 2)
    response = np.fft.rfft(legacy["apply_filter"](impulse, sos))
    print("Raw filter (dB)", (20 * np.log10(abs(response[freqs]))).round(2))
    for rate, stereo, level, gain in [
        (44100, False, 0.05, 6),
        (44100, False, 0.05, -6),
        (44100, False, 0.005, 6),
        (22050, False, 0.05, 6),
        (44100, True, 0.05, 6),
    ]:
        t = np.arange(rate * 2) / rate
        x = level * sum(np.sin(2 * np.pi * f * t) for f in freqs)
        if stereo:
            x = np.column_stack([x, x * 0])
        sf.write(root / "in.wav", x, rate)
        subprocess.run(
            [
                sys.executable,
                script,
                "in.wav",
                "out.wav",
                "--peak_freq",
                "1000",
                "--q_factor",
                "2",
                "--gain_dB",
                str(gain),
            ],
            cwd=root,
            stdout=subprocess.DEVNULL,
            check=True,
        )

        def bins(name, rate=rate):
            data, sr = sf.read(root / name, always_2d=True)
            assert sr == rate
            return np.abs(np.fft.rfft(data[-rate:], axis=0)[freqs])

        print(
            rate,
            level,
            gain,
            "peak",
            abs(sf.read(root / "out.wav", dtype="int16")[0]).max(),
        )
        print((20 * np.log10(bins("out.wav") / bins("in.wav")[:, 0:1])).T.round(2))
