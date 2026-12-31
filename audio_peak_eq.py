"""Multiband equalizer. Frequencies in Hz, gains in dB."""

import argparse
import os
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import sosfilt


def coefficients(kind, hz, gain, q, rate):
    """Robert Bristow-Johnson, Audio EQ Cookbook. Shelf slope S = 1."""
    if not (0 < hz < rate / 2 and -24 <= gain <= 24 and 0.1 <= q <= 20):
        raise ValueError(f"require 0 < Hz < {rate / 2}, ±24 dB and Q 0.1–20")
    w = 2 * np.pi * hz / rate
    c, s = np.cos(w), np.sin(w)
    a = 10 ** (gain / 40)
    alpha = s / (2 * q)
    den = [1 + alpha, -2 * c, 1 - alpha]
    if kind == "peak":
        num = [1 + alpha * a, -2 * c, 1 - alpha * a]
        den = [1 + alpha / a, -2 * c, 1 - alpha / a]
    elif kind in ("lowpass", "highpass"):
        sign = 1 if kind == "highpass" else -1
        k = (1 + sign * c) / 2
        num = [k, -2 * sign * k, k]
    elif kind in ("lowshelf", "highshelf"):
        sign = 1 if kind == "highshelf" else -1
        p, m = a + 1, a - 1
        beta = np.sqrt(2 * a) * s
        top = p + sign * m * c
        bottom = p - sign * m * c
        num = a * np.array([top + beta, -2 * (c * p + sign * m), top - beta])
        den = [bottom + beta, 2 * (sign * m - c * p), bottom - beta]
    else:
        raise ValueError(f"unknown filter {kind}")
    return np.r_[num, den] / den[0]


def process(samples, rate, bands, match=False):
    """Return dry/wet arrays, sharing any necessary safety attenuation."""
    dry = np.asarray(samples, dtype=float)
    if not dry.size or not np.isfinite(dry).all():
        raise ValueError("expected nonempty finite audio")
    sections = [coefficients(*band, rate) for band in bands]
    wet = sosfilt(sections, dry, axis=0) if sections else dry.copy()
    if not np.isfinite(wet).all():
        raise ValueError("unstable filter output")
    if match:
        power = np.sum(wet**2)
        if power:
            wet *= np.sqrt(np.sum(dry**2) / power)
    scale = max(1, np.max(abs(dry)) / 0.99, np.max(abs(wet)) / 0.99)
    return dry / scale, wet / scale


def parse_band(value):
    kind, *args = value.split(":")
    hz, gain, q = (float(x) for x in args)
    return kind, hz, gain, q


def save_outputs(outputs, rate):
    """Stage both WAVs before replacing any destination, on its own filesystem."""
    staged = []
    try:
        for target, data in outputs:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                staged.append((Path(temp.name), target))
                sf.write(temp, data, rate, format="WAV", subtype="PCM_16")
        for temp_path, target in staged:
            os.replace(temp_path, target)
    finally:
        for temp_path, _ in staged:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("output_file", type=Path)
    parser.add_argument(
        "--band",
        action="append",
        type=parse_band,
        help="repeat TYPE:HZ:DB:Q (replaces legacy peak)",
    )
    parser.add_argument("--peak_freq", type=float, default=200)
    parser.add_argument("--q_factor", type=float, default=1)
    parser.add_argument("--gain_dB", type=float, default=4)
    parser.add_argument(
        "--match", action="store_true", help="match RMS like the browser"
    )
    parser.add_argument(
        "--before", type=Path, help="also save matched dry reference (implies --match)"
    )
    args = parser.parse_args()
    paths = [args.input_file, args.output_file] + ([args.before] if args.before else [])
    try:
        for p in paths:
            if p.is_symlink():
                p.resolve(strict=True)
        if any(
            a.resolve() == b.resolve()
            or (a.exists() and b.exists() and os.path.samefile(a, b))
            for a, b in combinations(paths, 2)
        ):
            parser.error("choose distinct input and output files")
    except (OSError, RuntimeError) as error:
        parser.error(f"invalid input or output path: {error}")
    bands = args.band or [("peak", args.peak_freq, args.gain_dB, args.q_factor)]
    try:
        samples, rate = sf.read(args.input_file, always_2d=True)
        dry, wet = process(samples, rate, bands, args.match or args.before)
        outputs = [(args.output_file, wet)]
        if args.before:
            outputs.append((args.before, dry))
        save_outputs(outputs, rate)
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
