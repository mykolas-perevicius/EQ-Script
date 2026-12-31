# EQ Lab

Open `docs/index.html` with the other six files alongside it, or run
`python -m http.server 8765 --bind 127.0.0.1 --directory docs` and visit
http://127.0.0.1:8765/. No build, remote fonts, telemetry, or uploads.
The two WAVs with unconfirmed provenance were removed in an ordinary commit.
The demo synthesizes drums from sine waves and seeded noise.

Press Play, open or drop a file, or choose the 440 Hz tone. The demo starts
paused with **Warmer**. Reset gives three flat peaks. Add up to six bands.
Tab to a point, then use left/right for frequency and up/down for gain.
Shift multiplies the step by ten. The fields also work with a keyboard.
Pass filters move horizontally. The line shows the combined filter response
(±12 dB display, logarithmic Hz), before level matching. The bars show
playback spectrum. A/B keeps the playhead moving. Save WAV always exports B.

Use mono or stereo PCM WAV for native-rate comparisons. The browser reads
the WAV format chunk before decoding. Other browser-decodable formats are
converted to 48 kHz. Playback uses the device rate. During edits a Web Audio
IIR preview uses the previous level while a worker renders at the file rate.
Wait for **RMS matched** for exact A/B and export. The entire clip must fit
in memory. A single sustained sine may sound unchanged after matching.

## Listening tools

- **Ear game** plays two seconds of generated percussion. Compare A and B,
  then choose the hidden peak frequency. The gain sign is shown. After
  three and six correct answers, the choices increase from 3 to 5 to 9
  while the boost or cut drops from 10 to 7 to 4 dB. Only the two score
  counters persist in local storage, when available.
- **Match** compares the unfiltered source to a local reference. It samples
  up to sixteen 100 ms windows per channel, measures energy in up to six
  frequency ranges and subtracts the overall level difference. Peaks are
  limited to ±8 dB before applying strength (65% initially). A spread over
  19 dB or fewer than three bands above −25 dB relative energy triggers a
  warning. These are approximate starting points. Apply replaces the EQ.
- **Mic** asks for access only on tap. A silent output keeps the analyser active.
  No mic samples enter a recording, download or network request. Tap again
  to stop. Leaving the page or starting the game releases the microphone.
  Requires a secure context such as HTTPS or localhost.
- **Undo** (Ctrl/Cmd+Z) keeps up to 60 EQ edits per session. A drag counts
  once. Pinch inside the graph to change Q on a peak or pass filter.
  Pinch elsewhere for page zoom. **Link** encodes only filter settings in
  the URL fragment. The recipient needs access to the same page.
- Playback starts with a tap. On supporting iPhones the page requests the
  playback audio session. Check Silent Mode and volume if nothing plays.
  Save WAV opens the native share sheet on devices supporting file
  sharing. Choose Save to Files. Other browsers download the WAV.

## Blind test

Seek to a passage and open **Blind test**. The test uses up to eight seconds
starting at the playhead, backing up near the end to fill the loop. Playback
waits for a tap on A, B or X. Listen to all three before choosing X is A or
X is B. Each of ten trials independently randomizes the order of the original
and EQ and the identity of X. Scores appear only after the last guess.

Both versions come from the same frames of the source and the finished
render. Both get 15 ms tapered loop edges, equal RMS across all channels and
a shared 0.95 peak ceiling. This controls level, though two spectra at equal
RMS can still sound different in loudness. Both loops run on the same clock.
Even switching to the same sound fades down for 18 ms, holds silence for
8 ms and fades up for 18 ms. There is no live meter, visible answer key,
persistent trial record or interim feedback. Closing the test, leaving the
tab or changing the EQ discards the session. This is a listening test, not
protection against someone instrumenting their own browser.

For k correct answers, the result is the exact probability of k or more
successes in ten independent fair guesses, the sum of C(10,i) for i from
k through 10 divided by 1,024. For example, 8/10 gives 56/1,024 (5.46875%).
This assumes one fixed session. Repeating until a good result changes the
odds.

## EQ files

**Export EQ** saves the audible curve at the current sample rate. Equalizer
APO and AutoEq's ParametricEQ.txt use the same numbered text syntax.
The supported subset is a Preamp line followed by one to six enabled PK,
LSC, HSC, LPQ or HPQ filters in order. Shelves use Q 0.7071 (slope 1).
The plain list is CSV with a preamp row and named columns. For example,

```csv
preamp_db,-4.1
type,frequency_hz,gain_db,q
peak,1200,4,1
```

The preamp attenuates the greater of the measured unscaled file peak and
the maximum combined sine gain on a 65,537-point frequency sweep, with a
0.1 dB margin rounded toward more attenuation. A more conservative imported
preamp is retained for that curve. Arbitrary transients in a different file,
resampling and intersample peaks can still overload. Check levels when
changing material. The plotted response is before the constant preamp.

**Import EQ** validates the entire file before replacing the curve. It
accepts these two text layouts and CSV up to 16 KiB, with the editor's
frequency, gain and Q limits. Unsupported commands and GraphicEQ tables
are rejected. Browser playback keeps its own RMS matching and peak protection.
Undo restores the previous curve.

## Python

Install with `python -m pip install -r requirements.txt`. Use a local
file supported by SoundFile. The output is PCM16 WAV at the input rate.
All three paths must be distinct, including hard links and symlink aliases. Outputs are staged
in their destination directories before replacement. Each rename is atomic
individually. Two files cannot be replaced as a single transaction.

```sh
python audio_peak_eq.py my-recording.wav adjusted.wav --peak_freq 1000 --q_factor 2 --gain_dB -6

# Same settings as Phone speaker, with both sides saved
python audio_peak_eq.py my-recording.wav phone.wav --before original.wav \
  --band highpass:400:0:0.71 --band peak:1500:4:1 --band lowpass:3400:0:0.71
```

Each `--band TYPE:HZ:DB:Q` adds a stage in order. Without bands the
original flags default to a 200 Hz peak, +4 dB, Q 1. Frequencies must be
positive and below half the file rate. The CLI accepts ±24 dB and Q 0.1–20.
The page uses 20 Hz to the lesser of 20 kHz and 49% of the rate, and ±12 dB.
The five biquads follow Robert Bristow-Johnson's
[Audio EQ Cookbook](https://www.w3.org/TR/audio-eq-cookbook/).
`peak` takes gain and Q. `lowshelf` and `highshelf` use gain and fixed
slope S=1 (Q ignored). `highpass` and `lowpass` take Q (gain ignored).
Each channel starts with separate zero state. Output length is unchanged.

By default Python only attenuates when needed. Use `--match` for the page's
behavior or `--before PATH` to also save the matched reference. Matching
uses one whole-file RMS ratio across all channels, followed by the same
attenuation on both sides if either exceeds 0.99 sample peak before PCM
quantization. Silence remains silent. RMS approximates loudness. It cannot
guarantee equal perceived loudness or protect against intersample peaks.

## Measurements

From the repository root, `python tests/baseline.py` runs the original
script at 1e94d9d (requires that Git history, Python 3.12 and pydub).
The first row measures its filter alone via a one-second impulse at 44.1 kHz.
The rest measure end-to-end gain in dB relative to the driven input channel.
Four simultaneous equal-amplitude sines, two seconds of PCM16, FFT of the
last second, 1 kHz requested, Q 2. Amplitude is 0.05 per tone unless marked.

| Original | 100 Hz | 500 Hz | 1 kHz | 5 kHz |
|---|---:|---:|---:|---:|
| Filter alone | -25.93 | -9.99 | 0.00 | -20.05 |
| 44.1 kHz +6 | -2.73 | 13.21 | 23.20 | 3.15 |
| 44.1 kHz −6 | -2.73 | 13.21 | 23.20 | 3.15 |
| 44.1 kHz +6, amplitude 0.005 | 17.27 | 33.21 | 43.20 | 23.15 |
| 22.05 kHz +6 | 3.16 | 22.84 | 12.80 | -4.76 |
| 44.1 kHz +6 left only → L | -2.69 | 11.75 | 19.31 | 16.25 |
| Same → R | -2.78 | 11.67 | 19.25 | 16.73 |

1. SciPy iirpeak is a band-pass. It suppresses distant frequencies.
2. Designing at 44.1 kHz for a 22.05 kHz file halves the center to 500 Hz.
3. Filtering interleaved samples sends left into the silent right channel.
4. Dividing by peak cancels the global gain and the 20 dB input difference.
   All five files reached 32767. This forces full peak for nonzero signals,
   not constant loudness. Digital silence is an exception.

Corrected measurements at 22.05 kHz, matching off, left only, right output
exactly zero. Pass filters use Q = 1/√2. Shelves use S=1.

| Filter | 100 Hz | 500 Hz | 1 kHz | 5 kHz |
|---|---:|---:|---:|---:|
| Peak +6 | 0.02 | 0.62 | 6.00 | 0.05 |
| Peak −6 | -0.02 | -0.62 | -6.00 | -0.05 |
| Peak 0 | 0 | 0 | 0 | 0 |
| Low shelf +6 | 6.00 | 5.63 | 3.00 | 0.00 |
| High shelf +6 | 0.00 | 0.37 | 3.00 | 6.00 |
| Low pass | 0.00 | -0.26 | -3.01 | -31.19 |
| High pass | -40.12 | -12.39 | -3.01 | 0.00 |

## Reproduce checks

```sh
python -m unittest discover -s tests
python -m pip install playwright psutil
python -m playwright install chromium firefox webkit
for engine in chromium firefox webkit; do
  ENGINE=$engine python tests/browser.py || exit 1
done
```

The Actions matrix runs these checks in touch-enabled Chromium, Firefox
and WebKit at 402×874 with a virtual audio output. The browser goes offline
after local loading. It exercises
playback controls, keyboard and pointer edits, presets, import and download
at 402×874. It compares every PCM16 sample against the matched CLI for
seeded stereo at 22.05 and 48 kHz and mono at 44.1 kHz, with all five filter
types in a six-stage chain. Tolerance is **one PCM16 step** (1/32768
full scale, allowing for rounding), with RMS within 0.01 dB of the saved
reference on these probes. This comparison covers rendered files, excluding
hardware resampling and the transient live preview.


Tests use generated audio, a synthetic microphone stream, touch taps,
a simulated two-pointer pinch and a stand-in share sheet. Linux WebKit
does not reproduce iOS audio routing, system permissions or the Files app.

The ABX test harness supplies known choices in a separate tab and inspects
the audio schedules, levels, hidden state and binomial score. The file tests
independently parse the actual downloads with Python, evaluate the cascade
with SciPy and compare the response before preamp on 4,096 logarithmically
spaced frequencies (0.1 dB tolerance). They also check the preamp, reimport
the files and try malformed inputs.

The long-file check generates ten minutes of stereo PCM16 at 44.1 kHz.
It times file selection through a ready-to-save WAV with Warmer, samples
summed child process RSS every 50 ms and checks a UI timer during rendering.
RSS includes Playwright and browser subprocesses, and may count shared
pages more than once. The worker preserves filter state across 32,768-frame
blocks and reuses input memory for large tracks. Decoding and playback
still use full buffers. Memory-constrained phones may need shorter clips.
