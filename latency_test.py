#!/usr/bin/env python3
"""
Bluetooth headphone latency tester.

Setup: wear/hold headphones near a microphone, then run this script.
It plays a chirp through the selected output device and detects when
it arrives at the microphone, reporting the round-trip audio latency.
"""

import argparse
import sys
import time

import numpy as np
import sounddevice as sd
from scipy import signal


CHIRP_DURATION = 0.08   # seconds
RECORD_DURATION = 1.2   # seconds — enough headroom for high-latency devices
CHIRP_F0 = 1000         # Hz start frequency
CHIRP_F1 = 8000         # Hz end frequency
CANDIDATE_RATES = [48000, 44100, 32000, 16000, 22050]
INTER_TRIAL_PAUSE = 0.5  # seconds — lets BT buffer settle between shots
SNR_THRESHOLD = 5.0      # peak must be this many times above the 95th-pct noise floor


def negotiate_sample_rate(in_dev, out_dev) -> int:
    for rate in CANDIDATE_RATES:
        try:
            sd.check_input_settings(device=in_dev, samplerate=rate)
            sd.check_output_settings(device=out_dev, samplerate=rate)
            return rate
        except Exception:
            continue
    raise RuntimeError(
        f"No common sample rate found for devices {in_dev} and {out_dev}. "
        f"Tried: {CANDIDATE_RATES}"
    )


def list_devices():
    devices = sd.query_devices()
    print("\nAvailable audio devices:")
    print("-" * 60)
    for i, dev in enumerate(devices):
        direction = []
        if dev["max_input_channels"] > 0:
            direction.append("IN")
        if dev["max_output_channels"] > 0:
            direction.append("OUT")
        marker = " *" if i == sd.default.device[0] or i == sd.default.device[1] else ""
        print(f"  [{i:2d}] {'/'.join(direction):6s}  {dev['name']}{marker}")
    print()


def make_chirp(sample_rate: int) -> np.ndarray:
    t = np.linspace(0, CHIRP_DURATION, int(CHIRP_DURATION * sample_rate), endpoint=False)
    chirp = signal.chirp(t, f0=CHIRP_F0, f1=CHIRP_F1, t1=CHIRP_DURATION, method="linear").astype(np.float32)
    fade = int(0.005 * sample_rate)
    chirp[:fade] *= np.linspace(0, 1, fade)
    chirp[-fade:] *= np.linspace(1, 0, fade)
    return chirp


def measure_once(
    chirp: np.ndarray,
    sample_rate: int,
    out_dev,
    in_dev,
    volume: float,
    debug_path: str | None = None,
    trial_num: int = 0,
) -> float | None:
    n_record = int(RECORD_DURATION * sample_rate)
    playback = np.zeros(n_record, dtype=np.float32)
    playback[: len(chirp)] = chirp * volume

    recording = sd.playrec(
        playback.reshape(-1, 1),
        samplerate=sample_rate,
        channels=1,
        device=(in_dev, out_dev),
        dtype="float32",
    )
    sd.wait()
    recording = recording.flatten()

    if debug_path:
        np.save(f"{debug_path}_trial{trial_num}.npy", recording)

    corr = np.correlate(recording, chirp, mode="full")
    peak_idx = int(np.argmax(np.abs(corr)))
    lag_samples = peak_idx - (len(chirp) - 1)

    if lag_samples < 0:
        return None

    noise_floor = np.percentile(np.abs(corr), 95)
    if np.abs(corr[peak_idx]) < SNR_THRESHOLD * noise_floor:
        return None

    return (lag_samples / sample_rate) * 1000  # ms


def filter_outliers(values: np.ndarray) -> np.ndarray:
    if len(values) < 4:
        return values
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return values[(values >= lo) & (values <= hi)]


def run(args):
    sample_rate = negotiate_sample_rate(args.input, args.output)
    print(f"Using sample rate: {sample_rate} Hz")
    chirp = make_chirp(sample_rate)

    print(f"\nTesting latency — {args.trials} trial(s)")
    print("Make sure the microphone is close to the headphone speaker.")
    print("Press Ctrl-C to abort.\n")

    raw = []
    for i in range(args.trials):
        ms = measure_once(
            chirp, sample_rate, args.output, args.input, args.volume,
            debug_path=args.debug or None,
            trial_num=i + 1,
        )
        if ms is None:
            print(f"  Trial {i + 1}: no clear detection (mic too far, or volume too low?)")
        else:
            raw.append(ms)
            print(f"  Trial {i + 1}: {ms:.1f} ms")
        if i < args.trials - 1:
            time.sleep(INTER_TRIAL_PAUSE)

    if not raw:
        print("\nNo valid measurements. Try: move mic closer, increase --volume, or check device selection.")
        sys.exit(1)

    raw = np.array(raw)
    clean = filter_outliers(raw)
    dropped = len(raw) - len(clean)

    print(f"\n--- Results ({len(raw)}/{args.trials} detected, {dropped} outlier(s) removed) ---")
    data = clean if len(clean) > 0 else raw
    print(f"  Median: {np.median(data):.1f} ms")
    print(f"  Mean:   {data.mean():.1f} ms")
    print(f"  Min:    {data.min():.1f} ms")
    print(f"  Max:    {data.max():.1f} ms")
    if len(data) > 1:
        print(f"  Std:    {data.std():.1f} ms")
    if dropped:
        print(f"  (outliers removed: {[f'{v:.1f}' for v in raw if v not in clean]})")
    print()
    print("Note: result includes acoustic travel time (~0.3 ms per 10 cm distance).")
    if args.debug:
        print(f"Raw recordings saved to {args.debug}_trial<N>.npy — load with np.load()")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list audio devices and exit")
    parser.add_argument("--output", "-o", type=int, default=None, metavar="ID",
                        help="output device ID (default: system default)")
    parser.add_argument("--input", "-i", type=int, default=None, metavar="ID",
                        help="input device ID (default: system default)")
    parser.add_argument("--trials", "-n", type=int, default=5, metavar="N",
                        help="number of measurements to average (default: 5)")
    parser.add_argument("--volume", "-v", type=float, default=0.8, metavar="0-1",
                        help="playback volume 0.0-1.0 (default: 0.8)")
    parser.add_argument("--debug", metavar="PREFIX",
                        help="save raw mic recordings as <PREFIX>_trial<N>.npy for inspection")
    args = parser.parse_args()

    if args.list:
        list_devices()
        sys.exit(0)

    if args.output is None or args.input is None:
        list_devices()
        if args.output is None:
            args.output = int(input("Select OUTPUT device ID (headphones): "))
        if args.input is None:
            args.input = int(input("Select INPUT device ID (microphone): "))

    run(args)


if __name__ == "__main__":
    main()
