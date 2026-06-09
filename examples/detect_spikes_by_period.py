"""
Example: detect spikes around a stimulation epoch, separated by period.

This is a deployment template. It shows how to take a stimulation trial (an
ieeg.org dataset + a stimulation onset time), load a 50 second window around it,
preprocess the data, run the optimized spike detector, and label each detected
spike by period relative to stimulation:

    - pre:    -10s to 0s   (10 s before the first stimulation pulse)
    - during:   0s to 30s  (30 s of stimulation)
    - post:    30s to 40s  (10 s after the last stimulation pulse)

The detector parameters are the values optimized for low-frequency stimulation
(see ../best_parameters.json).

USAGE:
    1. Set your ieeg.org credentials (env vars IEEG_USERNAME and
       IEEG_PASSWORD_FILE, or edit the CONFIG block below).
    2. Fill in STIM_TRIALS with the dataset(s) and stimulation onset time(s) you
       want to analyze.
    3. Run:  python detect_spikes_by_period.py
"""

import json
import os
import sys
from os.path import join as ospj

import numpy as np
import pandas as pd

# Make the spike_detection package importable when running from examples/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from spike_detection import (
    automatic_bipolar_montage,
    detect_bad_channels_optimized,
    electrode_selection,
    get_ieeg_data,
    new_bandpass_filt,
    notch_filter,
    spike_detector,
)

# ----------------------------------------------------------------------------
# CONFIG - edit these for your environment
# ----------------------------------------------------------------------------

# ieeg.org credentials. The password file is a plain-text file containing your
# ieeg.org password (kept out of version control - see .gitignore).
IEEG_USERNAME = os.environ.get("IEEG_USERNAME", "your_username")
IEEG_PASSWORD_FILE = os.environ.get("IEEG_PASSWORD_FILE", "ieeg_password.txt")

# Where to write per-trial CSV outputs.
OUTPUT_DIR = os.environ.get("SPIKE_OUTPUT_DIR", "spike_output")

# Stimulation trials to analyze. Each entry is one stimulation epoch:
#   trial_id:       any label you want for the output files
#   ieeg_filename:  the dataset name on ieeg.org
#   first_stim_sec: time (in seconds) of the first stimulation pulse within the
#                   dataset
STIM_TRIALS = [
    # {
    #     "trial_id": "example_trial_01",
    #     "ieeg_filename": "your_dataset_name",
    #     "first_stim_sec": 1234.5,
    # },
]

# Time periods (seconds, relative to first stimulation at t=0)
TIME_PERIODS = {
    "pre": (-10.0, 0.0),
    "during": (0.0, 30.0),
    "post": (30.0, 40.0),
}

# Optimized low-frequency-stimulation detector parameters.
PARAMS_FILE = ospj(REPO_ROOT, "best_parameters.json")
with open(PARAMS_FILE, "r") as f:
    SPIKE_PARAMS = json.load(f)["parameters"]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def add_leading_zeros(chname):
    """Add a leading zero to single-digit channel numbers (e.g. AB1 -> AB01)."""
    import re
    m = re.match(r"^([A-Za-z_]+)(\d+)$", chname)
    if m:
        prefix, num = m.groups()
        return f"{prefix}{int(num):02d}"
    return chname


def create_interpolated_data(data, fs):
    """
    Linearly interpolate across the stimulation artifact windows.

    Each pulse (sham or real) is assumed to occur once per second. A short gap
    from -0.01s to +0.05s around every pulse is replaced with a straight line so
    the stimulation artifact does not trigger the detector.

    Layout (relative to first real pulse at t=0):
        - pre:    -10s..-1s  (10 sham pulses)
        - during:   0s..29s  (30 real pulses)
        - post:    30s..39s  (10 sham pulses)
    """
    gap_start_offset = -0.01  # seconds before pulse
    gap_end_offset = 0.05     # seconds after pulse

    interpolated_data = data.copy()
    gap_ranges = []

    # The window starts 10s before the first pulse (t=-10s -> sample 0)
    pre_stim_duration = 10.0

    stim_times = []
    stim_times.extend([-10 + i for i in range(10)])   # pre-stim sham pulses
    stim_times.extend([i for i in range(30)])         # during-stim real pulses
    stim_times.extend([30 + i for i in range(10)])    # post-stim sham pulses

    for stim_time in stim_times:
        gap_start = int((stim_time + pre_stim_duration + gap_start_offset) * fs)
        gap_end = int((stim_time + pre_stim_duration + gap_end_offset) * fs)

        gap_start = max(0, gap_start)
        gap_end = min(data.shape[0], gap_end)

        if gap_end <= gap_start:
            continue

        gap_ranges.append((gap_start, gap_end))

        for ch in range(data.shape[1]):
            if gap_start > 0 and gap_end < data.shape[0]:
                y0 = data[gap_start - 1, ch]
                y1 = data[gap_end, ch]
                interpolated = np.linspace(y0, y1, gap_end - gap_start + 2)[1:-1]
                interpolated_data[gap_start:gap_end, ch] = interpolated

    return interpolated_data, gap_ranges


def load_50s_window(ieeg_filename, first_stim_sec):
    """
    Load a 50 second window: 10 s before to 40 s after the first stimulation.

    Returns (data DataFrame, fs, channel_names) or (None, None, None) on failure.
    """
    start_time_usec = int((first_stim_sec - 10.0) * 1e6)
    stop_time_usec = int((first_stim_sec + 40.0) * 1e6)

    try:
        ieeg_data, fs = get_ieeg_data(
            IEEG_USERNAME,
            IEEG_PASSWORD_FILE,
            ieeg_filename,
            start_time_usec,
            stop_time_usec,
            all_channels=True,
        )
    except Exception as e:
        print(f"    Failed to load {ieeg_filename}: {e}")
        return None, None, None

    if ieeg_data is None or ieeg_data.empty:
        return None, None, None

    return ieeg_data, fs, list(ieeg_data.columns)


def process_trial(trial):
    """
    Run the full pipeline for one stimulation trial.

    Returns (spike_df, channel_df) or (None, None).
    """
    trial_id = trial["trial_id"]
    print(f"\n  Processing trial: {trial_id}")

    ieeg_data, fs, channel_names = load_50s_window(
        trial["ieeg_filename"], trial["first_stim_sec"]
    )

    if ieeg_data is None:
        print("    Failed to load data")
        return None, None

    print(f"    Loaded data: {ieeg_data.shape[0]} samples x {ieeg_data.shape[1]} channels, fs={fs}Hz")

    # Drop EKG/scalp/utility channels, then standardize channel names
    data_array = ieeg_data.values
    ch_selection_mask = electrode_selection(np.array(channel_names))
    data_array = data_array[:, ch_selection_mask]
    channel_names = [ch for i, ch in enumerate(channel_names) if ch_selection_mask[i]]
    channel_names = [add_leading_zeros(ch) for ch in channel_names]

    if len(channel_names) == 0:
        print("    No valid channels after filtering")
        return None, None

    print(f"    Channels after filtering: {len(channel_names)}")

    # Interpolate across stimulation artifacts
    print("    Applying interpolation...")
    interpolated_data, _ = create_interpolated_data(data_array, fs)

    # Bipolar montage
    print("    Creating bipolar montage...")
    try:
        BP_data, BP_channel_names = automatic_bipolar_montage(interpolated_data, channel_names)
    except Exception as e:
        print(f"    Failed to create bipolar montage: {e}")
        return None, None

    if len(BP_channel_names) == 0:
        print("    No bipolar channels created")
        return None, None

    print(f"    Bipolar channels: {len(BP_channel_names)}")

    # Artifact rejection
    print("    Running artifact rejection...")
    good_channel_indices, _ = detect_bad_channels_optimized(BP_data, fs)

    if len(good_channel_indices) == 0:
        print("    All channels rejected as artifacts")
        return None, None

    BP_data = BP_data[:, good_channel_indices]
    BP_channel_names = [BP_channel_names[i] for i in good_channel_indices]

    # Re-apply electrode selection to bipolar names
    chs_tokeep = electrode_selection(np.array(BP_channel_names))
    BP_data = BP_data[:, chs_tokeep]
    BP_channel_names = [ch for i, ch in enumerate(BP_channel_names) if chs_tokeep[i]]

    if len(BP_channel_names) == 0:
        print("    No channels after final filtering")
        return None, None

    print(f"    Final channels: {len(BP_channel_names)}")

    # Filtering
    print("    Applying filters...")
    filtered_data = notch_filter(BP_data, 60, fs)
    filtered_data = new_bandpass_filt(filtered_data, 1, 70, fs, order=4)

    # Spike detection
    print("    Running spike detector...")
    spike_output = spike_detector(
        data=filtered_data,
        fs=fs,
        electrode_labels=np.array(BP_channel_names),
        **SPIKE_PARAMS,
    )

    if len(spike_output) == 0:
        print("    No spikes detected")
        return None, None

    print(f"    Detected {len(spike_output)} spikes")

    spike_df = pd.DataFrame(spike_output.astype(int), columns=["peak_idx", "channel_idx", "spike_seq"])

    # Time vector relative to stimulation at t=0
    time_vector = np.arange(filtered_data.shape[0]) / fs - 10.0
    spike_df["time"] = spike_df["peak_idx"].apply(
        lambda idx: time_vector[idx] if idx < len(time_vector) else np.nan
    )

    def categorize_period(time):
        if pd.isna(time):
            return "unknown"
        for period_name, (start, end) in TIME_PERIODS.items():
            if start <= time < end:
                return period_name
        return "unknown"

    spike_df["period"] = spike_df["time"].apply(categorize_period)
    spike_df["channel_label"] = spike_df["channel_idx"].apply(lambda idx: BP_channel_names[idx])
    spike_df["trial_id"] = trial_id
    spike_df = spike_df[spike_df["period"] != "unknown"]
    spike_df = spike_df[["peak_idx", "channel_idx", "spike_seq", "time", "period", "channel_label", "trial_id"]]

    print("    Spikes by period:")
    for period in ["pre", "during", "post"]:
        print(f"      {period}: {len(spike_df[spike_df['period'] == period])}")

    channel_rows = []
    for period in ["pre", "during", "post"]:
        for ch in BP_channel_names:
            channel_rows.append({"trial_id": trial_id, "recording_ch": ch, "period": period})
    channel_df = pd.DataFrame(channel_rows)[["trial_id", "recording_ch", "period"]]

    return spike_df, channel_df


def main():
    print("=" * 80)
    print("SPIKE DETECTION BY PERIOD")
    print("=" * 80)

    if not STIM_TRIALS:
        print(
            "\nNo stimulation trials configured. Edit STIM_TRIALS at the top of "
            "this file with your ieeg.org dataset name(s) and stimulation onset "
            "time(s), then re-run."
        )
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Detector parameters: {SPIKE_PARAMS}")

    for trial in STIM_TRIALS:
        try:
            spike_df, channel_df = process_trial(trial)
        except Exception as e:
            import traceback
            print(f"    Error processing {trial.get('trial_id')}: {e}")
            traceback.print_exc()
            continue

        if spike_df is not None:
            out = ospj(OUTPUT_DIR, f"{trial['trial_id']}_spike_output.csv")
            spike_df.to_csv(out, index=False)
            print(f"  Saved {len(spike_df)} spikes to {out}")
        if channel_df is not None:
            out = ospj(OUTPUT_DIR, f"{trial['trial_id']}_channels.csv")
            channel_df.to_csv(out, index=False)

    print("\n" + "=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
