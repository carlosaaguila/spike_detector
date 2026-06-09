# spike_detector

Detection and morphology analysis of interictal spikes in intracranial EEG
(iEEG), built for studying spiking around low-frequency electrical stimulation.

The repository contains:

- A multi-channel **spike detector** (amplitude/duration thresholding with
  multi-channel agreement).
- A **spike morphology** feature extractor (amplitudes, slopes, slow-wave, line
  length).
- **Preprocessing** helpers (bandpass/notch filtering, bipolar montage, channel
  selection, artifact rejection).
- An **ieeg.org** download helper.
- Runnable **examples** that detect spikes around a stimulation epoch and label
  each spike by period (pre / during / post stimulation), with and without
  morphology extraction.

The detector parameters shipped in [`best_parameters.json`](best_parameters.json)
were optimized for low-frequency stimulation (LFS) recordings against expert
annotations.

> The example scripts are deployment templates. They take an ieeg.org dataset
> name plus a stimulation onset time and run the full pipeline. No patient data
> is included in this repository.

## Repository layout

```
spike_detector/
├── best_parameters.json          # optimized LFS detector parameters + validation metrics
├── requirements.txt
├── spike_detection/              # importable package
│   ├── detector.py               # spike_detector()
│   ├── morphology.py             # extract_spike_morphology()
│   ├── preprocessing.py          # filters, montage, channel selection, artifact rejection
│   └── ieeg_io.py                # get_ieeg_data() from ieeg.org
└── examples/
    ├── detect_spikes_by_period.py        # detect + label spikes by period
    └── detect_spikes_with_morphology.py  # detect + label + extract morphology
```

## Installation

```bash
git clone https://github.com/carlosaaguila/spike_detector.git
cd spike_detector
pip install -r requirements.txt
```

Python 3.8+ is recommended. The `ieeg` package is only required if you want to
download recordings from [ieeg.org](https://www.ieeg.org/); the detector and
morphology code work on any in-memory NumPy array.

## Optimized parameters

The values in `best_parameters.json`, tuned for low-frequency stimulation:

| parameter      | value | meaning                                            |
| -------------- | ----- | -------------------------------------------------- |
| `tmul`         | 23.0  | threshold multiplier (× median absolute amplitude) |
| `absthresh`    | 150.0 | absolute amplitude threshold                       |
| `sur_time`     | 50.0  | surrounding window (s) for the local threshold     |
| `too_high_abs` | 2000.0| artifact rejection ceiling                         |

Validation F1 against expert annotations: ~0.73 (pre), ~0.69 (during), ~0.74
(post).

## Quick start: detect spikes on your own data

The simplest entry point is the detector itself, which works on any
`(n_samples, n_channels)` array:

```python
import numpy as np
from spike_detection import spike_detector

# data: NumPy array of shape (samples, channels), already filtered
# fs:   sampling frequency in Hz
gdf = spike_detector(
    data=data,
    fs=fs,
    tmul=23.0,
    absthresh=150.0,
    sur_time=50.0,
    too_high_abs=2000.0,
)
# gdf rows are (peak_sample_index, channel_index, spike_sequence_id)
```

Extract morphology from a single spike waveform (centered ~4 s window at 500 Hz):

```python
from spike_detection import extract_spike_morphology

basic, advanced, is_valid, reason = extract_spike_morphology(spike_signal)
```

## Quick start: run the stimulation examples

The examples pull a 50-second window around a stimulation onset (−10 s to +40 s),
interpolate across the stimulation artifacts, build a bipolar montage, reject
bad channels, filter, detect spikes, and split detections into pre / during /
post periods.

1. Set your ieeg.org credentials. Put your password in a plain-text file and
   point the environment variables at it (these files are git-ignored):

   ```bash
   export IEEG_USERNAME="your_username"
   export IEEG_PASSWORD_FILE="/path/to/ieeg_password.txt"
   export SPIKE_OUTPUT_DIR="spike_output"
   ```

2. Edit the `STIM_TRIALS` list at the top of the example with your dataset(s)
   and stimulation onset time(s):

   ```python
   STIM_TRIALS = [
       {
           "trial_id": "example_trial_01",
           "ieeg_filename": "your_dataset_name",
           "first_stim_sec": 1234.5,
       },
   ]
   ```

3. Run:

   ```bash
   python examples/detect_spikes_by_period.py
   # or, with morphology features:
   python examples/detect_spikes_with_morphology.py
   ```

Each trial writes a `<trial_id>_spike_output.csv` (one row per detected spike,
with its time, period, channel, and—optionally—morphology features) and a
`<trial_id>_channels.csv`.

## Pipeline summary

```
ieeg.org window (-10s .. +40s)
        │
        ▼
interpolate stimulation artifacts (1 pulse/s, -0.01s..+0.05s gaps)
        │
        ▼
bipolar montage  →  artifact rejection  →  notch (60 Hz) + bandpass (1–70 Hz)
        │
        ▼
spike_detector()  →  label by period (pre / during / post)
        │
        ▼
[optional] extract_spike_morphology() per spike
```

## License

MIT
