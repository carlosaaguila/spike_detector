"""
spike_detection
===============

Tools for detecting interictal spikes in intracranial EEG (iEEG) and extracting
their morphology, with helpers for downloading and preprocessing recordings.

Modules:
    detector       - multi-channel amplitude/duration spike detector
    morphology     - per-spike morphology feature extraction
    preprocessing  - filtering, montaging, channel selection, artifact rejection
    ieeg_io        - download recordings from ieeg.org
"""

from .detector import spike_detector
from .morphology import extract_spike_morphology
from .preprocessing import (
    automatic_bipolar_montage,
    detect_bad_channels_optimized,
    electrode_selection,
    new_bandpass_filt,
    notch_filter,
)
from .ieeg_io import get_ieeg_data

__all__ = [
    "spike_detector",
    "extract_spike_morphology",
    "automatic_bipolar_montage",
    "detect_bad_channels_optimized",
    "electrode_selection",
    "new_bandpass_filt",
    "notch_filter",
    "get_ieeg_data",
]
