"""
Spike morphology feature extraction.

Extracts morphological features from a single detected spike waveform:
- Peak location and amplitude
- Rising and falling edge boundary points
- Aftergoing slow-wave component

USAGE:
    basic_features, advanced_features, is_valid, bad_reason = extract_spike_morphology(spike_signal)

INPUT:
    spike_signal: 1D numpy array of spike data, typically 2000 samples (4 seconds at 500 Hz)
                  Expected to be centered around the spike peak at the middle sample.

OUTPUT:
    basic_features: tuple (peak, left_point, right_point, slow_end, slow_max)
        - peak: index of spike peak
        - left_point: index of left boundary (rising edge start)
        - right_point: index of right boundary (falling edge end)
        - slow_end: index of slow wave end
        - slow_max: amplitude of slow wave

    advanced_features: tuple (rise_amp, decay_amp, slow_width, slow_amp,
                              rise_slope, decay_slope, average_amp, linelen)
        - rise_amp: amplitude from left point to peak
        - decay_amp: amplitude from peak to right point
        - slow_width: duration of slow wave in samples
        - slow_amp: amplitude of slow wave
        - rise_slope: slope of rising edge
        - decay_slope: slope of falling edge
        - average_amp: mean of rise and decay amplitude
        - linelen: line length from left point to slow wave end

    is_valid: boolean indicating if spike morphology was successfully extracted
    bad_reason: string describing why spike was rejected (None if valid)
"""

import numpy as np
from scipy import signal


def line_length(x):
    """
    Calculate line length of a signal (sum of absolute differences between consecutive points).

    Args:
        x: 1D array of signal values

    Returns:
        Line length value
    """
    return np.sum(np.absolute(np.ediff1d(x)))


def zero_crossing_around_mean(x):
    """
    Count zero crossings around the mean of a signal.

    Args:
        x: 1D array of signal values

    Returns:
        Number of zero crossings around mean
    """
    x_bar = np.mean(x)
    x_prime = x - x_bar
    return np.sum((x_prime[:-1] * x_prime[1:]) < 0)


def extract_spike_morphology(spike_signal):
    """
    Extract morphological features from a detected spike.

    Major assumption: the peak is closest to the spike detection point (center sample).

    Args:
        spike_signal: 1D numpy array of spike data (typically 2000 samples at 500 Hz)

    Returns:
        basic_features: tuple of (peak, left_point, right_point, slow_end, slow_max)
        advanced_features: tuple of (rise_amp, decay_amp, slow_width, slow_amp,
                                     rise_slope, decay_slope, average_amp, linelen)
        is_valid: boolean indicating successful feature extraction
        bad_reason: string describing rejection reason (None if valid)
    """

    # Validate input
    if len(spike_signal) == 0:
        return None, None, False, "Empty signal"

    if len(spike_signal) < 100:
        return None, None, False, "Signal too short"

    # Detrend the spike (make the mean = 0)
    spike_signal = spike_signal - np.mean(spike_signal)

    # Calculate center index (where we expect the peak)
    center_idx = len(spike_signal) // 2
    search_window = min(50, center_idx - 10)  # Adaptive search window

    # Find all local maxima and minima
    allmaxima = signal.argrelextrema(spike_signal, np.greater)[0]
    allminima = signal.argrelextrema(spike_signal, np.less)[0]

    # Find peaks near the center using standard deviation threshold
    stndev = np.std(spike_signal)
    search_start = max(0, center_idx - search_window)
    search_end = min(len(spike_signal), center_idx + search_window)

    # Find positive and negative peaks in search window
    peaks_pos = signal.find_peaks(
        spike_signal[search_start:search_end],
        height=stndev
    )[0]
    peaks_neg = signal.find_peaks(
        -1 * spike_signal[search_start:search_end],
        height=stndev
    )[0]

    # Adjust indices to full signal
    peaks_pos = peaks_pos + search_start
    peaks_neg = peaks_neg + search_start

    # Combine all candidate peaks
    combined_peaks = np.concatenate([peaks_pos, peaks_neg]).tolist()

    # Filter out false peaks using gradient check
    # Remove peaks that don't show proper rising and falling edges
    peaks_to_remove = []
    for peak_idx in combined_peaks:
        # Check bounds
        if peak_idx < 3 or peak_idx >= len(spike_signal) - 3:
            peaks_to_remove.append(peak_idx)
            continue

        # Check if this is a true local extremum
        if (spike_signal[peak_idx] > spike_signal[peak_idx - 3] and
            spike_signal[peak_idx] < spike_signal[peak_idx + 3]):
            peaks_to_remove.append(peak_idx)
        elif (spike_signal[peak_idx] < spike_signal[peak_idx - 3] and
              spike_signal[peak_idx] > spike_signal[peak_idx + 3]):
            peaks_to_remove.append(peak_idx)

    # Remove invalid peaks
    combined_peaks = [p for p in combined_peaks if p not in peaks_to_remove]

    # If no peaks found, return NaN features
    if not combined_peaks:
        peak = None
        left_point = None
        right_point = None
        slow_end = None
        slow_max = None

    else:
        # Select peak closest to center with largest amplitude
        if len(combined_peaks) > 1:
            peak_distances = np.abs(np.array(combined_peaks) - center_idx)
            peak_idx = np.argmin(peak_distances)
            peak = combined_peaks[peak_idx]
        else:
            peak = combined_peaks[0]

        # Determine if peak is positive or negative
        is_negative_peak = (spike_signal[peak + 3] > spike_signal[peak] and
                           spike_signal[peak - 3] > spike_signal[peak])
        is_positive_peak = (spike_signal[peak + 3] < spike_signal[peak] and
                           spike_signal[peak - 3] < spike_signal[peak])

        if not (is_negative_peak or is_positive_peak):
            # Peak doesn't meet criteria
            peak = None
            left_point = None
            right_point = None
            slow_end = None
            slow_max = None
        else:
            # Find left and right boundary points
            # Trim to nearest 3 extrema on each side
            if is_negative_peak:
                left_points_trim = allmaxima[allmaxima < peak][-3:] if np.any(allmaxima < peak) else np.array([])
                right_points_trim = allmaxima[allmaxima > peak][:3] if np.any(allmaxima > peak) else np.array([])
            else:  # positive peak
                left_points_trim = allminima[allminima < peak][-3:] if np.any(allminima < peak) else np.array([])
                right_points_trim = allminima[allminima > peak][:3] if np.any(allminima > peak) else np.array([])

            # Convert to lists for easier manipulation
            left_points_trim = left_points_trim.tolist() if len(left_points_trim) > 0 else []
            right_points_trim = right_points_trim.tolist() if len(right_points_trim) > 0 else []

            # Filter points based on amplitude threshold (50% of peak)
            left_points_trim2 = []
            right_points_trim2 = []

            for left in left_points_trim:
                if is_negative_peak:
                    if spike_signal[left] > 0.5 * spike_signal[peak]:
                        left_points_trim2.append(left)
                else:  # positive peak
                    if spike_signal[left] < 0.5 * spike_signal[peak]:
                        left_points_trim2.append(left)

            for right in right_points_trim:
                if is_negative_peak:
                    if spike_signal[right] > 0.5 * spike_signal[peak]:
                        right_points_trim2.append(right)
                else:  # positive peak
                    if spike_signal[right] < 0.5 * spike_signal[peak]:
                        right_points_trim2.append(right)

            # Backup: use original lists if filtered lists are empty
            if not left_points_trim2:
                left_points_trim2 = left_points_trim
            if not right_points_trim2:
                right_points_trim2 = right_points_trim

            # Convert to numpy arrays for distance calculations
            left_points_trim2 = np.array(left_points_trim2)
            right_points_trim2 = np.array(right_points_trim2)

            # Check if we have valid boundary points
            if len(left_points_trim2) == 0 or len(right_points_trim2) == 0:
                left_point = None
                right_point = None
                slow_end = None
                slow_max = None
            else:
                # Restrict search to points within 50 samples of peak (primary)
                # or 100 samples (backup) for wider spikes
                dist_from_peak_left = left_points_trim2 - peak
                dist_from_peak_right = right_points_trim2 - peak

                # Primary search: within 50 samples
                left_candidates = left_points_trim2[(dist_from_peak_left <= 0) &
                                                     (dist_from_peak_left >= -50)]
                right_candidates = right_points_trim2[(dist_from_peak_right >= 0) &
                                                       (dist_from_peak_right <= 50)]

                # Backup search: within 100 samples if primary fails
                if len(left_candidates) == 0:
                    left_candidates = left_points_trim2[(dist_from_peak_left <= 0) &
                                                         (dist_from_peak_left >= -100)]
                if len(right_candidates) == 0:
                    right_candidates = right_points_trim2[(dist_from_peak_right >= 0) &
                                                           (dist_from_peak_right <= 100)]

                # Final backup: use all available points
                if len(left_candidates) == 0:
                    left_candidates = left_points_trim2
                if len(right_candidates) == 0:
                    right_candidates = right_points_trim2

                # If still no candidates, set to None
                if len(left_candidates) == 0 or len(right_candidates) == 0:
                    left_point = None
                    right_point = None
                    slow_end = None
                    slow_max = None
                else:
                    # Select boundary points with maximum amplitude difference from peak
                    value_leftpoints = spike_signal[left_candidates]
                    value_rightpoints = spike_signal[right_candidates]

                    if is_negative_peak:
                        left_value_oi = np.argmax(value_leftpoints)
                        right_value_oi = np.argmax(value_rightpoints)
                    else:  # positive peak
                        left_value_oi = np.argmin(value_leftpoints)
                        right_value_oi = np.argmin(value_rightpoints)

                    left_point = left_candidates[left_value_oi]
                    right_point = right_candidates[right_value_oi]

                    # Find the aftergoing slow wave
                    counter = 0
                    slow_end = None

                    if is_positive_peak:
                        right_of_right_peaks = allmaxima[allmaxima > right_point]
                        right_of_right_troughs = allminima[allminima > right_point]
                    else:  # negative peak
                        right_of_right_peaks = allmaxima[allmaxima > right_point]
                        right_of_right_troughs = allminima[allminima > right_point]

                    # Ensure we have equal length arrays for iteration
                    min_len = min(len(right_of_right_peaks), len(right_of_right_troughs))
                    right_of_right_peaks = right_of_right_peaks[:min_len]
                    right_of_right_troughs = right_of_right_troughs[:min_len]

                    for peaks_idx, troughs_idx in zip(right_of_right_peaks, right_of_right_troughs):
                        # Check for zero crossings
                        if right_point < peaks_idx < len(spike_signal):
                            if zero_crossing_around_mean(spike_signal[right_point:peaks_idx]) >= 1:
                                counter += 1

                        # Look for slow wave end
                        if (counter >= 1) or (np.abs(spike_signal[right_point]) >= 100):
                            if is_positive_peak:
                                # Look for negative trough after positive spike
                                if troughs_idx < len(spike_signal):
                                    if ((spike_signal[troughs_idx] < 0 or
                                         spike_signal[troughs_idx] < spike_signal[right_point]) and
                                        (troughs_idx - right_point >= 50)):
                                        slow_end = troughs_idx
                                        break
                            else:  # negative peak
                                # Look for positive peak after negative spike
                                if peaks_idx < len(spike_signal):
                                    if ((spike_signal[peaks_idx] > 0 or
                                         spike_signal[peaks_idx] > spike_signal[right_point]) and
                                        (peaks_idx - right_point >= 50)):
                                        slow_end = peaks_idx
                                        break

                    # Calculate slow wave amplitude
                    if slow_end and slow_end < len(spike_signal):
                        slow_segment = spike_signal[right_point:slow_end]
                        if len(slow_segment) > 0:
                            slow_max_idx = np.argmax(slow_segment) + right_point
                            slow_min_idx = np.argmin(slow_segment) + right_point
                            slow_max = spike_signal[slow_max_idx] - spike_signal[slow_min_idx]
                        else:
                            slow_max = None
                    else:
                        slow_end = None
                        slow_max = None

    # Calculate advanced features based on what we found
    if peak is None or left_point is None or right_point is None:
        # No valid spike structure found
        rise_amp = None
        decay_amp = None
        slow_width = None
        slow_amp = None
        rise_slope = None
        decay_slope = None
        average_amp = None
        linelen = None
        is_valid = False
        bad_reason = "Bad main feature"

    elif slow_end is None:
        # Valid spike but no slow wave
        rise_amp = np.abs(spike_signal[peak] - spike_signal[left_point])
        decay_amp = np.abs(spike_signal[peak] - spike_signal[right_point])
        slow_width = None
        slow_amp = None
        rise_slope = (spike_signal[peak] - spike_signal[left_point]) / (peak - left_point)
        decay_slope = (spike_signal[right_point] - spike_signal[peak]) / (right_point - peak)
        average_amp = (rise_amp + decay_amp) / 2
        linelen = None
        is_valid = True
        bad_reason = "No slow wave determination"

    else:
        # Complete spike with slow wave
        rise_amp = np.abs(spike_signal[peak] - spike_signal[left_point])
        decay_amp = np.abs(spike_signal[peak] - spike_signal[right_point])
        slow_width = slow_end - right_point
        slow_amp = slow_max
        rise_slope = (spike_signal[peak] - spike_signal[left_point]) / (peak - left_point)
        decay_slope = (spike_signal[right_point] - spike_signal[peak]) / (right_point - peak)
        average_amp = (rise_amp + decay_amp) / 2
        linelen = line_length(spike_signal[left_point:slow_end])
        is_valid = True
        bad_reason = None

    basic_features = (peak, left_point, right_point, slow_end, slow_max)
    advanced_features = (rise_amp, decay_amp, slow_width, slow_amp,
                        rise_slope, decay_slope, average_amp, linelen)

    return basic_features, advanced_features, is_valid, bad_reason
