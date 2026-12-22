"""High-pass filtering and sliding-window vibration feature extraction."""

from dataclasses import dataclass
from typing import Dict
import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass
class VibrationFeatures:
    timestamp: float
    peak: float
    rms: float
    peak_to_peak: float
    crest_factor: float


def highpass_filter(
    signal: np.ndarray,
    sample_rate_hz: float,
    cutoff_hz: float = 1.5,
    order: int = 2,
) -> np.ndarray:
    """Apply zero-phase Butterworth high-pass filter to 1D vertical acceleration."""
    if len(signal) < max(12, order * 4):
        return signal - np.mean(signal)
    nyq = 0.5 * sample_rate_hz
    norm_cutoff = min(max(cutoff_hz / nyq, 1e-4), 0.99)
    sos = butter(order, norm_cutoff, btype="highpass", output="sos")
    return sosfiltfilt(sos, signal)


def extract_window_features(window: np.ndarray, timestamp: float) -> VibrationFeatures:
    """Compute peak, RMS, peak-to-peak, and crest factor over a 1D window."""
    if len(window) == 0:
        return VibrationFeatures(timestamp, 0.0, 0.0, 0.0, 0.0)
    peak = float(np.max(np.abs(window)))
    rms = float(np.sqrt(np.mean(window ** 2)))
    p2p = float(np.max(window) - np.min(window))
    crest = float(peak / rms) if rms > 1e-9 else 0.0
    return VibrationFeatures(
        timestamp=timestamp,
        peak=peak,
        rms=rms,
        peak_to_peak=p2p,
        crest_factor=crest,
    )


def features_to_dict(f: VibrationFeatures) -> Dict[str, float]:
    return {
        "timestamp": f.timestamp,
        "peak": f.peak,
        "rms": f.rms,
        "peak_to_peak": f.peak_to_peak,
        "crest_factor": f.crest_factor,
    }
