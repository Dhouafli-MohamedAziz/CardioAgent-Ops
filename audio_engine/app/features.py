"""Single-source-of-truth feature extraction shared by training and serving."""

import librosa
import numpy as np

from app.config import Settings


def extract_1d_features(window: np.ndarray, settings: Settings) -> np.ndarray:
    """Extract 1D summary statistics (MFCC, delta-MFCC, ZCR, RMS) for tabular models."""
    y = window.astype(np.float32, copy=False)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=settings.target_sample_rate,
        n_mfcc=settings.n_mfcc,
        n_fft=settings.n_fft,
        hop_length=settings.hop_length,
    )
    delta_mfcc = librosa.feature.delta(mfcc)
    zcr = librosa.feature.zero_crossing_rate(
        y=y,
        frame_length=settings.n_fft,
        hop_length=settings.hop_length,
    )
    rms = librosa.feature.rms(
        y=y,
        frame_length=settings.n_fft,
        hop_length=settings.hop_length,
    )

    feature_blocks = [
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta_mfcc, axis=1),
        np.std(delta_mfcc, axis=1),
        np.mean(zcr, axis=1),
        np.std(zcr, axis=1),
        np.mean(rms, axis=1),
        np.std(rms, axis=1),
    ]
    return np.concatenate(feature_blocks).astype(np.float32)


def extract_mel_spectrogram(window: np.ndarray, settings: Settings) -> np.ndarray:
    """Extract standardized log-Mel spectrogram of shape (1, n_mels, n_frames) for 2D/hybrid models."""
    y = window.astype(np.float32, copy=False)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=settings.target_sample_rate,
        n_fft=settings.n_fft,
        hop_length=settings.hop_length,
        n_mels=settings.n_mels,
        fmax=settings.target_sample_rate / 2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel))
    standardized = (log_mel - mean) / (std + 1e-6)
    return standardized[np.newaxis, :, :].astype(np.float32)


def extract_batch_1d_features(
    windows: list[np.ndarray], settings: Settings
) -> np.ndarray:
    """Stack 1D feature vectors for a list of windows into shape (N, D)."""
    if not windows:
        raise ValueError("windows must not be empty.")
    return np.stack([extract_1d_features(w, settings) for w in windows], axis=0)


def extract_batch_mel_spectrograms(
    windows: list[np.ndarray], settings: Settings
) -> np.ndarray:
    """Stack Mel spectrograms for a list of windows into shape (N, 1, n_mels, n_frames)."""
    if not windows:
        raise ValueError("windows must not be empty.")
    return np.stack([extract_mel_spectrogram(w, settings) for w in windows], axis=0)
