"""Offline unit tests for audio-engine preprocessing and feature extraction."""

import io
import math
import struct
import wave

import numpy as np
import pytest

from app.config import Settings
from app.errors import AudioEngineError
from app.features import (
    extract_1d_features,
    extract_batch_1d_features,
    extract_batch_mel_spectrograms,
    extract_mel_spectrogram,
)
from app.preprocessing import (
    normalize_waveform,
    preprocess_wav_bytes,
    resample_audio,
    slice_windows,
)


def make_synthetic_wav(
    duration_s: float = 4.0,
    sample_rate: int = 4000,
    channels: int = 1,
    amplitude: float = 0.4,
    freq_hz: float = 75.0,
) -> bytes:
    """Generate a synthetic 16-bit PCM WAV byte payload using numpy."""
    n_frames = int(duration_s * sample_rate)
    t = np.arange(n_frames, dtype=np.float64) / sample_rate
    signal = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    if channels == 2:
        pcm = np.repeat(pcm[:, np.newaxis], 2, axis=1).reshape(-1)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_preprocess_resamples_stereo_and_slices_windows() -> None:
    settings = Settings()
    wav_bytes = make_synthetic_wav(duration_s=4.0, sample_rate=4000, channels=2)
    result = preprocess_wav_bytes(wav_bytes, settings)

    assert pytest.approx(result.duration_s, rel=1e-3) == 4.0
    # 4.0s with 2.0s window and 1.0s hop -> 3 windows: [0-2], [1-3], [2-4]
    assert len(result.windows) == 3
    for win in result.windows:
        assert win.shape == (4000,)  # 2.0s * 2000 Hz
        assert win.dtype == np.float32
        assert np.max(np.abs(win)) <= 1.0 + 1e-5
    assert result.signal_quality.is_silent is False
    assert len(result.sha256_hash) == 64


def test_preprocess_rejects_empty_and_invalid_wav() -> None:
    settings = Settings()
    with pytest.raises(AudioEngineError) as exc_empty:
        preprocess_wav_bytes(b"", settings)
    assert exc_empty.value.code == "EMPTY_FILE"

    with pytest.raises(AudioEngineError) as exc_fmt:
        preprocess_wav_bytes(b"NOT_RIFF_DATA", settings)
    assert exc_fmt.value.code == "INVALID_AUDIO_FORMAT"


def test_preprocess_rejects_short_silent_and_clipped_signals() -> None:
    settings = Settings()

    short_wav = make_synthetic_wav(duration_s=1.0, sample_rate=2000)
    with pytest.raises(AudioEngineError) as exc_short:
        preprocess_wav_bytes(short_wav, settings)
    assert exc_short.value.code == "AUDIO_TOO_SHORT"

    silent_wav = make_synthetic_wav(duration_s=3.0, sample_rate=2000, amplitude=0.0005)
    with pytest.raises(AudioEngineError) as exc_silent:
        preprocess_wav_bytes(silent_wav, settings)
    assert exc_silent.value.code == "SIGNAL_DEGRADED"

    clipped_wav = make_synthetic_wav(duration_s=3.0, sample_rate=2000, amplitude=1.5)
    with pytest.raises(AudioEngineError) as exc_clip:
        preprocess_wav_bytes(clipped_wav, settings)
    assert exc_clip.value.code == "SIGNAL_DEGRADED"


def test_resample_and_normalize_determinism() -> None:
    t = np.linspace(0, 1.0, 4000, endpoint=False, dtype=np.float32)
    wave_4k = 0.5 * np.sin(2.0 * np.pi * 50.0 * t) + 0.1
    resampled = resample_audio(wave_4k, orig_sr=4000, target_sr=2000)
    assert resampled.shape == (2000,)
    normed = normalize_waveform(resampled)
    assert abs(float(np.mean(normed))) < 1e-5
    assert pytest.approx(float(np.max(np.abs(normed))), rel=1e-4) == 1.0


def test_slice_windows_rejects_under_window_length() -> None:
    short_arr = np.zeros(1000, dtype=np.float32)
    with pytest.raises(AudioEngineError) as exc:
        slice_windows(short_arr, sample_rate=2000, window_duration_s=2.0, window_hop_s=1.0)
    assert exc.value.code == "AUDIO_TOO_SHORT"


def test_feature_extraction_shapes_and_types() -> None:
    settings = Settings()
    wav_bytes = make_synthetic_wav(duration_s=3.0, sample_rate=2000)
    pre = preprocess_wav_bytes(wav_bytes, settings)

    vec = extract_1d_features(pre.windows[0], settings)
    expected_1d_dim = 4 * settings.n_mfcc + 4
    assert vec.shape == (expected_1d_dim,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))

    spec = extract_mel_spectrogram(pre.windows[0], settings)
    expected_frames = math.floor(len(pre.windows[0]) / settings.hop_length) + 1
    assert spec.shape == (1, settings.n_mels, expected_frames)
    assert spec.dtype == np.float32
    assert np.all(np.isfinite(spec))

    batch_1d = extract_batch_1d_features(pre.windows, settings)
    batch_2d = extract_batch_mel_spectrograms(pre.windows, settings)
    assert batch_1d.shape == (len(pre.windows), expected_1d_dim)
    assert batch_2d.shape == (len(pre.windows), 1, settings.n_mels, expected_frames)
    assert struct.calcsize("<h") == 2
