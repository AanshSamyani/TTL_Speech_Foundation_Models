"""Audio noise injection utilities."""

import numpy as np


def add_noise(
    audio: np.ndarray,
    noise_type: str = "gaussian",
    snr_db: float = 10.0,
) -> np.ndarray:
    """Add noise to audio at a specified SNR.

    Args:
        audio: [T] float32 audio samples
        noise_type: 'gaussian' or 'none'
        snr_db: target signal-to-noise ratio in dB

    Returns:
        noisy_audio: [T] float32
    """
    if noise_type == "none":
        return audio

    if noise_type == "gaussian":
        noise = np.random.randn(*audio.shape).astype(np.float32)
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")

    # Compute scaling factor for desired SNR
    signal_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power == 0 or signal_power == 0:
        return audio

    snr_linear = 10 ** (snr_db / 10)
    scale = np.sqrt(signal_power / (snr_linear * noise_power))

    return audio + scale * noise


def augment_audio_batch(
    batch: dict,
    noise_type: str = "gaussian",
    snr: float = 15.0,
) -> dict:
    """Create an augmented copy of a batch for consistency loss.

    Works by adding noise to the raw input features. This is a simple
    approach that works for mel spectrogram inputs.
    """
    augmented = {}
    for k, v in batch.items():
        if k == "input_features" and hasattr(v, "numpy"):
            # Add small Gaussian noise to mel features
            noise_scale = 0.01 * v.std()
            augmented[k] = v + noise_scale * v.new_empty(v.shape).normal_()
        else:
            augmented[k] = v
    return augmented
