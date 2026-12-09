import numpy as np
import torch
import yaml
from functools import lru_cache

cfg = yaml.safe_load(open("configs.yaml"))

SR = cfg["sample_rate"]
N_FFT = cfg["n_fft"]
HOP_SIZE = cfg["hop_size"]


@lru_cache(maxsize=None)
def load_noise_profile(device):

    profile = np.load("data/noise_profile.npy")

    return torch.as_tensor(
        profile, dtype=torch.float32, device=device
    )


def estimate_noise_power(signal_power, profile, noise_scale):

    low_power = torch.quantile(
        signal_power, 0.15, dim=-1
    )

    valid = profile > profile.max() * 1e-6

    ratios = low_power[:, valid] / profile[valid]

    scale = torch.quantile(ratios, 0.5, dim=1)

    return (
        profile[None, :, None]
        * scale[:, None, None]
        * noise_scale[:, None, None]
    )


@torch.no_grad()
def batch_wiener_filter(waveforms, sr, actions):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    waveforms = torch.as_tensor(
        waveforms, dtype=torch.float32, device=device
    )

    actions = torch.as_tensor(
        actions, dtype=torch.float32, device=device
    )

    if sr != SR:
        raise ValueError("Audio sample rate must match noise profile")

    profile = load_noise_profile(device)

    strength = actions[:, 0].clamp(0, 1)
    noise_scale = actions[:, 1].clamp_min(0)
    gain_floor = actions[:, 2].clamp(0, 1)

    window = torch.hann_window(N_FFT, device=device)

    signal_spec = torch.stft(
        waveforms,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        window=window,
        return_complex=True,
        pad_mode="constant"
    )

    signal_power = signal_spec.abs().square()

    noise_power = estimate_noise_power(
        signal_power, profile, noise_scale
    )

    estimated_signal_power = torch.clamp(
        signal_power - noise_power, min=0
    )

    gain = estimated_signal_power / (
        estimated_signal_power + noise_power + 1e-12
    )

    gain = torch.maximum(
        gain, gain_floor[:, None, None]
    )

    gain = (
        1.0 - strength[:, None, None]
        + strength[:, None, None] * gain
    )

    restored_spec = signal_spec * gain

    restored = torch.istft(
        restored_spec,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        window=window,
        length=waveforms.shape[-1]
    )

    bypass = (strength == 0) | (noise_scale == 0)

    restored = torch.where(
        bypass[:, None], waveforms, restored
    )

    return restored


def apply_filter(waveform, sr, strength=1.0,
                 noise_scale=1.0, gain_floor=0.3):

    actions = [[strength, noise_scale, gain_floor]]

    restored = batch_wiener_filter(
        np.asarray(waveform)[None, :],
        sr,
        actions
    )

    return restored[0].cpu().numpy()