import numpy as np
import torch
from src.denoiser.gpu_declick import batch_gpu_declick
from src.denoiser.wiener_filter import batch_wiener_filter, apply_filter


def to_settings(a: np.ndarray, sr: int) -> dict:
    a = np.clip(np.asarray(a, dtype=float), 0.0, 1.0)

    return {
        "strength": float(a[0]),
        "noise_scale": 64.0 * a[1] ** 2,
        "gain_floor": 0.1 + 0.6 * a[2],
    }


def apply_spectral(waveform, sample_rate, action):
    out = apply_filter(
        waveform,
        sample_rate,
        **to_settings(action, sample_rate)
    )

    return np.nan_to_num(out, nan=0.0)


@torch.no_grad()
def apply_gpu_batch(waveforms, sample_rate, actions):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    waveforms = torch.as_tensor(
        waveforms, dtype=torch.float32, device=device
    )

    actions = torch.as_tensor(
        actions, dtype=torch.float32, device=device
    ).clamp(0, 1)

    gpu_actions = torch.stack([
        actions[:, 3],
        actions[:, 4]
    ], dim=1)

    declicked = batch_gpu_declick(
        waveforms, sample_rate, gpu_actions
    )

    wiener_actions = torch.stack([
        actions[:, 0],
        64.0 * actions[:, 1] ** 2,
        0.1 + 0.6 * actions[:, 2]
    ], dim=1)

    restored = batch_wiener_filter(
        declicked, sample_rate, wiener_actions
    )

    return np.nan_to_num(restored.cpu().numpy(), nan=0.0)


def apply_gpu(waveform, sample_rate, action):
    return apply_gpu_batch(
        np.asarray(waveform)[None, :],
        sample_rate,
        np.asarray(action)[None, :]
    )[0]