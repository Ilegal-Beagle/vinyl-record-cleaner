import numpy as np
import librosa
import yaml
from pathlib import Path
from scipy.signal import stft
from src.data.noise import get_noise_files

cfg = yaml.safe_load(open("configs.yaml"))

SR = cfg["sample_rate"]
N_FFT = cfg["n_fft"]
HOP_SIZE = cfg["hop_size"]

files = get_noise_files("train")

profiles = []

for i, path in enumerate(files):

    noise, _ = librosa.load(path, sr=SR)

    if len(noise) < N_FFT:
        continue

    _, _, spec = stft(
        noise,
        fs=SR,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_SIZE
    )

    power = np.mean(np.abs(spec) ** 2, axis=1)

    total_power = np.sum(power)

    if total_power <= 0 or not np.isfinite(total_power):
        continue

    power = power / total_power

    profiles.append(power)

    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(files)} files")

if not profiles:
    raise ValueError("No valid noise profiles found")

profile = np.mean(profiles, axis=0)

Path("data").mkdir(exist_ok=True)

np.save("data/noise_profile.npy", profile.astype(np.float32))

print("Noise recordings used:", len(profiles))
print("Profile shape:", profile.shape)
print("Saved to data/noise_profile.npy")