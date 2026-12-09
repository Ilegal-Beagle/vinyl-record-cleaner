import json
import numpy as np
from src.denoiser.apply import apply_gpu

def no_processing(noisy: np.ndarray, sr: int):
    return noisy

def default_denoiser(noisy: np.ndarray, sr: int):
    action = np.full(5, 0.5)
    return apply_gpu(noisy, sr, action)

_BEST = None
def best_fixed_denoiser(noisy: np.ndarray, sr: int):
    global _BEST
    if _BEST is None:                       # load lazily, only when first used
        _BEST = json.load(open('results/best_fixed.json'))['action']
    return apply_gpu(noisy, sr, _BEST)          # raw 5-vector; apply converts it

BASELINES = {
    'no_processing': no_processing,
    'default_denoiser': default_denoiser,
    'best_fixed_denoiser': best_fixed_denoiser,
}