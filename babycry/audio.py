import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from .config import SAMPLE_RATE

def record_chunk(seconds=5, sample_rate=SAMPLE_RATE, device=None):
    """Record mono audio from the default microphone."""
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate,
                   channels=1, dtype="float32", device=device)
    sd.wait()
    return audio.reshape(-1)

def load_audio_file(path, target_rate=SAMPLE_RATE):
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != target_rate:
        from math import gcd
        g = gcd(int(sr), int(target_rate))
        mono = resample_poly(mono, target_rate // g, sr // g).astype(np.float32)
    return mono
