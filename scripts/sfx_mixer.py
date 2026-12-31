"""Deterministic, cacheable SFX generation and timeline mixing."""
from pathlib import Path
import hashlib, math, wave
import numpy as np

RATE = 44100
CACHE = Path(".cache/sfx")
ASSETS = Path("assets/sfx")

def _write_wav(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(data, -1, 1)
    pcm = (data * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(pcm.tobytes())
    return path

def _synth(name, duration=0.65):
    n = max(1, int(RATE*duration)); t = np.arange(n)/RATE
    rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
    noise = rng.normal(0, 1, n)
    if "thud" in name or "slam" in name:
        env = np.exp(-t*7); data = .75*np.sin(2*np.pi*(75-35*t)*t)*env + .12*noise*env
    elif "horse" in name:
        env = np.maximum(0, np.sin(np.pi*np.minimum(t/duration,1)))**2
        data = .35*np.sin(2*np.pi*95*t)*env + .16*noise*env
    elif "fire" in name or "candle" in name:
        env = np.ones(n)*.22; data = noise*env
    elif "coins" in name:
        data = .28*np.sin(2*np.pi*(900+500*np.sin(2*np.pi*7*t))*t)*np.exp(-t*3)
    elif "whoosh" in name:
        env = np.sin(np.pi*np.minimum(t/duration,1)); data = noise*.42*env
    elif "splat" in name:
        data = noise*.5*np.exp(-t*12) + .2*np.sin(2*np.pi*140*t)*np.exp(-t*8)
    else:
        data = noise*.12
    return data.astype(np.float32)

def get_sfx(name, duration=0.65):
    CACHE.mkdir(parents=True, exist_ok=True)
    source = ASSETS / (name + ".wav")
    if source.exists():
        raw = source.read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        cached = CACHE / f"{key}.wav"
        if not cached.exists(): cached.write_bytes(raw)
        return cached
    key = hashlib.sha256(f"{name}:{duration}:v1".encode()).hexdigest()
    cached = CACHE / f"{key}.wav"
    if not cached.exists(): _write_wav(cached, _synth(name, duration))
    return cached

def mix_timeline(events, total_seconds, output_path):
    mix = np.zeros(int(RATE*total_seconds), dtype=np.float32)
    for event in events:
        name, start, gain = event
        path = get_sfx(name)
        with wave.open(str(path), "rb") as f:
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)/32768
        offset = max(0, int(start*RATE)); end = min(len(mix), offset+len(samples))
        if end > offset: mix[offset:end] += samples[:end-offset]*gain
    return _write_wav(output_path, mix)
