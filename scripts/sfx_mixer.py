"""Bone & Pip situational SFX engine.

Design goals
------------
* Every cue has a *deterministic* NumPy/Python synthesized fallback, so a build
  never fails when ``assets/sfx/`` is empty.
* If a human drops a CC0 ``assets/sfx/<cue>.wav`` into the repo, it wins and is
  cached by SHA-256 so reruns never re-read or re-render it.
* Mixing is pure NumPy: absolute timeline placement, per-cue gain, looping BGM.

Cue names (asset file -> ``assets/sfx/<name>.wav``):
    coffin_thud, horse_gallop, fire_crowd, crown_slam, burst_splat,
    coins, candle_snuff, ui_whoosh, bgm

CLI (QA helper):
    python scripts/sfx_mixer.py --qa dist/sfx_qa
"""

from __future__ import annotations

import argparse
import hashlib
import os
import wave
from pathlib import Path

import numpy as np

RATE = 44100
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "sfx"
ASSETS = ROOT / "assets" / "sfx"

#: Synthesis version. Bump it to invalidate every cached synthesized cue.
SYNTH_VERSION = "v2"

#: Natural length of each synthesized cue (seconds).
CUE_DURATION = {
    "coffin_thud": 1.10,
    "horse_gallop": 2.60,
    "fire_crowd": 4.20,
    "crown_slam": 1.20,
    "burst_splat": 1.10,
    "coins": 1.30,
    "candle_snuff": 0.95,
    "ui_whoosh": 0.45,
    "bgm": 8.00,
}

ALL_CUES = tuple(CUE_DURATION)


# --------------------------------------------------------------------------- #
# Small DSP helpers (numpy only - no scipy dependency)
# --------------------------------------------------------------------------- #
def _rng(name: str) -> np.random.Generator:
    seed = int(hashlib.sha256(f"{SYNTH_VERSION}:{name}".encode()).hexdigest()[:12], 16)
    return np.random.default_rng(seed)


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, 1.0, n).astype(np.float64)


def _fft_filter(x: np.ndarray, kind: str, cutoff, order: int = 2) -> np.ndarray:
    """Zero-phase low/high/band-pass via FFT (fast, vectorised, no scipy)."""
    n = len(x)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / RATE)
    safe = np.maximum(freqs, 1e-6)
    if kind == "lp":
        h = 1.0 / np.sqrt(1.0 + (freqs / float(cutoff)) ** (2 * order))
    elif kind == "hp":
        h = 1.0 / np.sqrt(1.0 + (float(cutoff) / safe) ** (2 * order))
    elif kind == "bp":
        lo, hi = float(cutoff[0]), float(cutoff[1])
        h = (1.0 / np.sqrt(1.0 + (lo / safe) ** (2 * order))) * (
            1.0 / np.sqrt(1.0 + (freqs / hi) ** (2 * order))
        )
    else:  # pragma: no cover - programming error
        raise ValueError(f"unknown filter kind {kind!r}")
    return np.fft.irfft(spec * h, n=n)


def _brown(n: int, rng: np.random.Generator) -> np.ndarray:
    """Brown-ish noise: integrated white noise, DC removed, normalised."""
    x = np.cumsum(_noise(n, rng))
    x -= np.linspace(x[0], x[-1], n)
    peak = np.max(np.abs(x)) or 1.0
    return x / peak


def _t(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / RATE


def _hann(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(max(n, 1))
    return np.hanning(n)


def _decay(n: int, rate: float, attack: float = 0.002) -> np.ndarray:
    t = _t(n)
    env = np.exp(-t * rate)
    a = max(1, int(attack * RATE))
    env[:a] *= np.linspace(0.0, 1.0, a) ** 0.5
    return env


def _glide(n: int, f0: float, f1: float, curve: float = 1.0) -> np.ndarray:
    """Sine whose frequency glides f0 -> f1 with an exponential-ish curve."""
    t = _t(n)
    x = np.linspace(0.0, 1.0, n) ** curve
    freq = f0 + (f1 - f0) * x
    phase = 2.0 * np.pi * np.cumsum(freq) / RATE
    return np.sin(phase) * t.size / max(t.size, 1)


def _place(buf: np.ndarray, clip: np.ndarray, start: float, gain: float = 1.0) -> None:
    """Add ``clip`` into ``buf`` at ``start`` seconds (clipped at the end)."""
    if clip.size == 0:
        return
    i0 = max(0, int(start * RATE))
    if i0 >= buf.size:
        return
    n = min(clip.size, buf.size - i0)
    buf[i0:i0 + n] += clip[:n] * gain


def _norm(x: np.ndarray, peak: float = 0.92) -> np.ndarray:
    m = float(np.max(np.abs(x))) or 1.0
    return (x / m) * peak


def _fade_edges(x: np.ndarray, ms: float = 6.0) -> np.ndarray:
    n = max(2, int(RATE * ms / 1000.0))
    n = min(n, x.size // 2)
    if n > 1:
        x[:n] *= np.linspace(0.0, 1.0, n)
        x[-n:] *= np.linspace(1.0, 0.0, n)
    return x


# --------------------------------------------------------------------------- #
# Deterministic cue synthesis
# --------------------------------------------------------------------------- #
def _synth_coffin_thud(dur: float) -> np.ndarray:
    """Heavy stone-lid thud: sub drop + hollow wooden knock + grit."""
    n = int(RATE * dur)
    rng = _rng("coffin_thud")
    buf = np.zeros(n)

    sub = _glide(n, 118.0, 36.0, 0.55) * _decay(n, 7.0, 0.004)
    buf += 0.95 * sub
    buf += 0.35 * _glide(n, 58.0, 30.0, 0.8) * _decay(n, 4.0, 0.006)

    knock_n = int(RATE * 0.28)
    knock = _fft_filter(_noise(knock_n, rng), "bp", (140.0, 620.0), 2) * _decay(knock_n, 26.0, 0.002)
    _place(buf, _norm(knock), 0.004, 0.55)

    grit_n = int(RATE * 0.55)
    grit = _fft_filter(_noise(grit_n, rng), "bp", (900.0, 5200.0), 2) * _decay(grit_n, 12.0, 0.01)
    _place(buf, _norm(grit), 0.012, 0.16)

    # lid rattle: two tiny secondary knocks
    for i, at in enumerate((0.085, 0.155)):
        rn = int(RATE * 0.12)
        r = _fft_filter(_noise(rn, rng), "bp", (220.0, 1400.0), 2) * _decay(rn, 42.0)
        _place(buf, _norm(r), at, 0.20 - 0.06 * i)

    return _fade_edges(_norm(buf))


def _synth_horse_gallop(dur: float) -> np.ndarray:
    """Galloping hooves (da-da-dum rhythm) + a distant whinny."""
    n = int(RATE * dur)
    rng = _rng("horse_gallop")
    buf = np.zeros(n)

    #: gallop stride: three beats per stride, stride ~0.62s
    beats = (0.0, 0.13, 0.29)
    stride = 0.62
    t0 = 0.02
    idx = 0
    while t0 < dur - 0.55:
        for j, off in enumerate(beats):
            start = t0 + off
            if start >= dur - 0.5:
                break
            hn = int(RATE * 0.22)
            thump = _glide(hn, 96.0 - 12.0 * j, 44.0, 0.7) * _decay(hn, 30.0 + 6 * j, 0.002)
            turf = _fft_filter(_noise(hn, rng), "bp", (180.0, 1500.0), 2) * _decay(hn, 45.0, 0.001)
            gain = 0.85 - 0.16 * j + 0.05 * ((idx % 2) * 2 - 1)
            _place(buf, _norm(thump + 0.55 * turf), start, gain)
        t0 += stride
        idx += 1

    # whinny: nasal FM sweep with vibrato, placed late in the cue
    wn = int(RATE * 0.85)
    wt = _t(wn)
    vib = 1.0 + 0.09 * np.sin(2 * np.pi * 13.0 * wt)
    freq = (760.0 + 520.0 * np.linspace(0, 1, wn) ** 0.6) * vib
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    whinny = np.sin(phase) + 0.5 * np.sin(2.02 * phase) + 0.25 * np.sin(3.1 * phase)
    whinny = _fft_filter(whinny, "bp", (620.0, 3200.0), 2)
    wenv = np.hanning(wn) ** 0.7 * (0.6 + 0.4 * np.sin(2 * np.pi * 5.5 * wt) ** 2)
    _place(buf, _norm(whinny * wenv), max(0.0, dur - 0.95), 0.30)

    return _fade_edges(_norm(buf))


def _synth_fire_crowd(dur: float) -> np.ndarray:
    """Roaring fire bed + crackles + a distant panicking crowd."""
    n = int(RATE * dur)
    rng = _rng("fire_crowd")
    t = _t(n)
    buf = np.zeros(n)

    # flame roar: brown noise, band limited, slow breathing
    roar = _fft_filter(_brown(n, rng), "bp", (70.0, 900.0), 2)
    lfo = 0.72 + 0.28 * np.sin(2 * np.pi * 0.37 * t + 0.6) * np.sin(2 * np.pi * 0.11 * t)
    buf += 0.85 * _norm(roar) * lfo

    # crisp flame hiss
    hiss = _fft_filter(_noise(n, rng), "bp", (1400.0, 6500.0), 2)
    buf += 0.22 * _norm(hiss) * (0.55 + 0.45 * np.sin(2 * np.pi * 0.83 * t + 1.7) ** 2)

    # crackles: sparse short bursts
    crackles = np.zeros(n)
    for _ in range(int(dur * 26)):
        at = float(rng.uniform(0.0, dur - 0.05))
        cl = int(RATE * float(rng.uniform(0.008, 0.05)))
        c = _fft_filter(_noise(cl, rng), "bp", (1200.0, 8000.0), 2) * _decay(cl, 90.0, 0.0005)
        _place(crackles, _norm(c), at, float(rng.uniform(0.25, 0.8)))
    buf += 0.55 * _norm(crackles)

    # distant crowd: formant-ish band noise, wavering, low and wide
    crowd = _fft_filter(_noise(n, rng), "bp", (280.0, 1500.0), 2)
    wob = 0.5 + 0.5 * np.sin(2 * np.pi * 0.63 * t + 0.3) * np.sin(2 * np.pi * 0.19 * t + 2.1)
    buf += 0.30 * _norm(crowd) * wob

    return _fade_edges(_norm(buf), 25.0)


def _synth_crown_slam(dur: float) -> np.ndarray:
    """Heavy metallic crown slam: inharmonic bell partials + low boom."""
    n = int(RATE * dur)
    rng = _rng("crown_slam")
    t = _t(n)
    buf = np.zeros(n)

    boom = _glide(n, 92.0, 34.0, 0.6) * _decay(n, 6.5, 0.003)
    buf += 0.85 * boom

    partials = ((233.0, 0.55, 5.0), (411.0, 0.48, 6.5), (688.0, 0.38, 9.0),
                (1150.0, 0.28, 12.0), (1710.0, 0.20, 16.0), (2480.0, 0.14, 22.0))
    for freq, amp, dec in partials:
        beat = 1.0 + 0.004 * np.sin(2 * np.pi * 2.7 * t + freq)
        buf += amp * np.sin(2 * np.pi * freq * t * beat) * np.exp(-t * dec)

    trans_n = int(RATE * 0.09)
    trans = _fft_filter(_noise(trans_n, rng), "bp", (600.0, 6000.0), 2) * _decay(trans_n, 55.0, 0.0005)
    _place(buf, _norm(trans), 0.002, 0.45)

    return _fade_edges(_norm(buf))


def _synth_burst_splat(dur: float) -> np.ndarray:
    """Comic/wet climax burst: pressure pop, splatter and a deflating squelch."""
    n = int(RATE * dur)
    rng = _rng("burst_splat")
    buf = np.zeros(n)

    pop = _glide(n, 190.0, 48.0, 0.5) * _decay(n, 9.0, 0.002)
    buf += 0.9 * pop

    body_n = int(RATE * 0.42)
    body = _fft_filter(_noise(body_n, rng), "bp", (120.0, 4200.0), 2) * _decay(body_n, 11.0, 0.003)
    _place(buf, _norm(body), 0.005, 0.8)

    # flying splatter droplets
    for i in range(11):
        at = 0.06 + i * 0.045 + float(rng.uniform(0, 0.02))
        dl = int(RATE * float(rng.uniform(0.02, 0.07)))
        d = _fft_filter(_noise(dl, rng), "bp", (700.0, 5200.0), 2) * _decay(dl, 70.0, 0.001)
        _place(buf, _norm(d), at, 0.42 - 0.028 * i)

    # deflating squelch
    sq_n = int(RATE * 0.55)
    sq_t = _t(sq_n)
    sweep = (420.0 * np.exp(-sq_t * 3.4) + 70.0)
    sq = np.sin(2 * np.pi * np.cumsum(sweep) / RATE) * np.exp(-sq_t * 5.0)
    sq *= 0.65 + 0.35 * np.sin(2 * np.pi * 27.0 * sq_t)
    _place(buf, _norm(sq), 0.12, 0.5)

    return _fade_edges(_norm(buf))


def _synth_coins(dur: float) -> np.ndarray:
    """Cash payout: bright metallic coin pings landing in a palm."""
    n = int(RATE * dur)
    rng = _rng("coins")
    buf = np.zeros(n)

    for i in range(16):
        at = float(rng.uniform(0.0, dur - 0.22)) * (0.35 + 0.65 * (i / 16.0)) + i * 0.012
        cn = int(RATE * float(rng.uniform(0.10, 0.24)))
        ct = _t(cn)
        f0 = float(rng.uniform(2100.0, 5200.0))
        fm = 1.0 + 0.06 * np.sin(2 * np.pi * float(rng.uniform(14, 34)) * ct)
        ping = (np.sin(2 * np.pi * f0 * fm * ct)
                + 0.55 * np.sin(2 * np.pi * f0 * 1.63 * ct)
                + 0.28 * np.sin(2 * np.pi * f0 * 2.41 * ct))
        ping *= np.exp(-ct * float(rng.uniform(26.0, 52.0))) * _hann(cn) ** 0.35
        _place(buf, _norm(ping), at, float(rng.uniform(0.35, 0.9)))

    # soft leather purse thump underneath
    pn = int(RATE * 0.2)
    purse = _glide(pn, 130.0, 70.0, 0.8) * _decay(pn, 22.0)
    _place(buf, _norm(purse), 0.0, 0.22)

    return _fade_edges(_norm(buf))


def _synth_candle_snuff(dur: float) -> np.ndarray:
    """Death beat: breath that puts the candle out, then a whisper of smoke."""
    n = int(RATE * dur)
    rng = _rng("candle_snuff")
    t = _t(n)
    buf = np.zeros(n)

    breath = _fft_filter(_noise(n, rng), "bp", (260.0, 2600.0), 2)
    env = np.exp(-((t - 0.16) ** 2) / (2 * 0.10 ** 2))
    buf += 0.72 * _norm(breath) * env

    poof_n = int(RATE * 0.3)
    poof = _fft_filter(_noise(poof_n, rng), "bp", (90.0, 480.0), 2) * _decay(poof_n, 20.0, 0.004)
    _place(buf, _norm(poof), 0.20, 0.42)

    # smoke sizzle tail
    ss = _fft_filter(_noise(n, rng), "bp", (3000.0, 9000.0), 2)
    tail = np.clip((t - 0.26) / 0.12, 0, 1) * np.exp(-np.clip(t - 0.26, 0, 9) * 5.0)
    buf += 0.14 * _norm(ss) * tail

    return _fade_edges(_norm(buf), 12.0)


def _synth_ui_whoosh(dur: float) -> np.ndarray:
    """Crisp scene-transition whoosh (band of noise sweeping up then away)."""
    n = int(RATE * dur)
    rng = _rng("ui_whoosh")
    t = _t(n)
    x = t / max(t[-1], 1e-6)
    noise = _noise(n, rng)

    lo = _fft_filter(noise, "bp", (200.0, 1200.0), 2)
    mid = _fft_filter(noise, "bp", (900.0, 4200.0), 2)
    hi = _fft_filter(noise, "bp", (2800.0, 9000.0), 2)
    w_lo = np.clip(1.0 - x * 2.0, 0, 1)
    w_mid = np.sin(np.pi * x) ** 0.8
    w_hi = np.clip(x * 2.0 - 0.6, 0, 1)
    buf = 0.75 * _norm(lo) * w_lo + 0.95 * _norm(mid) * w_mid + 0.55 * _norm(hi) * w_hi
    buf *= np.sin(np.pi * np.clip(x, 0, 1)) ** 1.35
    return _fade_edges(_norm(buf), 8.0)


def _synth_bgm(dur: float) -> np.ndarray:
    """Dark, loop-safe ambient bed (drone + heartbeat pulse + distant bell)."""
    n = int(RATE * dur)
    rng = _rng("bgm")
    t = _t(n)
    buf = np.zeros(n)

    # Detuned drone on D1/A1/D2 with slow amplitude breathing.
    for freq, amp, lfo, ph in ((36.71, 0.55, 0.07, 0.0), (55.0, 0.42, 0.05, 1.2),
                               (73.42, 0.30, 0.09, 2.4), (110.0, 0.16, 0.13, 0.7)):
        mod = 0.78 + 0.22 * np.sin(2 * np.pi * lfo * t + ph)
        buf += amp * mod * np.sin(2 * np.pi * freq * t)
        buf += amp * 0.25 * mod * np.sin(2 * np.pi * freq * 2.006 * t)

    # Slow minor colour pad, heavily filtered.
    pad = np.zeros(n)
    for freq, amp in ((220.0, 0.5), (261.63, 0.42), (329.63, 0.3)):
        pad += amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28))
    pad *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.043 * t) ** 2
    buf += 0.22 * _norm(_fft_filter(pad, "lp", 900.0, 2))

    # Heartbeat pulse every 1.0s (loop-friendly).
    for beat in np.arange(0.0, dur, 1.0):
        pn = int(RATE * 0.3)
        thud = _glide(pn, 74.0, 40.0, 0.8) * _decay(pn, 16.0, 0.003)
        _place(buf, _norm(thud), float(beat), 0.20)
        _place(buf, _norm(thud), float(beat) + 0.24, 0.13)

    # Very distant bell, twice per loop.
    for at in (1.6, 5.6):
        bn = int(RATE * 1.6)
        bt = _t(bn)
        bell = sum(a * np.sin(2 * np.pi * f * bt) for f, a in ((523.25, 1.0), (784.0, 0.5), (1046.5, 0.28)))
        bell = _fft_filter(bell, "lp", 2400.0, 2) * np.exp(-bt * 2.6) * _hann(bn) ** 0.4
        _place(buf, _norm(bell), at, 0.10)

    air = _norm(_fft_filter(_noise(n, rng), "bp", (200.0, 1800.0), 2)) * 0.05
    buf += air

    # Loop safety: equal-power crossfade of the tail into the head.
    xf = int(RATE * 0.25)
    head = buf[:xf].copy()
    buf[-xf:] *= np.linspace(1.0, 0.0, xf) ** 2
    buf[:xf] = head * np.linspace(0.0, 1.0, xf) ** 0.5 + buf[:xf]
    return _norm(buf, 0.80)


_SYNTH = {
    "coffin_thud": _synth_coffin_thud,
    "horse_gallop": _synth_horse_gallop,
    "fire_crowd": _synth_fire_crowd,
    "crown_slam": _synth_crown_slam,
    "burst_splat": _synth_burst_splat,
    "coins": _synth_coins,
    "candle_snuff": _synth_candle_snuff,
    "ui_whoosh": _synth_ui_whoosh,
    "bgm": _synth_bgm,
}


# --------------------------------------------------------------------------- #
# Cache + asset resolution
# --------------------------------------------------------------------------- #
def _write_wav(path: Path, data: np.ndarray, rate: int = RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(pcm.tobytes())
    return path


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as fh:
        channels = fh.getnchannels()
        frames = fh.readframes(fh.getnframes())
        data = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
    return data


def get_sfx(name: str, duration: float | None = None) -> Path:
    """Return a cached WAV path for ``name``.

    Priority: CC0 asset in ``assets/sfx/<name>.wav`` (SHA-256 cached) ->
    deterministic synthesized fallback (cached by name+duration+version).
    """
    if name not in _SYNTH:
        raise KeyError(f"unknown SFX cue {name!r}; known: {', '.join(ALL_CUES)}")

    CACHE.mkdir(parents=True, exist_ok=True)
    asset = ASSETS / f"{name}.wav"
    if asset.exists():
        raw = asset.read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        cached = CACHE / f"asset_{key}.wav"
        if not cached.exists():
            cached.write_bytes(raw)
        return cached

    dur = float(duration or CUE_DURATION[name])
    key = hashlib.sha256(f"{SYNTH_VERSION}|{name}|{dur:.3f}".encode()).hexdigest()
    cached = CACHE / f"synth_{key}.wav"
    if not cached.exists():
        _write_wav(cached, _SYNTH[name](dur))
    return cached


# --------------------------------------------------------------------------- #
# Timeline mixing
# --------------------------------------------------------------------------- #
def mix_timeline(events, total_seconds: float, output_path, rate: int = RATE) -> Path:
    """Mix timed SFX events into one mono WAV.

    ``events`` is a list of tuples ``(name, start_seconds, gain)`` or dicts:
        {"name": "fire_crowd", "start": 4.0, "gain": 0.5,
         "duration": None, "loop": False, "fade": 0.0}
    ``loop=True`` tiles the cue until ``duration`` or the end of the timeline.
    """
    total = max(0.05, float(total_seconds))
    mix = np.zeros(int(rate * total) + 1, dtype=np.float64)

    for event in events or []:
        if isinstance(event, dict):
            name = event["name"]
            start = float(event.get("start", 0.0))
            gain = float(event.get("gain", 1.0))
            dur = event.get("duration")
            loop = bool(event.get("loop", False))
            fade = float(event.get("fade", 0.0))
        else:
            name, start, gain = event[0], float(event[1]), float(event[2])
            dur, loop, fade = (event[3] if len(event) > 3 else None), False, 0.0

        clip = _read_wav(get_sfx(name))
        if clip.size == 0:
            continue
        if loop:
            span = float(dur) if dur else (total - start)
            reps = int(np.ceil((span * rate) / clip.size)) + 1
            clip = np.tile(clip, reps)[: int(span * rate)]
        elif dur:
            clip = clip[: int(float(dur) * rate)]

        if fade > 0:
            fn = min(int(fade * rate), clip.size // 2)
            if fn > 1:
                clip = clip.copy()
                clip[:fn] *= np.linspace(0.0, 1.0, fn)
                clip[-fn:] *= np.linspace(1.0, 0.0, fn)

        i0 = int(start * rate)
        if i0 >= mix.size:
            continue
        n = min(clip.size, mix.size - i0)
        mix[i0:i0 + n] += clip[:n] * gain

    return _write_wav(Path(output_path), _norm(mix, 0.95), rate=rate)


def build_events(cues) -> list[dict]:
    """Normalise a list of cue dicts/tuples into mixer events (pass-through)."""
    out = []
    for cue in cues or []:
        if isinstance(cue, dict):
            out.append(dict(cue))
        else:
            out.append({"name": cue[0], "start": float(cue[1]), "gain": float(cue[2])})
    return out


def _qa(outdir: Path) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name in ALL_CUES:
        path = get_sfx(name)
        data = _read_wav(path)
        rms = float(np.sqrt(np.mean(data ** 2)))
        print(f"{name:14s} {data.size / RATE:5.2f}s  rms={rms:.3f}  peak={np.max(np.abs(data)):.3f}  -> {path.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bone & Pip SFX engine")
    ap.add_argument("--qa", nargs="?", const="dist/sfx_qa", help="render every cue and print a QA table")
    args = ap.parse_args()
    if args.qa:
        _qa(Path(args.qa))
    else:
        ap.print_help()
