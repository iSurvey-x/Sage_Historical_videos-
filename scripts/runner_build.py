#!/usr/bin/env python3
"""Bone & Pip Studio - two-stage YouTube Shorts build pipeline.

    python scripts/runner_build.py --mode test     # Lines 1-7 (fast QA)
    python scripts/runner_build.py --mode full     # complete ~60s Short
    python scripts/runner_build.py --mode test --compare-line3 true

Pipeline
--------
1. Parse ``scripts/ep001-bone-pip-short.txt`` into dialogue rows.
2. Voice: Gemini TTS (``gemini-3.8-flash-tts``) with per-line style passed in
   ``speech_metadata`` (never inside the spoken text). BONE = Charon,
   PIP = Puck. Every segment is SHA-256 cached in ``.cache/tts/``.
3. Trim dead air, stitch the timeline with tight 0.14s gaps (0.55s around
   ``<long pause>``) into ``dist/voice_full.wav``.
4. Whisper ``base`` word timestamps -> ``dist/words.json``.
5. ``dist/captions.ass``: borderless 3-word blocks, word-by-word highlight,
   danger words in crimson, floating gold serif title.
6. Situational SFX timeline (``scripts/sfx_mixer.py``) + ``loudnorm I=-14``.
7. Vector frames (``scripts/character_sheet.py``) piped straight into libx264
   at 24fps 1080x1920 with burned-in captions.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import character_sheet as sheet  # noqa: E402
from sfx_mixer import mix_timeline  # noqa: E402

CACHE_TTS = ROOT / ".cache" / "tts"
DIST = ROOT / "dist"

RATE = 24000                 # TTS working sample rate (mono)
FPS = 24
GAP = 0.09                   # tight gap between dialogue lines
LONG_PAUSE = 0.50            # <long pause>
LEAD_IN = 0.07               # tiny breath before the first word
TAIL = 0.45                  # outro breathing room after the last word

#: Playback speed-up applied to every TTS line (pitch-preserving atempo).
#: 1.0 = raw Gemini pace. 1.14 keeps it energetic without sounding rushed.
def tts_speed() -> float:
    try:
        v = float(os.getenv("BONE_PIP_TTS_SPEED", "1.14"))
    except ValueError:
        v = 1.14
    return min(2.0, max(0.6, v))

TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
#: Tried in order until one works, so a model rename never breaks a build.
TTS_MODEL_FALLBACKS = ("gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts")


def tts_models() -> list[str]:
    """Ordered, de-duplicated list of TTS models to try."""
    out: list[str] = []
    for model in (TTS_MODEL, *TTS_MODEL_FALLBACKS):
        if model and model not in out:
            out.append(model)
    return out
VOICE = {
    "BONE": ("Charon",
             "fast, energetic, theatrical dark-history narrator; punchy punchlines, "
             "playful menace, quick comedic timing, never slow or sleepy"),
    "PIP": ("Puck",
            "panicked, breathless, rapid-fire gravedigger; squeaky, high-energy, "
            "talking way too fast because he is terrified"),
}

#: Words appended to every style so the delivery stays lively.
ENERGY_WORDS = ("upbeat energetic delivery, brisk pace, expressive, "
                "lively emphasis, quick rhythm")

#: Action-driven delivery tweaks (same idea as the History-Videos library):
#: the script's [.. | .. | action] tag changes HOW the line is performed.
ACTION_STYLES = (
    ("shake cam", "straining and breathless while shoving something heavy"),
    ("sweat drops", "straining and breathless while shoving something heavy"),
    ("leans into frame", "leaning in knowingly, crisp and wry"),
    ("leans forward", "leaning in knowingly, crisp and wry"),
    ("side-eye", "sly teasing side-eye, dry and cheeky"),
    ("title", "dry deadpan theatrical delivery, clear finish"),
    ("crown slams", "booming, triumphant herald voice"),
    ("stars in eyes", "giddy, starstruck, delighted squeak"),
    ("horse leaps", "rapid rising suspense, urgent and breathless"),
    ("candle snuffs", "hushed, slow, dropping to a whisper"),
    ("hands clasped", "sweetly hopeful, innocent and polite"),
    ("cackles", "wheezing sarcastic cackle, outraged delight"),
    ("looting", "rapid, outraged, scandalised gossip delivery"),
    ("flames, coins", "mock serious then suddenly shocked"),
    ("measuring", "whispered suspense, barely breathing"),
    ("gulp", "terrified squeak, tiny voice"),
    ("eyes narrow", "slow and savouring, dangerously calm"),
    ("green puff", "explosive, horrified glee, huge emphasis"),
    ("sits on coffin", "deadpan, smug, perfectly satisfied"),
    ("coffin thud loop", "teasing conspiratorial whisper, hook into the next line"),
)


def action_style(action: str) -> str:
    """Return the extra delivery direction for a script action tag."""
    low = (action or "").lower()
    for needle, suffix in ACTION_STYLES:
        if needle in low:
            return suffix
    return ""

#: Words that get the crimson danger highlight in captions.
DANGER_WORDS = {"BURST", "FIRE", "DEAD", "SCREAMS", "STOLE", "STRIPPED",
                "SLAMS", "PUSH", "PUSHED", "JUMPS"}
DANGER_WORDS_STRIPPED = {w.lower() for w in DANGER_WORDS} | \
    {w.lower() for w in ("burst,", "burst!", "burst.", "bursted", "burning")}
DANGER_WORDS_STRIPPED -= {"burning"}

#: ASS colours (AABBGGRR).
ASS_WHITE = "&H00FFFFFF&"
ASS_YELLOW = "&H000AD6FF&"      # #FFD60A active word
ASS_CRIMSON = "&H00303BFF&"     # #FF3B30 danger word
ASS_GOLD = "&H0042C5F5&"        # #F5C542 serif title

TITLE_WINDOW = (0.50, 2.50)     # floating gold serif title hook window


# --------------------------------------------------------------------------- #
# Shell helpers
# --------------------------------------------------------------------------- #
def ffmpeg_exe() -> str:
    """Prefer a system ffmpeg; fall back to the imageio-ffmpeg wheel binary."""
    from shutil import which

    found = which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("ffmpeg not found. Install ffmpeg (CI does this for you).") from exc


def run(cmd, **kw) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2500:]
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc


def log(msg: str) -> None:
    print(f"[bone&pip] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Script parsing
# --------------------------------------------------------------------------- #
LINE_RE = re.compile(r"^(BONE|PIP)\s*\(([^)]*)\):\s*(.*?)\s*\[([^\]]*)\]\s*$")
TAG_RE = re.compile(r"<([a-zA-Z][a-zA-Z ]*)>")


def parse_script(path: Path) -> tuple[dict, list[dict]]:
    meta: dict[str, str] = {}
    rows: list[dict] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("TITLE:"):
            meta["title"] = line.split(":", 1)[1].strip()
            continue
        if line.startswith("FORMAT:"):
            meta["format"] = line.split(":", 1)[1].strip()
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        speaker, style, text, bracket = m.groups()
        bits = [b.strip() for b in bracket.split("|")]
        rows.append({
            "speaker": speaker,
            "style": style.strip(),
            "text": text.strip(),
            "scene": (bits[0] if len(bits) > 0 else "crypt").lower(),
            "subject": bits[1] if len(bits) > 1 else "bone",
            "action": bits[2] if len(bits) > 2 else "",
        })
    if not rows:
        raise ValueError(f"No BONE/PIP dialogue lines found in {path}")
    return meta, rows


def split_segments(text: str) -> list[tuple[str, str]]:
    """Split a line on <tags> into (kind, payload) segments.

    kind is ``speak`` for spoken text, ``pause`` for a <long pause>, and any
    other tag (<chuckle>, <cackle>, <gasp>) becomes a short breath.
    """
    out: list[tuple[str, str]] = []
    pos = 0
    for m in TAG_RE.finditer(text):
        chunk = text[pos:m.start()].strip()
        if chunk:
            out.append(("speak", chunk))
        tag = m.group(1).strip().lower()
        out.append(("pause" if "pause" in tag else "breath", tag))
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        out.append(("speak", tail))
    for _, payload in out:
        if payload == "long pause":
            pass
    return out or [("speak", text)]


# --------------------------------------------------------------------------- #
# TTS (Gemini) with SHA-256 caching
# --------------------------------------------------------------------------- #
def _genai_client(api_key: str):
    try:
        from google import genai
        from google.genai import types
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("google-genai is required: pip install 'google-genai>=2.25.0'") from exc

    try:
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    except Exception:
        client = genai.Client(api_key=api_key,
                              http_options=types.HttpOptions(api_version="v1beta"))
    return client, types


def _extract_audio(resp) -> tuple[bytes, str]:
    """Pull the first inline audio payload out of a Gemini response."""
    candidates = []
    try:
        candidates = list(resp.candidates or [])
    except Exception:
        candidates = []
    for cand in candidates:
        try:
            parts = list(cand.content.parts or [])
        except Exception:
            continue
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline is None:
                continue
            data = getattr(inline, "data", None)
            mime = getattr(inline, "mime_type", "") or ""
            if data:
                return (data if isinstance(data, bytes) else bytes(data)), mime
    raise RuntimeError("Gemini TTS response contained no inline audio data.")


def _voice_config(types, voice: str):
    """Prebuilt Gemini voice -> VoiceConfig (the voice lives in request config)."""
    return types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
        )
    )


def _build_request(types, text: str, voice: str, style: str, with_style: bool):
    """Build (config, content) for one TTS call.

    CRITICAL: the style direction goes in ``Part.speech_metadata`` (never inside
    the spoken text) and the voice name goes in ``SpeechConfig.voice_config`` -
    the SDK's SpeechMetadata only accepts ``speaker`` and ``style``.
    """
    kwargs = {"response_modalities": ["AUDIO"]}
    try:
        kwargs["speech_config"] = _voice_config(types, voice)
    except Exception:
        pass  # older SDK: voice unsupported here, let the server decide
    config = types.GenerateContentConfig(**kwargs)

    part_kwargs = {"text": text}
    if with_style:
        try:
            part_kwargs["speech_metadata"] = types.SpeechMetadata(style=style)
        except Exception:
            pass
    content = types.Content(role="user", parts=[types.Part(**part_kwargs)])
    return config, content


def _gemini_synthesize(text: str, voice: str, style: str, api_key: str):
    """One Gemini TTS call, trying model + request-shape variants in order.

    Returns (audio_bytes, mime_type, model_that_worked).
    """
    client, types = _genai_client(api_key)
    errors: list[str] = []

    for model in tts_models():
        for with_style in (True, False):
            try:
                config, content = _build_request(types, text, voice, style, with_style)
            except Exception as exc:
                errors.append(f"{model} style={with_style} build: {type(exc).__name__}: {exc}")
                continue
            try:
                resp = client.models.generate_content(
                    model=model, contents=[content], config=config)
            except Exception as exc:
                errors.append(f"{model} style={with_style}: {type(exc).__name__}: {exc}")
                continue
            try:
                data, mime = _extract_audio(resp)
            except Exception as exc:
                errors.append(f"{model} style={with_style} audio: {exc}")
                continue
            if not with_style:
                log(f"TTS note: {model} rejected speech_metadata style; used voice-only request")
            return data, mime, model

    raise RuntimeError(
        "Gemini TTS failed for every model/request shape tried.\n  "
        + "\n  ".join(errors[-6:])
    )


def _decode_to_wav(raw: bytes, mime: str, out_path: Path) -> None:
    """Normalise any Gemini payload to 24kHz mono s16 WAV with dead air removed."""
    tmp = out_path.with_suffix(".raw")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(raw)

    mime = (mime or "").lower()
    if "pcm" in mime or "l16" in mime:
        in_args = ["-f", "s16le", "-ar", "24000", "-ac", "1"]
    elif "mpeg" in mime or "mp3" in mime:
        in_args = []
    elif "ogg" in mime:
        in_args = []
    elif "wav" in mime or raw[:4] == b"RIFF":
        in_args = []
    else:
        in_args = ["-f", "s16le", "-ar", "24000", "-ac", "1"]

    # Trim dead air at both ends, squeeze out long mid-line gaps, then speed the
    # whole line up (atempo keeps the pitch).
    head_tail = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.02")
    mid = ("silenceremove=stop_periods=-1:stop_duration=0.22:"
           "stop_threshold=-42dB:stop_silence=0.05")
    trim = f"{head_tail},{mid},areverse,{head_tail},areverse"
    speed = tts_speed()
    filters = trim if abs(speed - 1.0) < 0.005 else f"{trim},atempo={speed:.3f}"
    run([ffmpeg_exe(), "-y", *in_args, "-i", tmp,
         "-af", filters, "-ac", "1", "-ar", RATE, "-c:a", "pcm_s16le", out_path])
    tmp.unlink(missing_ok=True)


def tts_segment(text: str, speaker: str, style: str, action: str = "") -> Path:
    """Return a cached, trimmed WAV for one spoken segment."""
    voice, default_style = VOICE[speaker]
    extra = action_style(action)
    style = f"{style or default_style}; {ENERGY_WORDS}"
    if extra:
        style = f"{style}; {extra}"

    def cache_path(model: str) -> Path:
        key = hashlib.sha256(
            f"v5|{model}|{speaker}|{voice}|{style}|{text}|{tts_speed():.3f}".encode("utf-8")
        ).hexdigest()
        return CACHE_TTS / f"{key}.wav"

    for model in tts_models():          # any already-cached model wins
        cached = cache_path(model)
        if cached.exists() and cached.stat().st_size > 512:
            return cached

    CACHE_TTS.mkdir(parents=True, exist_ok=True)

    if os.getenv("BONE_PIP_MOCK_TTS") == "1":
        # Local pipeline QA only: never publish mock audio.
        out = cache_path("mock")
        if out.exists() and out.stat().st_size > 512:
            return out
        dur = max(0.7, 0.30 * len(text.split()))
        n = int(RATE * dur)
        t = np.arange(n) / RATE
        base = 150.0 if speaker == "BONE" else 260.0
        sig = np.sin(2 * np.pi * base * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t))
        env = np.minimum(1.0, t * 20) * np.minimum(1.0, (dur - t) * 12)
        data = (np.clip(sig * env * 0.22, -1, 1) * 32767).astype("<i2")
        with wave.open(str(out), "wb") as fh:
            fh.setnchannels(1); fh.setsampwidth(2); fh.setframerate(RATE)
            fh.writeframes(data.tobytes())
        return out

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it as a GitHub Actions repository "
            "secret (Settings -> Secrets and variables -> Actions), or export it "
            "locally. BONE_PIP_MOCK_TTS=1 renders layout-only mock audio."
        )
    raw, mime, model_used = _gemini_synthesize(text, voice, style, api_key)
    out = cache_path(model_used)
    _decode_to_wav(raw, mime, out)
    log(f"TTS {speaker}/{voice} via {model_used} <- {text[:48]!r}")
    return out


# --------------------------------------------------------------------------- #
# Timeline assembly
# --------------------------------------------------------------------------- #
def read_pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as fh:
        assert fh.getframerate() == RATE, f"{path} is not {RATE} Hz"
        assert fh.getnchannels() == 1, f"{path} is not mono"
        return np.frombuffer(fh.readframes(fh.getnframes()), dtype="<i2").astype(np.float32)


def write_pcm(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(data, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1); fh.setsampwidth(2); fh.setframerate(RATE)
        fh.writeframes(pcm.tobytes())


def build_line_audio(row: dict, idx: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Render one dialogue line to PCM, returning (audio, speak_spans)."""
    segs = []
    spans = []
    for kind, payload in split_segments(row["text"]):
        if kind == "speak":
            path = tts_segment(payload, row["speaker"], row["style"],
                               row.get("action", ""))
            pcm = read_pcm(path)
            spans.append((len(segs) / RATE, payload))
            segs.append(pcm)
        elif kind == "pause":
            segs.append(np.zeros(int(RATE * LONG_PAUSE), dtype=np.float32))
        else:  # breath / chuckle / gasp
            segs.append(np.zeros(int(RATE * 0.12), dtype=np.float32))
    audio = np.concatenate(segs) if segs else np.zeros(1, dtype=np.float32)
    return audio, spans


def assemble_timeline(rows: list[dict]) -> tuple[list[dict], np.ndarray]:
    """Concatenate lines with tight gaps; returns (shots, full_pcm)."""
    shots: list[dict] = []
    chunks: list[np.ndarray] = []
    cursor = 0.0

    if LEAD_IN:
        lead = np.zeros(int(RATE * LEAD_IN), dtype=np.float32)
        chunks.append(lead)
        cursor += LEAD_IN

    for i, row in enumerate(rows, 1):
        audio, _ = build_line_audio(row, i)
        dur = len(audio) / RATE
        chunks.append(audio)
        gap = LONG_PAUSE if "<long pause>" in row["text"] else GAP
        if i == len(rows):
            gap = TAIL
        chunks.append(np.zeros(int(RATE * gap), dtype=np.float32))

        shots.append({
            "index": i,
            "start": cursor,
            "dur": dur + gap,
            "speech_dur": dur,
            "scene": row["scene"],
            "subject": row["subject"],
            "action": row["action"],
            "speaker": row["speaker"],
            "text": row["text"],
            "flags": sheet.parse_action(row["action"]),
        })
        cursor += dur + gap

    return shots, np.concatenate(chunks)


# --------------------------------------------------------------------------- #
# Captions (Whisper -> words.json -> captions.ass)
# --------------------------------------------------------------------------- #
def estimate_words(shots: list[dict]) -> list[dict]:
    """Fallback timings when Whisper is unavailable (layout QA only)."""
    words: list[dict] = []
    for shot in shots:
        speak = re.sub(TAG_RE, " ", shot["text"])
        tokens = [w for w in re.split(r"\s+", speak) if w]
        if not tokens:
            continue
        weights = [len(w) + 2.0 for w in tokens]
        total = sum(weights)
        t = shot["start"]
        for tok, wt in zip(tokens, weights):
            d = shot["speech_dur"] * wt / total
            words.append({"word": tok, "start": t, "end": t + d})
            t += d
    return words


def transcribe_words(voice_wav: Path) -> list[dict]:
    """Whisper base word timestamps (falls back to estimated timings)."""
    require = os.getenv("BONE_PIP_REQUIRE_WHISPER", "0") == "1"
    shots = json.loads((DIST / "shots.json").read_text())
    try:
        import whisper
    except Exception as exc:
        if require:
            raise RuntimeError(f"openai-whisper unavailable: {exc}") from exc
        log(f"WARNING: openai-whisper unavailable ({exc}); using estimated word timings")
        return estimate_words(shots)

    log("Whisper base transcription...")
    model = whisper.load_model("base")
    result = model.transcribe(str(voice_wav), word_timestamps=True, verbose=False)
    words = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            token = str(w.get("word", "")).strip()
            if token:
                words.append({"word": token,
                              "start": float(w["start"]),
                              "end": float(w["end"])})
    if not words:
        if require:
            raise RuntimeError("Whisper returned no words")
        log("WARNING: Whisper returned no words; using estimated timings")
        return estimate_words(shots)
    return words


def _ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int(sec % 3600 // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _clean_token(word: str) -> str:
    return re.sub(r"^[^\w']+|[^\w']+$", "", word).strip()


def _is_danger(word: str) -> bool:
    return _clean_token(word).upper() in DANGER_WORDS


def build_chunks(words: list[dict], size: int = 3, max_gap: float = 0.75) -> list[list[dict]]:
    """Group words into 2-4 word caption blocks, breaking on long silences."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    for i, w in enumerate(words):
        if not _clean_token(w["word"]):
            continue
        if cur and (w["start"] - cur[-1]["end"]) > max_gap:
            chunks.append(cur)
            cur = []
        cur.append(w)
        if len(cur) == size:
            chunks.append(cur)
            cur = []
    # avoid a lonely trailing word
    if cur:
        if len(cur) == 1 and chunks:
            chunks[-1].append(cur[0])
        else:
            chunks.append(cur)
    return chunks


def make_ass(words: list[dict], out_path: Path, total_dur: float) -> None:
    """Borderless, word-by-word highlighted captions + gold serif title."""
    head = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
         "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
         "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
         "MarginL, MarginR, MarginV, Encoding"),
        # Borderless: BorderStyle 1 (outline only), no opaque box.
        (f"Style: Caption,Nunito,82,{ASS_WHITE},{ASS_WHITE},&H00000000,&H00000000,"
         "-1,0,0,0,100,100,0,0,1,7,2,8,60,60,235,1"),
        (f"Style: Title,Georgia,120,{ASS_GOLD},{ASS_GOLD},&H007A5A12,&H00000000,"
         "-1,0,0,0,100,100,12,0,1,3,2,8,60,60,470,1"),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []

    # ---------- floating gold serif title hook ----------
    t0, t1 = TITLE_WINDOW
    if total_dur > t0 + 0.2:
        t1 = min(t1, total_dur)
        events.append(
            f"Dialogue: 0,{_ass_time(t0)},{_ass_time(t1)},Title,,0,0,0,,"
            r"{\an8\pos(540,470)\fad(220,260)}WILLIAM"
        )

    # ---------- captions, word by word ----------
    for chunk in build_chunks(words):
        chunk_end = chunk[-1]["end"]
        for i, word in enumerate(chunk):
            start = word["start"]
            end = chunk[i + 1]["start"] if i + 1 < len(chunk) else chunk_end
            end = max(end, start + 0.06)
            # Auto-shrink very wide blocks so they never touch the safe margins.
            joined = " ".join(w["word"].strip() for w in chunk)
            size = 82
            if len(joined) > 22:
                size = max(56, int(82 * 22 / len(joined)) // 2 * 2)
            parts = []
            for j, other in enumerate(chunk):
                token = _ass_escape(other["word"].strip())
                if j == i:
                    colour = ASS_CRIMSON if _is_danger(other["word"]) else ASS_YELLOW
                    parts.append(
                        f"{{\\r\\fs{size}\\c{colour}\\fscx108\\fscy108}}{token}")
                else:
                    parts.append(f"{{\\r\\fs{size}\\c{ASS_WHITE}}}{token}")
            events.append(
                f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Caption,,0,0,0,,"
                + " ".join(parts)
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(head + events) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# SFX cue mapping
# --------------------------------------------------------------------------- #
CUE_RULES: list[tuple[str, list[dict]]] = [
    # Line 1 / ending loop: heavy coffin thud (never a crow/caw anywhere).
    (r"shake cam", [dict(name="coffin_thud", at=0.04, gain=0.85)]),
    (r"coffin thud loop", [dict(name="coffin_thud", at=0.12, gain=0.85),
                           dict(name="coffin_thud", at=0.60, gain=0.55)]),
    (r"sits on coffin", [dict(name="coffin_thud", at=0.16, gain=0.45)]),
    (r"eyes narrow", [dict(name="coffin_thud", at=0.06, gain=0.50)]),
    # William's conquest.
    (r"crown slams", [dict(name="crown_slam", at=0.30, gain=0.90)]),
    # Horse scene: galloping hooves + whinny.
    (r"horse leaps", [dict(name="horse_gallop", at=0.40, gain=0.85)]),
    # Burning town + chaotic funeral: fire bed with panicking crowd.
    (r"burning town", [dict(name="fire_crowd", at=0.0, gain=0.42, loop=True)]),
    (r"flames, coins", [dict(name="fire_crowd", at=0.0, gain=0.40, loop=True),
                        dict(name="coins", at=0.58, gain=0.78)]),
    # Deathbed candle.
    (r"candle snuffs", [dict(name="candle_snuff", at=0.55, gain=0.75)]),
    # Servants looting.
    (r"looting", [dict(name="coins", at=0.30, gain=0.32)]),
    # Climax.
    (r"green puff", [dict(name="burst_splat", at=0.34, gain=0.95),
                     dict(name="coffin_thud", at=0.02, gain=0.55)]),
    # Gold serif title reveal.
    (r"gold serif title", [dict(name="ui_whoosh", at=0.02, gain=0.40)]),
]


def build_cue_events(shots: list[dict]) -> list[dict]:
    """Timeline of every SFX cue, including scene-change transitions + BGM."""
    events: list[dict] = []
    prev_scene = None
    for shot in shots:
        hay = f"{shot['action']} | {shot['scene']} | {shot['text']}".lower()
        dur = shot["dur"]
        for pattern, cues in CUE_RULES:
            if not re.search(pattern, hay):
                continue
            for cue in cues:
                ev = dict(cue)
                ev["start"] = shot["start"] + float(cue.get("at", 0.0)) * dur
                if ev.get("loop"):
                    ev["duration"] = max(0.4, dur * (1 - float(cue.get("at", 0.0))) + 0.25)
                    ev["fade"] = 0.12
                events.append(ev)
        if prev_scene is not None and shot["scene"] != prev_scene:
            events.append({"name": "ui_whoosh", "start": max(0.0, shot["start"] - 0.06),
                           "gain": 0.35})
        prev_scene = shot["scene"]
    return events


# --------------------------------------------------------------------------- #
# Main build
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Self-test - fails fast before spending API quota or render minutes
# --------------------------------------------------------------------------- #
def selftest() -> int:
    """Validate every moving part without touching the network."""
    problems: list[str] = []
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))
        if not ok:
            problems.append(f"{name}: {detail}")

    # 1. ffmpeg + required filters
    try:
        exe = ffmpeg_exe()
        out = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True,
                             text=True, timeout=120).stdout
        missing = [f for f in ("ass", "loudnorm", "amix", "silenceremove")
                   if f" {f} " not in out]
        check("ffmpeg filters", not missing, f"missing {missing} ({exe})")
    except Exception as exc:
        check("ffmpeg filters", False, repr(exc))

    # 2. cairo / fonts
    try:
        import cairosvg  # noqa: F401
        shot = {"scene": "crypt", "subject": "bone", "action": "leans into frame",
                "dur": 2.0, "flags": sheet.parse_action("leans into frame")}
        img = sheet.render_frame(shot, 0.0, 0.5)
        check("vector frame render", img.size == (sheet.W, sheet.H), f"got {img.size}")
    except Exception as exc:
        check("vector frame render", False, repr(exc))

    # 3. Gemini request shape (client-side validation only, no network)
    try:
        from google.genai import types  # noqa: F401

        cfg, content = _build_request(types, "Self test line.", "Charon", "brisk", True)
        dump = cfg.model_dump(exclude_none=True)
        ok = bool(dump.get("speech_config", {})
                  .get("voice_config", {})
                  .get("prebuilt_voice_config", {})
                  .get("voice_name"))
        check("gemini request shape", ok, f"voice missing in {dump}")
        parts = content.model_dump(exclude_none=True)["parts"]
        check("style in speech_metadata (not in text)",
              parts[0].get("speech_metadata", {}).get("style") == "brisk"
              and "brisk" not in parts[0]["text"], str(parts))
    except Exception as exc:
        check("gemini request shape", False, repr(exc))

    # 4. SFX engine (all cues, CC0 loader or synth fallback)
    try:
        from sfx_mixer import ALL_CUES, get_sfx

        for cue in ALL_CUES:
            path = get_sfx(cue)
            assert path.exists() and path.stat().st_size > 1024, cue
        check("sfx cues", True, f"{len(ALL_CUES)} cues")
    except Exception as exc:
        check("sfx cues", False, repr(exc))

    # 5. captions: build an ASS file and confirm libass accepts it
    try:
        words = [{"word": w, "start": 0.2 + i * 0.3, "end": 0.45 + i * 0.3}
                 for i, w in enumerate(["DON'T", "PUSH!", "He's", "going", "to", "BURST!"])]
        ass = DIST / "selftest.ass"
        make_ass(words, ass, 2.2)
        exe = ffmpeg_exe()
        proc = subprocess.run(
            [exe, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=black:s=1080x1920:d=3",
             "-vf", f"ass={ass.relative_to(ROOT)}", "-frames:v", "24",
             "-f", "null", "-"], capture_output=True, text=True, timeout=180)
        check("libass captions", proc.returncode == 0, proc.stderr[-300:])
        ass.unlink(missing_ok=True)
    except Exception as exc:
        check("libass captions", False, repr(exc))

    print("\nSELF-TEST")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:38s} {detail if not ok else ''}")
    if problems:
        print(f"\n{len(problems)} problem(s) found:\n  " + "\n  ".join(problems))
        return 1
    print("\nAll checks passed - safe to render.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Bone & Pip Shorts renderer")
    ap.add_argument("--mode", choices=["test", "full"], default="test")
    ap.add_argument("--script", default="scripts/ep001-bone-pip-short.txt")
    ap.add_argument("--compare-line3", default="false")
    ap.add_argument("--selftest", action="store_true",
                    help="validate ffmpeg/cairo/gemini shape/sfx/captions, then exit")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    os.chdir(ROOT)
    DIST.mkdir(exist_ok=True)
    started = time.time()

    meta, rows = parse_script(ROOT / args.script)
    if args.mode == "test":
        rows = rows[:7]
    log(f"Episode: {meta.get('title', 'untitled')} | mode={args.mode} | lines={len(rows)}")

    # ---------------- 0. optional grain texture (never required) ----------------
    try:
        import cf_images

        tex = cf_images.get_texture(allow_network=bool(os.getenv("CF_API_TOKEN")))
        sheet.set_texture(tex)
        log(f"stage texture: {tex.name}")
    except Exception as exc:  # texture is decorative only
        log(f"stage texture skipped ({exc})")

    # ---------------- 1. voice ----------------
    shots, voice_pcm = assemble_timeline(rows)
    total_dur = len(voice_pcm) / RATE
    voice_wav = DIST / "voice_full.wav"
    write_pcm(voice_wav, voice_pcm)
    serialisable = [{**s, "flags": sorted(s["flags"])} for s in shots]
    (DIST / "shots.json").write_text(json.dumps(serialisable, indent=2), encoding="utf-8")
    log(f"voice_full.wav: {total_dur:.2f}s")

    # ---------------- 2. captions ----------------
    words = transcribe_words(voice_wav)
    (DIST / "words.json").write_text(json.dumps(words, indent=2), encoding="utf-8")
    make_ass(words, DIST / "captions.ass", total_dur)
    log(f"captions.ass: {len(words)} words")

    # ---------------- 3. sfx + mastering ----------------
    events = build_cue_events(shots)
    events.append({"name": "bgm", "start": 0.0, "gain": 0.14, "loop": True,
                   "duration": total_dur, "fade": 0.25})
    sfx_wav = DIST / "sfx.wav"
    mix_timeline(events, total_dur, sfx_wav)
    log(f"sfx.wav: {len(events)} cues")

    final_audio = DIST / "final_audio.wav"
    run([ffmpeg_exe(), "-y", "-i", voice_wav, "-i", sfx_wav,
         "-filter_complex",
         "[0:a][1:a]amix=inputs=2:duration=first:weights=1.0 1.15:normalize=0,"
         "loudnorm=I=-14:TP=-1.5:LRA=9[a]",
         "-map", "[a]", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", final_audio])

    # ---------------- 4. frames -> x264 ----------------
    out_mp4 = DIST / ("bone_and_pip_test.mp4" if args.mode == "test" else "bone_and_pip_full.mp4")
    total_frames = int(math.ceil(total_dur * FPS))
    cmd = [ffmpeg_exe(), "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sheet.W}x{sheet.H}",
           "-r", str(FPS), "-i", "-",
           "-i", final_audio,
           "-vf", "ass=dist/captions.ass",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-g", "48",
           "-c:a", "aac", "-b:a", "192k", "-shortest",
           "-movflags", "+faststart", out_mp4]
    log(f"rendering {total_frames} frames @ {FPS}fps -> {out_mp4.name}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)

    starts = [s["start"] for s in shots]
    t_frame0 = time.time()
    try:
        for n in range(total_frames):
            t = n / FPS
            k = 0
            for i, st in enumerate(starts):
                if t >= st:
                    k = i
                else:
                    break
            shot = shots[k]
            p = min(1.0, max(0.0, (t - shot["start"]) / max(0.05, shot["dur"])))
            frame = sheet.render_frame(shot, t, p)
            proc.stdin.write(frame.tobytes())
            if n % 48 == 0:
                el = time.time() - t_frame0
                rate = (n + 1) / el if el else 0
                log(f"  frame {n:5d}/{total_frames}  ({rate:5.1f} fps, "
                    f"~{(total_frames - n) / max(rate, 0.01):4.0f}s left)")
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed ({rc}):\n{err[-2500:]}")

    # ---------------- 5. optional line-3 comparison ----------------
    if str(args.compare_line3).lower() in ("1", "true", "yes") and len(rows) >= 3:
        cmp_dir = DIST / "line3_compare"
        cmp_dir.mkdir(exist_ok=True)
        line3 = rows[2].pop("text")
        manifest = []
        for voice_name in ("Charon", "Fenrir"):
            if os.getenv("BONE_PIP_MOCK_TTS") == "1" or not os.getenv("GEMINI_API_KEY"):
                log(f"compare-line3: skipping {voice_name} (no GEMINI_API_KEY / mock mode)")
                continue
            raw, mime, _model = _gemini_synthesize(line3, voice_name, rows[2]["style"],
                                                   os.environ["GEMINI_API_KEY"])
            wav = cmp_dir / f"line3_{voice_name.lower()}.wav"
            _decode_to_wav(raw, mime, wav)
            manifest.append({"voice": voice_name, "file": wav.name,
                             "style": rows[2]["style"], "text": line3,
                             "duration": round(wav.stat().st_size and
                                               len(read_pcm(wav)) / RATE, 3)})
        (cmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                               encoding="utf-8")
        sheet.render_frame_to_file({**shots[2], "flags": set(shots[2]["flags"])},
                                    shots[2]["start"] + 0.4, 0.5,
                                    cmp_dir / "line3_frame.png")
        log(f"line3_compare/: {len(manifest)} voice variants")

    log(f"DONE {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) in "
        f"{time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
