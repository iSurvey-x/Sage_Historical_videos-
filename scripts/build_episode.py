#!/usr/bin/env python3
"""Build a vertical SAGE episode from JSON using Gemini TTS + Gemini image generation."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "assets/sage/sage-character-sheet.png"
OUT = ROOT / "output"
TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
VOICE_BY_SPEAKER = {"SAGE": "Charon", "MONK": "Puck"}

def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

def safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()

def require_tools() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing. Add it under GitHub Actions secrets.")
    if not ASSET.exists():
        raise FileNotFoundError(f"Missing SAGE character sheet: {ASSET}")
    for tool in ("ffmpeg", "ffprobe"):
        if subprocess.run(["which", tool], capture_output=True).returncode != 0:
            raise RuntimeError(f"{tool} is not installed.")

def generate_tts(client: genai.Client, scene: dict, index: int, work: Path) -> Path:
    """Generate speech using the documented Gemini REST generateContent payload."""
    import base64
    import requests

    speaker = str(scene.get("speaker", "SAGE")).upper()
    voice = VOICE_BY_SPEAKER.get(speaker, "Charon")
    text = str(scene["text"]).strip()
    style = str(scene.get("style", "Clear, engaging historical narration."))

    # For generateContent TTS, delivery guidance belongs in the text prompt.
    # speech_metadata annotations are supported by the Interactions API, not
    # by the generateContent Part schema.
    prompt_text = (
        "Read the following narration aloud. " + style +
        "\n\nNarration:\n" + text
    )
    api_key = os.environ["GEMINI_API_KEY"]
    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        + f"models/{TTS_MODEL}:generateContent"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}
                }
            },
        },
    }
    response = requests.post(
        url,
        params={"key": api_key},
        json=payload,
        timeout=180,
    )
    if not response.ok:
        raise RuntimeError(
            f"Gemini TTS request failed ({response.status_code}): "
            f"{response.text[:2000]}"
        )
    data = response.json()
    audio_b64 = None
    for candidate in data.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or {}
            if inline.get("data"):
                audio_b64 = inline["data"]
                break
        if audio_b64:
            break
    if not audio_b64:
        raise RuntimeError(
            f"Gemini returned no audio for scene {index}: "
            f"{json.dumps(data)[:2000]}"
        )
    audio = base64.b64decode(audio_b64)
    path = work / f"voice-{index:02d}.wav"
    path.write_bytes(audio)
    return path

def generate_scene_image(scene: dict, index: int, work: Path) -> Path:
    """Generate a scene illustration with Cloudflare Workers AI FLUX.1 Schnell."""
    import base64
    import requests

    if not os.getenv("CLOUDFLARE_ACCOUNT_ID") or not os.getenv("CLOUDFLARE_API_TOKEN"):
        raise RuntimeError(
            "Cloudflare credentials missing. Add CLOUDFLARE_ACCOUNT_ID and "
            "CLOUDFLARE_API_TOKEN to GitHub Actions secrets."
        )

    prompt = (
        "Vertical 9:16 premium 2D illustrated frame for a dark-comedy historical "
        "storytelling animation. Recurring narrator SAGE: an intelligent ancient "
        "raven with charcoal-black feathers, subtle midnight-blue highlights, "
        "large expressive amber-gold eyes, a distinctive three-feather crest swept "
        "backwards, short curved black beak, compact body, dramatic personality, "
        "wearing a red royal cloak with gold trim and a round crown medallion. "
        "Keep SAGE visually consistent whenever he appears. "
        "Visual style: bold clean ink outlines, warm parchment and sepia palette, "
        "bronze and burgundy accents, expressive storybook illustration, cinematic "
        "lighting, readable composition. No text, captions, lettering, watermark "
        "or graphic gore. Scene: "
        + str(scene.get("visual_prompt", "A medieval castle interior."))
    )
    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        + os.environ["CLOUDFLARE_ACCOUNT_ID"]
        + "/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    response = requests.post(
        url,
        headers={
            "Authorization": "Bearer " + os.environ["CLOUDFLARE_API_TOKEN"],
            "Content-Type": "application/json",
        },
        json={"prompt": prompt, "steps": 8},
        timeout=300,
    )
    if not response.ok:
        raise RuntimeError(
            f"Cloudflare image request failed ({response.status_code}): "
            f"{response.text[:2000]}"
        )
    data = response.json()
    image_b64 = (data.get("result") or {}).get("image")
    if not image_b64:
        raise RuntimeError(
            "Cloudflare returned no image data: " + json.dumps(data)[:2000]
        )
    path = work / f"scene-{index:02d}.jpg"
    path.write_bytes(base64.b64decode(image_b64))
    return path

def make_srt(scene_data: list[tuple[Path, str]], output: Path) -> None:
    """Create sentence-level captions using measured WAV durations."""
    def duration(path: Path) -> float:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    def stamp(seconds: float) -> str:
        ms = int(round(seconds * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"
    cursor = 0.0
    blocks = []
    n = 1
    for audio, text in scene_data:
        dur = duration(audio)
        # Break into short readable chunks; timing is proportional to word count.
        words = text.split()
        chunks = []
        for start in range(0, len(words), 7):
            chunks.append(" ".join(words[start:start+7]))
        weights = [max(1, len(c.split())) for c in chunks]
        total = sum(weights)
        for chunk, weight in zip(chunks, weights):
            span = dur * weight / total
            blocks.append(f"{n}\n{stamp(cursor)} --> {stamp(cursor + span)}\n{chunk}\n")
            cursor += span
            n += 1
    output.write_text("\n".join(blocks), encoding="utf-8")

def build_video(images: list[Path], audio_files: list[Path], srt: Path, final: Path, work: Path) -> None:
    concat_audio = work / "audio-list.txt"
    concat_audio.write_text("".join(f"file '{p.resolve()}'\n" for p in audio_files), encoding="utf-8")
    full_audio = work / "narration.wav"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_audio), "-c", "copy", str(full_audio)])

    # Create a per-scene video segment with a subtle slow zoom and consistent 1080x1920 framing.
    segments = []
    for i, img in enumerate(images):
        audio = audio_files[i]
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(audio)
        ], text=True).strip()
        duration = max(1.0, float(probe))
        segment = work / f"segment-{i:02d}.mp4"
        frames = max(30, int(duration * 30))
        vf = (
            "scale=1200:2134:force_original_aspect_ratio=increase,"
            "crop=1080:1920,"
            f"zoompan=z='min(zoom+0.0005,1.06)':d={frames}:s=1080x1920:fps=30,"
            "setsar=1"
        )
        run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(img), "-i", str(audio),
            "-t", f"{duration:.3f}", "-vf", vf, "-r", "30",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(segment)
        ])
        segments.append(segment)

    segment_list = work / "segments.txt"
    segment_list.write_text("".join(f"file '{p.resolve()}'\n" for p in segments), encoding="utf-8")
    silent = work / "picture-and-audio.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(segment_list), "-c", "copy", str(silent)])
    # Re-encode with readable white captions and dark outline.
    subtitle_filter = f"subtitles={srt.as_posix()}:force_style='FontName=DejaVu Sans,FontSize=15,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00101010,BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV=110'"
    run([
        "ffmpeg", "-y", "-i", str(silent), "-vf", subtitle_filter,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "copy", "-movflags", "+faststart", str(final)
    ])

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", required=True, help="Path to episode JSON")
    args = parser.parse_args()
    episode_path = Path(args.episode)
    if not episode_path.is_absolute():
        episode_path = ROOT / episode_path
    if not episode_path.exists():
        raise FileNotFoundError(f"Episode file not found: {episode_path}")
    require_tools()
    episode = json.loads(episode_path.read_text(encoding="utf-8"))
    scenes = episode.get("scenes", [])
    if not scenes:
        raise ValueError("Episode JSON must contain a non-empty scenes array.")
    OUT.mkdir(exist_ok=True)
    work = OUT / safe_name(episode.get("episode_id", "episode"))
    work.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    audio_files, images, caption_data = [], [], []
    for i, scene in enumerate(scenes, start=1):
        if not str(scene.get("text", "")).strip():
            raise ValueError(f"Scene {i} has no narration text.")
        print(f"Generating voice for scene {i}/{len(scenes)}...")
        audio = generate_tts(client, scene, i, work)
        print(f"Generating illustration for scene {i}/{len(scenes)}...")
        image = generate_scene_image(scene, i, work)
        audio_files.append(audio)
        images.append(image)
        caption_data.append((audio, str(scene["text"]).strip()))

    srt = work / "captions.srt"
    make_srt(caption_data, srt)
    final = OUT / f"{safe_name(episode.get('episode_id', 'sage-episode'))}.mp4"
    build_video(images, audio_files, srt, final, work)
    print(f"\nSUCCESS: {final}")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nBUILD FAILED: {exc}", file=sys.stderr)
        raise
