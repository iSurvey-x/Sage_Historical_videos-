# Bone & Pip Studio

A reproducible, programmatic 9:16 dark-history Shorts pipeline. Characters and scenes are authored as SVG vector rigs, rasterized with CairoSVG/Pillow, animated by FFmpeg, captioned from Whisper word timestamps, and mixed with cached TTS/SFX. No generated still-image slideshow is used.

## Requirements

- Python 3.11+
- FFmpeg with `libx264`, `loudnorm`, `silenceremove`, and ASS subtitle support
- Cairo system library (`libcairo2` on Ubuntu)
- Python packages: `google-genai>=2.25.0`, `openai-whisper`, `cairosvg`, `pillow`, `numpy`

## GitHub Actions secrets

Open **Settings → Secrets and variables → Actions → New repository secret**.

- `GEMINI_API_KEY` — **Required** for Gemini text-to-speech.
- `CF_ACCOUNT_ID` — Optional Cloudflare account ID for the texture helper.
- `CF_API_TOKEN` — Optional Cloudflare Workers AI token. Used only when both Cloudflare secrets are present; otherwise the renderer uses its local dark texture fallback.

Never put credentials in source files, workflow YAML, commits, or `.env` files.

## Optional CC0 sound effects

Drop optional CC0 WAV files into `assets/sfx/` with these names: `coffin_thud.wav`, `horse_gallop.wav`, `fire_crowd.wav`, `crown_slam.wav`, `burst_splat.wav`, `coins.wav`, `candle_snuff.wav`, `ui_whoosh.wav`, `bgm.wav`. Each source is SHA-256 cached. Missing assets are replaced by deterministic synthesized cues. Check license and attribution terms before using any replacement audio.

## Run the workflow

1. Add `GEMINI_API_KEY` under **Settings → Secrets and variables → Actions**.
2. Open **Actions → Bone & Pip Episode Builder** and choose **Run workflow**.
3. Run `mode=test` first. This renders Lines 1–7 for QA of the vector characters, horse action, captions, and SFX.
4. Review the uploaded artifact, then run `mode=full` for the complete Short.

Inputs: `mode` (`test` or `full`), `script_path` (defaults to `scripts/ep001-bone-pip-short.txt`), and `compare_line3` (exports Charon and Fenrir variants).

## Local usage

```bash
python scripts/runner_build.py --mode test
python scripts/runner_build.py --mode full
python scripts/runner_build.py --mode full --compare-line3 true
```

Set `GEMINI_API_KEY` in the environment for live TTS. `BONE_PIP_MOCK_TTS=1` is intended only for local layout QA, never publishing.

## Output and pipeline

- 1080×1920, 24 fps, H.264 CRF 18, AAC audio.
- `.cache/tts/` and `.cache/sfx/` store SHA-256-addressed audio assets.
- Whisper `base` word timestamps are written to `dist/words.json`; ASS captions are written to `dist/captions.ass`.
- The workflow is manually dispatched and does not publish to YouTube automatically.
