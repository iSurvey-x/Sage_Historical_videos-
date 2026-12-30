# SAGE Historical Videos

A GitHub Actions starter pipeline for producing vertical SAGE history videos.

## What this starter does

- Reads an episode JSON file.
- Generates narration audio with Gemini 3.8 Flash TTS.
- Generates one illustrated 9:16 scene per episode beat using Gemini image generation, with the SAGE character sheet supplied as a visual reference.
- Builds a vertical MP4 with slow camera movement and burned-in subtitles.
- Uploads the finished MP4 and intermediate assets as a GitHub Actions artifact.

**Important:** image generation and TTS consume API quota and may incur charges depending on your Google AI account and model access. The workflow does not publish videos to YouTube or TikTok.

## Repository setup

1. Keep this repository **private**.
2. In GitHub, open **Settings → Secrets and variables → Actions**.
3. Confirm the secret is named exactly `GEMINI_API_KEY`. Never put the key in a file or commit it.
4. Upload this starter ZIP's contents to the repository root, preserving the folder structure.
5. Run **Actions → SAGE Episode Builder → Run workflow**.
6. Enter an episode filename such as `ep001-kings-who-died.json`.
7. Download the workflow artifact named `sage-episode-output`.

## SAGE reference asset

`assets/sage/sage-character-sheet.png` is the master visual reference. The scene generator includes it as a reference image in each generation request and instructs the model to preserve the raven's charcoal feathers, amber eyes, swept-back crest, red royal cloak, gold trim and crown medallion.

The reference sheet is not itself an animation rig or transparent sprite. Each scene is a separately generated illustration. Exact character consistency can vary between generations, so review the output before publishing.

## Episode format

Create a JSON file in `episodes/`. See `episodes/ep001-kings-who-died.json` for a working example.

Each scene contains:
- `speaker`: `SAGE` or `MONK`
- `text`: the exact words to speak
- `style`: how the voice should perform the line
- `visual_prompt`: what should appear in the illustration

The script deliberately keeps spoken words separate from visual directions. Anything in `visual_prompt` is not read aloud.

## Models and configuration

Default models:
- TTS: `gemini-3.8-flash-tts`
- Scene images: `gemini-3.1-flash-image`

You can override them in **Settings → Secrets and variables → Actions → Variables**:
- `GEMINI_TTS_MODEL`
- `GEMINI_IMAGE_MODEL`

If the image model is not enabled for your API key, the run will fail at scene generation with Google's returned error. Check model access and billing in Google AI Studio, or use a compatible image model available to your project.

## Local development

Python 3.11+ and FFmpeg are required.

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
python scripts/build_episode.py --episode episodes/ep001-kings-who-died.json
```

Do not commit `.env`, API keys, generated private material, or unreviewed outputs.
