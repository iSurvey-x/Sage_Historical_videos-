# Bone & Pip Studio

Automated **9:16 (1080×1920) dark-history Shorts** pipeline for the *Bone & Pip* channel.

Everything on screen is authored as **locked vector rigs** and rasterised with
CairoSVG + Pillow, then encoded with FFmpeg. There are **no AI image slideshows
and no static loops** — every character is a rig with joints, moods and pose
parameters that is re-posed for every single frame, which is what keeps the
channel inside YouTube Partner Programme "original content" rules.

```
voice (Gemini TTS) ─┐
                    ├─► timeline ─► Whisper words ─► captions.ass ─┐
SFX (CC0 / synth) ──┘                                             ├─► FFmpeg ─► MP4
                       vector rigs ─► 24fps frames ───────────────┘
```

---

## 1. Security & repository rules

* **Never** hardcode or commit API keys, tokens or secrets — not in code, not in
  the workflow YAML, not in `.env` files, not in commit messages.
* `.gitignore` already excludes `.cache/`, `dist/`, `__pycache__/`, `*.wav`,
  `*.mp4`, `.env`.
* Secrets are only ever read from environment variables at runtime.
* All TTS WAVs (`.cache/tts/`) and SFX WAVs (`.cache/sfx/`) are cached by
  **SHA-256 hash**, so reruns never spend API quota twice.

### GitHub Secrets

**Settings → Secrets and variables → Actions → New repository secret**

| Secret | Required | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | **Required** | Gemini TTS voice generation (`gemini-3.8-flash-tts`, voices Charon / Puck). |
| `CF_ACCOUNT_ID` | Optional | Cloudflare Workers AI account id for the subtle stage texture cache. |
| `CF_API_TOKEN` | Optional | Cloudflare Workers AI token. If either Cloudflare secret is missing, `scripts/cf_images.py` silently uses its local FFmpeg/NumPy grain fallback. |

---

## 2. Visual direction (locked character sheets)

All scenes render programmatically at 1080×1920 — `scripts/character_sheet.py`.

**Stage & atmosphere (@cryothum reference)**
`#0A0B0E` radial dark background · animated dot-matrix starfield · horizontal
dashed floor baseline (`stroke-dasharray="18 14"`) · blurred overhead spotlight
cone · amber pill location/year badges (`ENGLAND · 1066`, `FRANCE · 1087`, …) ·
soft outer Gaussian rim glow (`feGaussianBlur` + `feMerge`) so no silhouette
looks flat · vignette · drifting dust motes.

**BONE — narrator**
White skeleton (ribcage, spine, pelvis, clavicle, finger bones), glowing amber
eyes (`#FACC15`), black top hat with a gold band. Poses: `idle`, `talk`,
`cackle`, `lean`, `present`, `narrow`, `sit`, `point`.

**PIP — gravedigger**
White capsule silhouette with dark belt + amber buckle, gravedigger cap,
panic / starstruck / measuring / gulp mouth states, sweat drops, tilted
iron-and-wood shovel prop.

**KING WILLIAM**
Grayish-white vertically shaded silhouette (`#F1F5F9 → #CBD5E1`) with outer
glow, flowing crimson royal robe (`#DC2626 → #7F1D1D`) with gold hem and collar
trim, an **ornate circular gold sealer clasp** (`#FACC15`/`#B45309` ring, 8
pearl studs, crimson centre stone) fastening the collar, and a **detailed
5-point medieval gold crown** with ruby + pearl accents (never a floating
3-triangle icon). Moods: regal brows, shock (raised brows + open mouth), dead.

**THE WARHORSE**
Anatomical rearing silhouette in obsidian (`#0F141D`) with a charcoal rim-light
stroke (`#7C8BA3`) so it never melts into the dark background, **white almond
animal eye** with dark pupil, arched spiky mane, flowing tail, **pale hooves**
(`#F1F5F9`) on both hind and raised forelegs, **red royal caparison** with
scalloped hem, red girth/breastplate/bridle straps with **gold buckles**
(`#FACC15`) and a **high-pommel medieval war saddle** (the visual payoff for the
saddle slam), plus dust puffs under the hooves and a warm fire backlight.

**Props & VFX**
Stone coffin that strains, jitters and **cracks** with a **green gas puff**
(`#84CC16`) at the climax · flickering layered fire + rising embers · candle
with flame and snuff-to-smoke animation · flying coins · looting servants ·
screaming landowner · subtle camera shake on Line 1.

---

## 3. Voice, whisper sync & situational SFX

**Voice (`scripts/runner_build.py`)**
* `google-genai>=2.25.0`, `genai.Client(http_options={"api_version": "v1beta"})`.
* Model: `gemini-3.8-flash-tts` (override with `GEMINI_TTS_MODEL`).
* BONE = **Charon** (brisk, theatrical dark-history narrator, sharp comedic
  timing). PIP = **Puck** (panicked, breathless gravedigger).
* **API rule:** style direction is *never* written into the spoken text. It is
  passed on the content part as
  `{"text": "...", "speech_metadata": {"style": style, "voice": voice}}`, so the
  model can never read a style instruction aloud.
* Inline script tags (`<chuckle>`, `<cackle>`, `<gasp>`, `<long pause>`) are
  stripped from the spoken text; `<long pause>` inserts 0.55 s of real silence,
  other tags a short breath.
* Dead air is trimmed with FFmpeg `silenceremove` (head and tail, via
  `areverse`), lines are stitched with tight **0.14 s** gaps.
* `--compare-line3 true` renders Line 3 in both **Charon** and **Fenrir** into
  `dist/line3_compare/` (WAVs + manifest + reference frame).

**SFX (`scripts/sfx_mixer.py`)**
Each cue loads an optional CC0 `assets/sfx/<name>.wav` (SHA-256 cached) or falls
back to a **deterministic NumPy synthesised cue**, so a build never fails on a
missing asset.

| Cue | Where it fires |
| --- | --- |
| `coffin_thud` | Line 1 + ending loop + push/sit beats (never a crow or caw anywhere) |
| `horse_gallop` | horse scene — galloping hooves + whinny |
| `fire_crowd` | burning town + chaotic funeral — fire bed + distant panicking crowd |
| `crown_slam` | William's conquest — heavy metallic crown slam |
| `candle_snuff` | deathbed — breath + poof |
| `coins` | cash payout mid-funeral (and a light clatter while servants loot) |
| `burst_splat` | climax burst |
| `ui_whoosh` | every scene-change transition |
| `bgm` | looped dark ambient bed at 0.14 gain |

Voice + SFX + BGM are mixed and mastered with
`loudnorm=I=-14:TP=-1.5:LRA=9` (YouTube Shorts target).

---

## 4. Captions & title (ASS + Whisper)

* `openai-whisper` (`base`, `word_timestamps=True`) transcribes
  `dist/voice_full.wav` → `dist/words.json`.
* `dist/captions.ass` (1080×1920):
  * **borderless** — outline only, no opaque box, **no speaker labels**;
  * 2–4 words per block (3-word chunks, never split across a long silence);
  * `Nunito` Bold 82 px, thick 6 px dark outline, auto-shrunk for long blocks;
  * **true word-by-word highlight**: only the spoken word turns
    `#FFD60A` (`&H000AD6FF&`) with a 108 % pop, the rest stay white
    (`&H00FFFFFF&`);
  * danger words (`BURST, FIRE, DEAD, SCREAMS, STOLE, STRIPPED, SLAMS, PUSH,
    PUSHED, JUMPS`) highlight in crimson `#FF3B30` (`&H00303BFF&`);
  * floating **gold serif title** `WILLIAM` (`#F5C542` / `&H0042C5F5&`,
    Georgia → Liberation Serif) at top-centre from `0:00:00.50` to `0:00:02.50`,
    plus a second, vector-drawn `WILLIAM / THE KING WHO BURST` reveal on the
    Line 3 script cue.
* The workflow installs `fonts-nunito` + `fonts-liberation` and aliases
  `Georgia → Liberation Serif` so text is identical on every runner.

---

## 5. Running it

### GitHub Actions (recommended)

1. Add `GEMINI_API_KEY` under **Settings → Secrets and variables → Actions**.
2. **Actions → Bone & Pip Episode Builder → Run workflow**.
3. Run **`mode=test`** first (default). It renders **Lines 1–7** — the coffin,
   Bone, the gold title, **William's crown slam**, Pip's starstruck beat, Bone's
   side-eye and the **warhorse leap** — so the upgraded William / Warhorse
   designs, captions and SFX can be validated in ~2 minutes before committing to
   a full render.
4. Inspect the uploaded artifact, then run **`mode=full`** for the complete
   ~60 s Short.

Inputs: `mode` (`test` / `full`), `script_path`
(default `scripts/ep001-bone-pip-short.txt`), `compare_line3` (`true` to export
Charon vs Fenrir for Line 3).

The workflow is manual-only and never publishes to YouTube automatically.

### Local

```bash
pip install "google-genai>=2.25.0" cairosvg pillow numpy
pip install openai-whisper            # optional locally, required in CI
export GEMINI_API_KEY=...             # never commit this

python scripts/runner_build.py --mode test
python scripts/runner_build.py --mode full
python scripts/runner_build.py --mode full --compare-line3 true

# QA helpers
python scripts/character_sheet.py --qa dist/qa     # 19-shot design contact sheet
python scripts/sfx_mixer.py --qa                   # cue table + peaks/levels
python scripts/cf_images.py --offline              # darks texture, no network

# Layout-only dry run (mock voices, never publish):
BONE_PIP_MOCK_TTS=1 python scripts/runner_build.py --mode test
```

Environment flags:

| Variable | Meaning |
| --- | --- |
| `GEMINI_API_KEY` | Required for real voices. |
| `GEMINI_TTS_MODEL` | Override the TTS model (default `gemini-3.8-flash-tts`). |
| `BONE_PIP_TTS_SPEED` | Voice pace multiplier (pitch-preserving `atempo`). `1.0` raw, **`1.14` default**, `1.25` very fast, `1.35` hyper. Also selectable in the Actions UI as the `tts_speed` input. |
| `BONE_PIP_MOCK_TTS=1` | Local layout QA only — sine-tone "voices". |
| `BONE_PIP_REQUIRE_WHISPER=1` | Fail loudly if Whisper is unavailable (set in CI). |

### Optional CC0 sound effects

Drop CC0/CC-BY WAVs into `assets/sfx/` named exactly:
`coffin_thud.wav`, `horse_gallop.wav`, `fire_crowd.wav`, `crown_slam.wav`,
`burst_splat.wav`, `coins.wav`, `candle_snuff.wav`, `ui_whoosh.wav`, `bgm.wav`.
Missing files fall back to the built-in synthesiser. Check each asset's licence
and attribution terms before shipping it.

---

## 6. Output

* `dist/bone_and_pip_test.mp4` / `dist/bone_and_pip_full.mp4`
  — 1080×1920, 24 fps, `libx264 -crf 18`, `yuv420p`, AAC 192 kbps, faststart,
  burned-in captions.
* `dist/words.json`, `dist/captions.ass`, `dist/shots.json`
* `dist/line3_compare/` (when requested)

## 6b. Troubleshooting

The workflow runs `python scripts/runner_build.py --selftest` **before** rendering.
It validates, in ~10 seconds and without using any API quota:

| Check | Catches |
| --- | --- |
| `ffmpeg filters` | missing `ass` / `loudnorm` / `amix` / `silenceremove` |
| `vector frame render` | cairo missing, SVG rig errors |
| `gemini request shape` | SDK changes to `SpeechMetadata` / `SpeechConfig` |
| `style in speech_metadata` | style accidentally leaking into spoken text |
| `sfx cues` | SFX synth or CC0 asset failures |
| `libass captions` | ASS syntax / font problems |

Voice wiring rules the SDK enforces (they broke a build once, so they are pinned
by the self-test):

* the **voice** (`Charon`, `Puck`, `Fenrir`, …) goes in
  `GenerateContentConfig.speech_config.voice_config.prebuilt_voice_config.voice_name`;
* the **style** goes in `Part.speech_metadata.style` — `SpeechMetadata` accepts
  only `speaker` and `style`, never `voice`;
* `response_modalities=["AUDIO"]` is required for TTS calls;
* if `gemini-3.8-flash-tts` is unavailable the runner automatically falls back to
  `gemini-2.5-flash-preview-tts` → `gemini-2.5-pro-preview-tts` (override with
  `GEMINI_TTS_MODEL`).

## 7. Repository layout

| Path | Purpose |
| --- | --- |
| `scripts/ep001-bone-pip-short.txt` | Episode 001 script (dialogue + `[scene \| subject \| action]` cues). |
| `scripts/character_sheet.py` | Locked SVG rigs + stage + per-frame renderer. |
| `scripts/sfx_mixer.py` | CC0 loader, NumPy synth fallbacks, timeline mixer. |
| `scripts/runner_build.py` | TTS, timeline, Whisper captions, SFX, frames, FFmpeg encode. |
| `scripts/cf_images.py` | Optional Cloudflare texture helper with FFmpeg/NumPy fallback. |
| `.github/workflows/sage-episode.yml` | Manual `test` / `full` build workflow. |
| `assets/sfx/` | Optional CC0 WAV drop-in folder. |

## 8. Writing the next episode

Copy `scripts/ep001-bone-pip-short.txt`, keep the exact line format:

```
SPEAKER (style direction): Spoken text with optional <tags>. [scene | subject | action]
```

* `scene` ∈ `crypt`, `throne room`, `burning town`, `dark chamber`, `funeral street`
* `subject` ∈ `bone`, `pip`, `william`, `servants`, `angry man`, `coffin`, `gravedigger`
* `action` drives pose/VFX/SFX flags — `shake cam`, `leans forward`, `crown slams`,
  `horse leaps`, `candle snuffs out`, `cackles`, `looting`, `flames, coins`,
  `measuring`, `gulp`, `eyes narrow`, `green puff`, `sits on coffin`,
  `coffin thud loop`, `floating gold serif title: …`

Then run the workflow with the new `script_path`.
