"""Optional Cloudflare Workers AI texture helper with a hard local fallback.

The stage is fully vector, so this module is a *nice to have*: it produces a
subtle dark grain/paper texture that ``character_sheet.set_texture()`` can blend
over the baked stage at very low opacity.

* Secrets are read from the environment only: ``CF_ACCOUNT_ID``, ``CF_API_TOKEN``.
  When they are absent (or the request fails) we fall back to an FFmpeg lavfi
  generated dark texture, and finally to a pure NumPy deterministic grain.
* Every result is cached by SHA-256 of (model + prompt) inside ``.cache/img/``,
  so a rerun never spends Workers AI quota twice.

CLI:
    python scripts/cf_images.py                # generate + print the path
    python scripts/cf_images.py --out dist/stage_texture.png
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "img"

CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
DEFAULT_PROMPT = ("deep charcoal black aged stone and paper texture, subtle film grain, "
                  "dark vignette, cinematic, no text, no lettering, no characters")
TEXTURE_VERSION = "v1"
SIZE = (1080, 1920)


def _ffmpeg() -> str | None:
    from shutil import which

    found = which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def cache_key(prompt: str, model: str = CF_MODEL) -> str:
    return hashlib.sha256(f"{TEXTURE_VERSION}|{model}|{prompt}".encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Cloudflare Workers AI
# --------------------------------------------------------------------------- #
def _cloudflare(prompt: str, out: Path, account: str, token: str) -> bool:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{CF_MODEL}"
    body = json.dumps({
        "prompt": prompt,
        "steps": 4,
        "width": 768,
        "height": 1344,
    }).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json, image/png",
    })
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
            content_type = response.headers.get("Content-Type", "")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[texture] Cloudflare request failed ({exc}); using local fallback", flush=True)
        return False

    if content_type.startswith("image/"):
        out.write_bytes(payload)
        return True
    try:
        data = json.loads(payload.decode("utf-8"))
        encoded = (data.get("result") or {}).get("image")
        if not encoded:
            raise ValueError("no result.image in response")
        out.write_bytes(base64.b64decode(encoded))
        return True
    except Exception as exc:
        print(f"[texture] unexpected Cloudflare payload ({exc}); using local fallback", flush=True)
        return False


# --------------------------------------------------------------------------- #
# Local fallbacks
# --------------------------------------------------------------------------- #
def _ffmpeg_fallback(out: Path) -> bool:
    """Dark charcoal gradient with animated-looking grain, via lavfi."""
    exe = _ffmpeg()
    if not exe:
        return False
    w, h = SIZE
    vf = (f"gradients=s={w}x{h}:c0=0x0A0B0E:c1=0x161B23:x0=0:y0=0:x1=0:y1={h},"
          f"format=gray,noise=alls=7:allf=u,"
          f"gblur=sigma=0.6")
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "lavfi", "-i", vf, "-frames:v", "1", str(out)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode == 0 and out.exists() and out.stat().st_size > 1024:
            return True
        print(f"[texture] ffmpeg fallback failed: {proc.stderr[-300:]}", flush=True)
    except Exception as exc:
        print(f"[texture] ffmpeg fallback error: {exc}", flush=True)
    return False


def _numpy_fallback(out: Path) -> bool:
    """Deterministic grain + vignette, no external dependencies."""
    from PIL import Image, ImageFilter

    w, h = SIZE
    seed = int(hashlib.sha256(f"{TEXTURE_VERSION}|grain".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(seed)

    yy = np.linspace(-1.0, 1.0, h)[:, None]
    xx = np.linspace(-1.0, 1.0, w)[None, :]
    vignette = np.clip(1.0 - 0.55 * (xx ** 2 + yy ** 2), 0.25, 1.0)
    grain = rng.normal(0.0, 3.2, (h, w))
    base = 12.0 * vignette + grain
    rgb = np.stack([
        np.clip(base + 1.0, 0, 255),
        np.clip(base + 2.0, 0, 255),
        np.clip(base + 5.0, 0, 255),
    ], axis=-1).astype(np.uint8)
    Image.fromarray(rgb, "RGB").filter(ImageFilter.GaussianBlur(0.5)).save(out)
    return True


def get_texture(prompt: str = DEFAULT_PROMPT, out: Path | None = None,
                allow_network: bool = True) -> Path:
    """Return a cached dark texture PNG path (Cloudflare -> FFmpeg -> NumPy)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = cache_key(prompt)
    cached = CACHE / f"{key}.png"
    if cached.exists() and cached.stat().st_size > 1024:
        return cached

    account = os.getenv("CF_ACCOUNT_ID")
    token = os.getenv("CF_API_TOKEN")
    made = False
    if allow_network and account and token:
        made = _cloudflare(prompt, cached, account, token)
        if made:
            print("[texture] Cloudflare Workers AI texture cached", flush=True)
    if not made:
        made = _ffmpeg_fallback(cached)
    if not made:
        made = _numpy_fallback(cached)

    if out is not None and made:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(cached.read_bytes())
    return cached


def main() -> int:
    ap = argparse.ArgumentParser(description="Optional stage texture helper")
    ap.add_argument("--out", default=None, help="copy the cached texture here")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--offline", action="store_true", help="skip Cloudflare entirely")
    args = ap.parse_args()
    path = get_texture(args.prompt, Path(args.out) if args.out else None,
                       allow_network=not args.offline)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
