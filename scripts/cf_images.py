"""Optional Cloudflare Workers AI texture helper with a local fallback."""
from pathlib import Path
import base64, json, os, urllib.request
from PIL import Image, ImageDraw, ImageFilter
import random

def make_texture(output_path, prompt="dark aged parchment and charcoal cinematic texture"):
    output=Path(output_path); output.parent.mkdir(parents=True,exist_ok=True)
    account=os.getenv("CF_ACCOUNT_ID"); token=os.getenv("CF_API_TOKEN")
    if account and token:
        url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/black-forest-labs/flux-1-schnell"
        body=json.dumps({"prompt":prompt+"; no text, no lettering, vertical cinematic background"}).encode()
        req=urllib.request.Request(url,data=body,headers={"Authorization":f"Bearer {token}","Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req,timeout=90) as response:
                payload=json.loads(response.read().decode())
            encoded=payload.get("result",{}).get("image")
            if encoded:
                output.write_bytes(base64.b64decode(encoded)); return str(output)
        except Exception as exc:
            print(f"Cloudflare texture request failed; using local fallback: {exc}")
    random.seed(42)
    im=Image.new("RGB",(1080,1920),(34,29,27))
    pix=im.load()
    for y in range(im.height):
        for x in range(im.width):
            grain=random.randint(-8,8)
            vignette=int(28*((x-540)**2/540**2+(y-960)**2/960**2)/2)
            v=max(0,min(255,34+grain-vignette))
            pix[x,y]=(v, max(0,v-5), max(0,v-7))
    draw=ImageDraw.Draw(im,"RGBA")
    for _ in range(90):
        x=random.randrange(1080); y=random.randrange(1920)
        draw.ellipse((x,y,x+random.randrange(2,9),y+random.randrange(2,9)),fill=(180,135,76,random.randrange(8,35)))
    im=im.filter(ImageFilter.GaussianBlur(1.2))
    im.save(output)
    return str(output)
