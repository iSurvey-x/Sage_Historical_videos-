"""End-to-end Bone & Pip Shorts renderer."""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, wave, time, urllib.request, urllib.error
import numpy as np
from character_sheet import render_frame
from sfx_mixer import mix_timeline

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/".cache"/"tts"; DIST=ROOT/"dist"
RATE=24000

def run(cmd):
    subprocess.run([str(x) for x in cmd], check=True)

def parse_script(path):
    rows=[]
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        m=re.match(r"^(BONE|PIP) \((.*)\): (.*?) \[(.*?)\]",raw.strip())
        if m: rows.append({"speaker":m.group(1),"style":m.group(2),"text":m.group(3),"scene":m.group(4).split(";")[0].strip()})
    if not rows: raise ValueError("No valid BONE/PIP dialogue lines found in script.")
    return rows

def pcm_wav(data, path, rate=RATE):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes(data)

def tts_line(text, speaker, style, mock=False):
    # Versioned cache prevents old Gemini audio from being reused.
    voice="orpheus" if speaker=="BONE" else "luna"
    key=hashlib.sha256(f"cloudflare-aura1-v1|{speaker}|{voice}|{style}|{text}".encode()).hexdigest()
    out=CACHE/f"{key}.wav"
    if out.exists(): return out
    CACHE.mkdir(parents=True,exist_ok=True)
    if mock or os.getenv("BONE_PIP_MOCK_TTS")=="1":
        duration=max(1.0,len(text.split())*.32)
        t=np.arange(int(RATE*duration))/RATE
        data=(np.sin(2*np.pi*180*t)*np.exp(-t*.08)*1800).astype("<i2").tobytes()
        pcm_wav(data,out); return out

    account=os.getenv("CF_ACCOUNT_ID")
    token=os.getenv("CF_API_TOKEN")
    if not account or not token:
        raise RuntimeError("Cloudflare TTS needs CF_ACCOUNT_ID and CF_API_TOKEN GitHub Actions secrets.")
    endpoint=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/deepgram/aura-1"
    payload=json.dumps({"text":text,"speaker":voice,"encoding":"mp3"}).encode("utf-8")
    request=urllib.request.Request(endpoint,data=payload,headers={
        "Authorization":f"Bearer {token}",
        "Content-Type":"application/json",
        "Accept":"audio/mpeg"
    },method="POST")
    try:
        with urllib.request.urlopen(request,timeout=180) as response:
            audio=response.read()
            content_type=response.headers.get("Content-Type","")
    except urllib.error.HTTPError as exc:
        detail=exc.read().decode("utf-8","replace")
        raise RuntimeError(f"Cloudflare Aura TTS failed (HTTP {exc.code}): {detail[:1200]}") from exc
    if not audio:
        raise RuntimeError("Cloudflare Aura TTS returned an empty audio response.")
    # Cloudflare's REST endpoint returns MPEG audio; normalize it for the existing renderer.
    mp3=out.with_suffix(".mp3")
    mp3.write_bytes(audio)
    try:
        run(["ffmpeg","-y","-i",mp3,"-ac","1","-ar",str(RATE),"-c:a","pcm_s16le",out])
    except Exception:
        raise RuntimeError(f"Could not decode Cloudflare TTS response (Content-Type: {content_type}).")
    finally:
        if mp3.exists(): mp3.unlink()
    print(f"Cloudflare Aura voice generated: {speaker} / {voice}",flush=True)
    return out

def duration(path):
    with wave.open(str(path),"rb") as f: return f.getnframes()/f.getframerate()

def make_ass(words, out):
    def stamp(sec):
        h=int(sec//3600); m=int(sec%3600//60); s=sec%60
        return f"{h}:{m:02d}:{s:05.2f}"
    lines=["[Script Info]","ScriptType: v4.00+","PlayResX: 1080","PlayResY: 1920",
           "[V4+ Styles]","Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
           "Style: Default,DejaVu Sans,68,&H00FFFFFF,&H0000D7FF,&H00131313,&H99000000,-1,0,1,5,2,2,70,70,260,1",
           "[Events]","Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for w in words:
        token=str(w.get("word","")).strip()
        if token: lines.append(f"Dialogue: 0,{stamp(w['start'])},{stamp(w['end'])},Default,,0,0,0,,{token}")
    out.write_text("\n".join(lines),encoding="utf-8")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["test","full"],default="test")
    ap.add_argument("--script",default="scripts/ep001-bone-pip-short.txt")
    ap.add_argument("--compare-line3",default="false")
    args=ap.parse_args()
    os.chdir(ROOT); DIST.mkdir(exist_ok=True)
    rows=parse_script(args.script)
    if args.mode=="test": rows=rows[:7]
    audio=[]; images=[]; lengths=[]; total=0
    for i,row in enumerate(rows,1):
        print(f"Preparing dialogue {i}/{len(rows)} ({row['speaker']}).",flush=True)
        wav=tts_line(row["text"],row["speaker"],row["style"])
        d=duration(wav); audio.append(wav); lengths.append(d)
        img=DIST/f"scene_{i:02d}.png"
        render_frame(row["scene"],i,img)
        images.append(img); total+=d
    speech=DIST/"speech.wav"; concat=DIST/"speech_concat.txt"
    concat.write_text("".join(f"file '{p.resolve()}'\n" for p in audio))
    run(["ffmpeg","-y","-f","concat","-safe","0","-i",concat,"-c","copy",speech])
    segments=[]
    for i,(img,d) in enumerate(zip(images,lengths),1):
        seg=DIST/f"seg_{i:02d}.mp4"; segments.append(seg)
        run(["ffmpeg","-y","-loop","1","-i",img,"-t",f"{d:.3f}","-vf","scale=1080:1920,format=yuv420p","-r","24","-an","-c:v","libx264","-preset","veryfast","-crf","18",seg])
    listing=DIST/"video_concat.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in segments))
    rawvideo=DIST/"picture.mp4"
    run(["ffmpeg","-y","-f","concat","-safe","0","-i",listing,"-c","copy",rawvideo])
    import whisper
    model=whisper.load_model("base")
    result=model.transcribe(str(speech),word_timestamps=True,verbose=False)
    words=[w for seg in result.get("segments",[]) for w in seg.get("words",[])]
    (DIST/"words.json").write_text(json.dumps(words,indent=2))
    make_ass(words,DIST/"captions.ass")
    events=[]; offset=0
    for row,d in zip(rows,lengths):
        low=row["text"].lower()
        if "horse" in low or "jumps" in low: events.append(("horse_gallop",offset+.1,.7))
        if "coffin" in low or "push" in low or "burst" in low: events.append(("coffin_thud",offset+.2,.8))
        if "fire" in low or "torch" in low: events.append(("fire_crowd",offset+.1,.45))
        if "coins" in low or "cash" in low: events.append(("coins",offset+.2,.5))
        if "crown" in low: events.append(("crown_slam",offset+.1,.6))
        offset+=d
    sfx=DIST/"sfx.wav"; mix_timeline(events,total,sfx)
    final_audio=DIST/"final_audio.wav"
    run(["ffmpeg","-y","-i",speech,"-i",sfx,"-filter_complex","[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.65,loudnorm=I=-16:TP=-1.5:LRA=11[a]","-map","[a]",final_audio])
    out=DIST/("bone_and_pip_test.mp4" if args.mode=="test" else "bone_and_pip_full.mp4")
    run(["ffmpeg","-y","-i",rawvideo,"-i",final_audio,"-vf",f"subtitles={str((DIST/'captions.ass').resolve())}","-c:v","libx264","-preset","medium","-crf","18","-c:a","aac","-b:a","192k","-shortest",out])
    if str(args.compare_line3).lower()=="true" and len(rows)>=3:
        compare=DIST/"line3_compare"; compare.mkdir(exist_ok=True)
        for variant in ("charon","fenrir"):
            render_frame(rows[2]["scene"],3,compare/f"{variant}.png",variant)
    print(f"Rendered {out} ({len(rows)} dialogue lines).")
if __name__=="__main__": main()
