"""End-to-end Bone & Pip Shorts renderer."""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, wave, time
import numpy as np
from character_sheet import render_frame
from sfx_mixer import mix_timeline

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/".cache"/"tts"; DIST=ROOT/"dist"
RATE=24000
_LAST_TTS_REQUEST=0.0
TTS_MIN_INTERVAL=float(os.getenv("GEMINI_TTS_MIN_INTERVAL","22"))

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
    global _LAST_TTS_REQUEST
    key=hashlib.sha256(f"v2|{speaker}|{style}|{text}".encode()).hexdigest()
    out=CACHE/f"{key}.wav"
    if out.exists(): return out
    CACHE.mkdir(parents=True,exist_ok=True)
    if mock or os.getenv("BONE_PIP_MOCK_TTS")=="1":
        duration=max(1.0,len(text.split())*.32)
        t=np.arange(int(RATE*duration))/RATE
        data=(np.sin(2*np.pi*180*t)*np.exp(-t*.08)*1800).astype("<i2").tobytes()
        pcm_wav(data,out); return out
    api=os.getenv("GEMINI_API_KEY")
    if not api: raise RuntimeError("GEMINI_API_KEY is missing.")
    from google import genai
    from google.genai import types
    client=genai.Client(api_key=api,http_options={"api_version":"v1beta"})
    prompt=f"Read this line as {speaker}. Delivery: {style}. Natural expressive storytelling. Text: {text}"
    last_error=None
    for attempt in range(5):
        wait=TTS_MIN_INTERVAL-(time.monotonic()-_LAST_TTS_REQUEST)
        if wait>0:
            print(f"Gemini TTS pacing: waiting {wait:.1f}s before next request.",flush=True)
            time.sleep(wait)
        _LAST_TTS_REQUEST=time.monotonic()
        try:
            response=client.models.generate_content(
                model=os.getenv("GEMINI_TTS_MODEL","gemini-2.5-flash-preview-tts"),
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore" if speaker=="BONE" else "Puck")
                        )
                    )
                )
            )
            parts=response.candidates[0].content.parts
            audio=next((p.inline_data.data for p in parts if p.inline_data and p.inline_data.data),None)
            if not audio: raise RuntimeError("Gemini returned no audio data.")
            pcm_wav(audio,out)
            return out
        except Exception as exc:
            last_error=exc
            message=str(exc).lower()
            is_quota=("429" in message or "resource_exhausted" in message or "quota" in message)
            if not is_quota or attempt==4:
                raise
            delay=45*(attempt+1)
            print(f"Gemini TTS quota limit reached. Retrying in {delay}s (attempt {attempt+2}/5).",flush=True)
            time.sleep(delay)
    raise last_error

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
