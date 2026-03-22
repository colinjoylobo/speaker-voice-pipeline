#!/usr/bin/env python3
"""
Rhea Voice Pipeline — Extract, clean, and enhance any speaker's voice.

Chains every tool in the Rhea toolkit into one intelligent pipeline:
  yt-dlp → Demucs → pyannote → Whisper → MossFormer2 → Resemblyzer → SpeechScore

Usage:
  # YouTube → interactive speaker selection → clean clips
  python rhea_pipeline.py "https://youtube.com/watch?v=..." -o output/

  # Local file, auto-select speaker, full enhancement
  python rhea_pipeline.py podcast.wav --speaker SPEAKER_01 --enhance

  # Match by reference voice clip
  python rhea_pipeline.py interview.wav --reference my_voice.wav --enhance --upscale

  # Batch YouTube, extract all speakers, full pipeline
  python rhea_pipeline.py URL1 URL2 --all-speakers --enhance --score

  # Quick mode — diarize + cut only, skip all AI processing
  python rhea_pipeline.py audio.wav --speaker SPEAKER_01 --quick
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# ─── Resolve tools path ──────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
RHEA_DIR = SCRIPT_DIR.parent
TOOLS_DIR = RHEA_DIR / "tools" / "ClearerVoice-Studio"

if TOOLS_DIR.exists():
    sys.path.insert(0, str(TOOLS_DIR))

# ─── Optional dependency probing ─────────────────────────────────────────────

_HAVE = {}

def _probe(name, import_fn):
    try:
        import_fn()
        _HAVE[name] = True
    except ImportError:
        _HAVE[name] = False

_probe("demucs",     lambda: __import__("demucs"))
_probe("pyannote",   lambda: __import__("pyannote.audio"))
_probe("whisper",    lambda: __import__("whisper"))
_probe("clearvoice", lambda: __import__("clearvoice"))
_probe("resemblyzer",lambda: __import__("resemblyzer"))
_probe("pydub",      lambda: __import__("pydub"))

try:
    _speechscore_dir = str(TOOLS_DIR / "speechscore")
    if _speechscore_dir not in sys.path:
        sys.path.insert(0, _speechscore_dir)
    from speechscore import SpeechScore as _SS
    _HAVE["speechscore"] = True
except Exception:
    _HAVE["speechscore"] = False


# ═══════════════════════════════════════════════════════════════════════════════
#  LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

class C:
    """ANSI colors."""
    B  = "\033[1m"
    D  = "\033[2m"
    G  = "\033[92m"
    Y  = "\033[93m"
    R  = "\033[91m"
    CY = "\033[96m"
    M  = "\033[95m"
    X  = "\033[0m"

_step_n = 0

def log(msg, prefix="→", color=""):
    print(f"  {color}{prefix}{C.X if color else ''} {msg}")

def step(title, subtitle=""):
    global _step_n
    _step_n += 1
    bar = "━" * 56
    sub = f"\n  {C.D}{subtitle}{C.X}" if subtitle else ""
    print(f"\n  {C.CY}{bar}{C.X}")
    print(f"  {C.B}Step {_step_n}: {title}{C.X}{sub}")
    print(f"  {C.CY}{bar}{C.X}")

def skip(what, reason):
    log(f"Skipping {what} — {reason}", prefix="⊘", color=C.Y)

def done(msg):
    log(msg, prefix="✓", color=C.G)

def fail(msg):
    log(msg, prefix="✗", color=C.R)

def dur(secs):
    m, s = divmod(int(secs), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s" if m else f"{s}s"


# ═══════════════════════════════════════════════════════════════════════════════
#  DEVICE
# ═══════════════════════════════════════════════════════════════════════════════

def detect_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — ACQUIRE AUDIO
# ═══════════════════════════════════════════════════════════════════════════════

def is_url(s):
    return s.startswith(("http://", "https://", "www."))


def acquire(source, work_dir):
    """Download or locate source audio.  Returns (wav_path, title)."""
    if is_url(source):
        return _download_yt(source, work_dir)

    src = Path(source).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Not found: {source}")

    title = src.stem
    wav_path = work_dir / f"{title}.wav"

    if not wav_path.exists():
        if src.suffix.lower() == ".wav":
            wav_path.symlink_to(src)
            log(f"Linked: {wav_path}")
        else:
            log(f"Converting {src.suffix} → WAV …")
            subprocess.run([
                "ffmpeg", "-i", str(src),
                str(wav_path), "-y", "-loglevel", "error"
            ], check=True)
    else:
        log(f"Cached: {wav_path}")

    return str(wav_path), title


def _download_yt(url, work_dir):
    log(f"Downloading: {url}")
    r = subprocess.run(["yt-dlp", "--get-title", "--no-warnings", url],
                       capture_output=True, text=True)
    title = r.stdout.strip() or "video"
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)[:80]
    log(f"Title: {title}")

    wav = str(work_dir / f"{safe}.wav")
    if os.path.exists(wav):
        log(f"Cached: {wav}")
        return wav, safe

    subprocess.run([
        "yt-dlp", "-x", "--audio-format", "wav", "--audio-quality", "0",
        "-o", wav, "--no-warnings", url
    ], check=True)

    if not os.path.exists(wav):
        for f in work_dir.glob(f"{safe}*"):
            if f.suffix == ".wav":
                wav = str(f); break

    done(f"Saved: {wav}")
    return wav, safe


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — CLEAN (Demucs)
# ═══════════════════════════════════════════════════════════════════════════════

def clean_audio(wav_path, work_dir, device):
    """Strip background music via Demucs.  Returns path to vocals."""
    demucs_dir = work_dir / "demucs_output"
    stem = Path(wav_path).stem
    vocals = demucs_dir / "htdemucs" / stem / "vocals.wav"

    if vocals.exists():
        log(f"Cached: {vocals}")
        return str(vocals)

    dev = "cuda" if device.type == "cuda" else "cpu"   # Demucs doesn't support MPS
    log(f"Running Demucs ({dev}) …")
    subprocess.run([
        sys.executable, "-m", "demucs",
        "--two-stems=vocals", "-o", str(demucs_dir),
        "--device", dev, wav_path
    ], check=True)

    done(f"Vocals: {vocals}")
    return str(vocals)


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — DIARIZE (pyannote)
# ═══════════════════════════════════════════════════════════════════════════════

def diarize(wav_path, work_dir, hf_token, device):
    """Speaker diarization → [{start, end, speaker}, …]"""
    cache = work_dir / "diarization.json"
    if cache.exists():
        log(f"Cached: {cache}")
        with open(cache) as f:
            return json.load(f)

    from pyannote.audio import Pipeline as PP
    pipe = PP.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)

    try:
        pipe.to(device)
        log(f"Device: {device}")
    except Exception:
        log("GPU failed, using CPU")

    result = pipe(wav_path)
    ann = getattr(result, "speaker_diarization", result)

    segs = [{"start": round(t.start, 3), "end": round(t.end, 3), "speaker": s}
            for t, _, s in ann.itertracks(yield_label=True)]

    with open(cache, "w") as f:
        json.dump(segs, f, indent=2)

    speakers = sorted(set(s["speaker"] for s in segs))
    done(f"{len(speakers)} speakers, {len(segs)} segments")
    return segs


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — TRANSCRIBE (Whisper / YT captions)
# ═══════════════════════════════════════════════════════════════════════════════

def transcribe(wav_path, work_dir, model_size="small", url=None, yt_captions=False):
    """Transcription → [{start, end, text}, …]"""
    cache = work_dir / "transcript.json"
    if cache.exists():
        log(f"Cached: {cache}")
        with open(cache) as f:
            return json.load(f)

    segs = None
    if yt_captions and url:
        segs = _yt_captions(url, work_dir)

    if segs is None:
        import whisper
        log(f"Transcribing (Whisper {model_size}) …")
        model = whisper.load_model(model_size)
        r = model.transcribe(wav_path, word_timestamps=True)
        segs = [{"start": round(s["start"], 3), "end": round(s["end"], 3),
                 "text": s["text"].strip()} for s in r["segments"]]

    with open(cache, "w") as f:
        json.dump(segs, f, indent=2)

    done(f"{len(segs)} segments transcribed")
    return segs


def _yt_captions(url, work_dir):
    log("Fetching YouTube captions …")
    sub = str(work_dir / "yt_subs")
    subprocess.run([
        "yt-dlp", "--write-auto-sub", "--sub-lang", "en,hi",
        "--sub-format", "json3", "--skip-download",
        "-o", sub, "--no-warnings", url
    ], capture_output=True, text=True)

    for ext in [".en.json3", ".hi.json3", ".json3"]:
        path = sub + ext
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            segs = []
            for ev in data.get("events", []):
                if "segs" not in ev:
                    continue
                text = "".join(s.get("utf8", "") for s in ev["segs"]).strip()
                if not text:
                    continue
                ms = ev.get("tStartMs", 0)
                d  = ev.get("dDurationMs", 0)
                segs.append({"start": round(ms/1000, 3),
                             "end": round((ms+d)/1000, 3), "text": text})
            done(f"{len(segs)} caption segments")
            return segs

    log("No YouTube captions found", prefix="!", color=C.Y)
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — ALIGN transcript ↔ speakers
# ═══════════════════════════════════════════════════════════════════════════════

def align(transcript, diarization):
    aligned = []
    for t in transcript:
        best_spk, best_ov = "UNKNOWN", 0
        for d in diarization:
            ov = max(0, min(t["end"], d["end"]) - max(t["start"], d["start"]))
            if ov > best_ov:
                best_ov = ov
                best_spk = d["speaker"]
        aligned.append({"start": t["start"], "end": t["end"],
                        "text": t["text"], "speaker": best_spk})
    return aligned


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — SELECT SPEAKER
# ═══════════════════════════════════════════════════════════════════════════════

def select_speaker(aligned, diarization, auto=None, all_spk=False):
    """Show speaker stats, return list of chosen speaker IDs."""
    stats = {}
    for s in diarization:
        spk = s["speaker"]
        if spk not in stats:
            stats[spk] = {"dur": 0.0, "quotes": []}
        stats[spk]["dur"] += s["end"] - s["start"]

    for s in aligned:
        spk = s["speaker"]
        if spk in stats and len(stats[spk]["quotes"]) < 5:
            stats[spk]["quotes"].append(s["text"])

    print(f"\n  {'─'*56}")
    print(f"  {C.B}SPEAKERS FOUND{C.X}")
    print(f"  {'─'*56}")

    ordered = sorted(stats.items())
    for i, (spk, info) in enumerate(ordered):
        print(f"\n  {C.G}[{i}]{C.X} {C.B}{spk}{C.X}  ({dur(info['dur'])})")
        for q in info["quotes"]:
            preview = q[:90] + "…" if len(q) > 90 else q
            print(f"      {C.D}\"{preview}\"{C.X}")

    print(f"\n  {'─'*56}")

    names = [spk for spk, _ in ordered]

    if all_spk:
        log(f"Extracting all {len(names)} speakers")
        return names

    if auto:
        if auto in names:
            log(f"Auto-selected: {auto}")
            return [auto]
        raise ValueError(f"Speaker '{auto}' not found. Available: {names}")

    while True:
        choice = input(f"\n  Select speaker [0-{len(names)-1}] or name: ").strip()
        if choice.isdigit() and 0 <= int(choice) < len(names):
            return [names[int(choice)]]
        if choice in names:
            return [choice]
        print("  Invalid. Try again.")


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 7 — SEPARATE SPEAKERS (ClearVoice MossFormer2_SS)
# ═══════════════════════════════════════════════════════════════════════════════

def separate(wav_path, work_dir):
    """2-speaker separation → [stream1_path, stream2_path]"""
    s1 = work_dir / "separated_s1.wav"
    s2 = work_dir / "separated_s2.wav"

    if s1.exists() and s2.exists():
        log(f"Cached: {s1.name}, {s2.name}")
        return [str(s1), str(s2)]

    from clearvoice import ClearVoice
    cv = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"])
    out = cv(input_path=wav_path, online_write=False)
    cv.write(out, output_path=str(work_dir / "separated.wav"))

    streams = sorted(str(f) for f in work_dir.glob("separated_s*.wav"))
    done(f"Separated into {len(streams)} streams")
    return streams


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 8 — IDENTIFY SPEAKER STREAM (Resemblyzer)
# ═══════════════════════════════════════════════════════════════════════════════

def identify_stream(streams, speaker, diarization, source_wav, reference=None):
    """Match target speaker to one of the separated streams via voice embedding."""
    from resemblyzer import VoiceEncoder, preprocess_wav

    encoder = VoiceEncoder()

    # Build reference embedding
    if reference and os.path.exists(reference):
        log(f"Reference clip: {reference}")
        ref_embed = encoder.embed_utterance(preprocess_wav(reference))
    else:
        # Synthesise reference from diarization segments
        log(f"Building reference from {speaker} segments …")
        audio, sr = sf.read(source_wav)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        segs = sorted([s for s in diarization if s["speaker"] == speaker],
                       key=lambda s: s["end"] - s["start"], reverse=True)
        chunks, total = [], 0.0
        for s in segs:
            if total > 30:
                break
            chunks.append(audio[int(s["start"]*sr):int(s["end"]*sr)])
            total += s["end"] - s["start"]

        if not chunks:
            log("No reference segments, picking first stream", prefix="!", color=C.Y)
            return streams[0]

        ref_embed = encoder.embed_utterance(np.concatenate(chunks))

    # Score each stream
    best, best_score = None, -1
    for path in streams:
        if not os.path.exists(path):
            continue
        wav = preprocess_wav(path)
        embs = []
        chunk_sz = 16000 * 10
        for i in range(0, min(len(wav), chunk_sz * 10), chunk_sz):
            c = wav[i:i+chunk_sz]
            if len(c) >= 16000:
                embs.append(encoder.embed_utterance(c))
        if embs:
            avg = np.mean(embs, axis=0)
            score = float(np.dot(ref_embed, avg) /
                          (np.linalg.norm(ref_embed) * np.linalg.norm(avg)))
            log(f"{os.path.basename(path)}: similarity = {score:.4f}")
            if score > best_score:
                best_score, best = score, path

    if best:
        done(f"Match: {os.path.basename(best)} ({best_score:.4f})")
    return best or streams[0]


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 9 — ENHANCE (ClearVoice MossFormer2_SE)
# ═══════════════════════════════════════════════════════════════════════════════

def enhance(wav_path, work_dir, model="MossFormer2_SE_48K"):
    """Speech enhancement / denoising."""
    out = work_dir / "enhanced.wav"
    if out.exists():
        log(f"Cached: {out}")
        return str(out)

    from clearvoice import ClearVoice
    cv = ClearVoice(task="speech_enhancement", model_names=[model])
    result = cv(input_path=wav_path, online_write=False)
    cv.write(result, output_path=str(out))

    done(f"Enhanced: {out}")
    return str(out)


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 10 — UPSCALE (ClearVoice MossFormer2_SR → 48 kHz)
# ═══════════════════════════════════════════════════════════════════════════════

def upscale(wav_path, work_dir):
    """Super-resolution → 48 kHz."""
    out = work_dir / "upscaled_48k.wav"
    if out.exists():
        log(f"Cached: {out}")
        return str(out)

    from clearvoice import ClearVoice
    cv = ClearVoice(task="speech_super_resolution", model_names=["MossFormer2_SR_48K"])
    result = cv(input_path=wav_path, online_write=False)
    cv.write(result, output_path=str(out))

    done(f"Upscaled to 48 kHz: {out}")
    return str(out)


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 11 — EXTRACT CLIPS
# ═══════════════════════════════════════════════════════════════════════════════

def extract_clips(audio_path, diarization, speaker, work_dir,
                  merge_gap=0.3, min_dur=0.5, pad=0.15):
    """Cut speaker segments, export combined + individual clips."""
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Time-scale compensation (enhanced audio may differ slightly)
    src_end = max(s["end"] for s in diarization) if diarization else 1
    time_scale = (len(audio) / sr) / src_end
    if abs(time_scale - 1.0) > 0.01:
        log(f"Time-scale adjustment: {time_scale:.4f}")

    # Filter → merge → trim
    segs = sorted([s for s in diarization if s["speaker"] == speaker],
                  key=lambda s: s["start"])
    if not segs:
        fail(f"No segments for {speaker}")
        return None, None

    merged = [segs[0].copy()]
    for s in segs[1:]:
        if s["start"] - merged[-1]["end"] < merge_gap:
            merged[-1]["end"] = s["end"]
        else:
            merged.append(s.copy())
    merged = [s for s in merged if (s["end"] - s["start"]) >= min_dur]

    log(f"{len(merged)} segments (merged from {len(segs)} raw)")

    # Cut
    clips_dir = work_dir / "clips" / speaker
    clips_dir.mkdir(parents=True, exist_ok=True)

    pad_n = int(pad * sr)
    silence = np.zeros(int(0.3 * sr))
    chunks = []

    for i, s in enumerate(merged):
        a = max(0, int(s["start"] * time_scale * sr) - pad_n)
        b = min(len(audio), int(s["end"] * time_scale * sr) + pad_n)
        chunk = audio[a:b]
        if len(chunk) == 0:
            continue
        sf.write(str(clips_dir / f"clip_{i:04d}.wav"), chunk, sr)
        chunks.append(chunk)
        chunks.append(silence)

    if not chunks:
        fail("No audio extracted")
        return None, None

    combined = np.concatenate(chunks)
    combined_path = work_dir / f"{speaker}_combined.wav"
    sf.write(str(combined_path), combined, sr)

    done(f"Combined: {combined_path} ({dur(len(combined)/sr)})")
    done(f"Clips: {clips_dir}/ ({len(merged)} files)")
    return str(combined_path), str(clips_dir)


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 12 — QUALITY SCORE (SpeechScore)
# ═══════════════════════════════════════════════════════════════════════════════

def score_quality(audio_path, work_dir):
    """Non-intrusive quality metrics."""
    from speechscore import SpeechScore

    log("Running DNSMOS + SRMR …")
    scorer = SpeechScore(["dnsmos", "srmr"])
    scores = scorer(test_path=audio_path)

    report = {"file": audio_path, "metrics": {}}
    for metric, val in scores.items():
        v = round(float(val), 4)
        report["metrics"][metric] = v
        log(f"  {metric}: {v}")

    rpt = work_dir / "quality_report.json"
    with open(rpt, "w") as f:
        json.dump(report, f, indent=2)

    done(f"Report: {rpt}")
    return report


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(source, args, idx=0, total=1):
    global _step_n
    _step_n = 0

    work_dir = Path(args.output) / (f"video_{idx+1}" if total > 1 else "run")
    work_dir.mkdir(parents=True, exist_ok=True)

    device = detect_device()
    t0 = time.time()

    do_clean    = args.clean    and _HAVE["demucs"]
    do_separate = args.enhance  and _HAVE["clearvoice"]
    do_enhance  = args.enhance  and _HAVE["clearvoice"]
    do_upscale  = args.upscale  and _HAVE["clearvoice"]
    do_score    = args.score    and _HAVE["speechscore"]

    # ── 1  Acquire ────────────────────────────────────────────────────────────
    step("Acquire Audio", "yt-dlp" if is_url(source) else "local file")
    wav_path, title = acquire(source, work_dir)
    audio = wav_path                        # "best audio so far" — flows through pipeline

    # ── 2  Clean ──────────────────────────────────────────────────────────────
    if do_clean:
        step("Remove Background Music", "Demucs — isolate vocals")
        audio = clean_audio(wav_path, work_dir, device)
    elif args.clean and not _HAVE["demucs"]:
        skip("Demucs", "not installed  →  pip install demucs")

    # ── 3  Diarize ────────────────────────────────────────────────────────────
    step("Speaker Diarization", "pyannote 3.1 — who speaks when")

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if not hf_token:
        try:
            from huggingface_hub import get_token
            hf_token = get_token()
        except Exception:
            pass
    if not hf_token:
        print(f"\n  {C.R}Error: HuggingFace token required for pyannote.{C.X}")
        print("  Set HF_TOKEN, pass --hf-token, or run: huggingface-cli login")
        sys.exit(1)

    diar = diarize(audio, work_dir, hf_token, device)

    # ── 4  Transcribe ─────────────────────────────────────────────────────────
    step("Transcription",
         f"Whisper {args.model}" + (" + YT captions" if args.yt_captions else ""))
    url = source if is_url(source) else None
    trans = transcribe(audio, work_dir, args.model, url, args.yt_captions)

    # ── 5  Align ──────────────────────────────────────────────────────────────
    step("Align Transcript ↔ Speakers")
    aligned = align(trans, diar)
    aligned_path = work_dir / "aligned.json"
    with open(aligned_path, "w") as f:
        json.dump(aligned, f, indent=2, ensure_ascii=False)
    done(f"Saved: {aligned_path}")

    # Also write a human-readable transcript
    txt_path = work_dir / "transcript.txt"
    with open(txt_path, "w") as f:
        for a in aligned:
            ts = f"[{dur(a['start'])} → {dur(a['end'])}]"
            f.write(f"{ts}  {a['speaker']}:  {a['text']}\n")
    done(f"Readable transcript: {txt_path}")

    # ── 6  Select Speaker ─────────────────────────────────────────────────────
    step("Speaker Selection")
    speakers = select_speaker(aligned, diar, auto=args.speaker, all_spk=args.all_speakers)

    # ── 7  Separate (global, once) ────────────────────────────────────────────
    streams = None
    n_speakers = len(set(s["speaker"] for s in diar))

    if do_separate:
        if n_speakers <= 3:
            step("Speaker Separation", "MossFormer2_SS_16K — split overlapping voices")
            sep_dir = work_dir / "separation"
            sep_dir.mkdir(exist_ok=True)
            streams = separate(audio, sep_dir)
        else:
            skip("Separation", f"{n_speakers} speakers (model handles 2, diarization will handle it)")

    # ── Per-speaker processing ────────────────────────────────────────────────
    results = []

    for speaker in speakers:
        spk_dir = work_dir / speaker
        spk_dir.mkdir(exist_ok=True)

        target = audio      # start from best global audio

        # 8  Identify stream
        if streams and len(streams) >= 2:
            step(f"Identify Stream — {speaker}",
                 "Resemblyzer — voice embedding match")
            if _HAVE["resemblyzer"]:
                target = identify_stream(
                    streams, speaker, diar, wav_path,
                    reference=args.reference
                ) or target
            else:
                skip("Resemblyzer", "not installed")

        # 9  Enhance
        if do_enhance:
            step(f"Enhance — {speaker}", "MossFormer2_SE_48K — denoise & clean")
            target = enhance(target, spk_dir)

        # 10  Upscale
        if do_upscale:
            step(f"Upscale — {speaker}", "MossFormer2_SR_48K → 48 kHz studio quality")
            target = upscale(target, spk_dir)

        # 11  Extract clips
        step(f"Extract Clips — {speaker}")
        combined, clips = extract_clips(target, diar, speaker, work_dir)

        # 12  Score
        quality = None
        if do_score and combined:
            step(f"Quality — {speaker}", "SpeechScore — DNSMOS, SRMR")
            quality = score_quality(combined, spk_dir)

        results.append({
            "speaker":  speaker,
            "combined": combined,
            "clips":    clips,
            "enhanced": target if target != audio else None,
            "quality":  quality,
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0

    print(f"\n  {'━'*56}")
    print(f"  {C.B}{C.G}PIPELINE COMPLETE{C.X}  —  {title}")
    print(f"  {'━'*56}")
    print(f"  Time        : {dur(elapsed)}")
    print(f"  Device      : {device}")
    print(f"  Steps run   : {_step_n}")

    unavail = [nice for mod, nice in [
        ("demucs","Demucs"), ("clearvoice","ClearVoice"),
        ("resemblyzer","Resemblyzer"), ("speechscore","SpeechScore")
    ] if not _HAVE.get(mod) and getattr(args, {
        "demucs":"clean", "clearvoice":"enhance",
        "resemblyzer":"enhance", "speechscore":"score"
    }.get(mod, ""), False)]

    if unavail:
        print(f"  Skipped     : {', '.join(unavail)} (not installed)")

    print(f"  Transcript  : {txt_path}")

    for r in results:
        print(f"\n  {C.B}{r['speaker']}{C.X}")
        if r["combined"]:
            print(f"    Combined  : {r['combined']}")
        if r["clips"]:
            print(f"    Clips     : {r['clips']}/")
        if r["enhanced"]:
            print(f"    Enhanced  : {r['enhanced']}")
        if r["quality"]:
            mets = "  ".join(f"{k}={v}" for k, v in r["quality"]["metrics"].items())
            print(f"    Quality   : {mets}")

    print(f"\n  {'━'*56}\n")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Rhea Voice Pipeline — Extract, clean, and enhance any speaker's voice",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  %(prog)s "https://youtube.com/watch?v=..."
  %(prog)s podcast.wav --speaker SPEAKER_01 --enhance
  %(prog)s interview.wav --reference voice.wav --enhance --upscale --score
  %(prog)s URL1 URL2 --all-speakers --enhance
  %(prog)s audio.wav --quick --speaker SPEAKER_01
        """)

    # Input / output
    p.add_argument("sources", nargs="+", help="YouTube URLs or audio file paths")
    p.add_argument("-o", "--output", default="./pipeline_output", help="Output dir")

    # Speaker
    p.add_argument("--speaker",   default=None, help="Auto-select (e.g. SPEAKER_01)")
    p.add_argument("--all-speakers", action="store_true", help="Extract every speaker")
    p.add_argument("--reference", default=None, help="Voice reference clip for auto-match")

    # Pipeline toggles
    p.add_argument("--clean",     action="store_true", default=True,
                   help="Strip background music with Demucs (default: on)")
    p.add_argument("--no-clean",  action="store_false", dest="clean")
    p.add_argument("--enhance",   action="store_true",
                   help="AI separation + enhancement (ClearVoice)")
    p.add_argument("--upscale",   action="store_true",
                   help="Super-resolution to 48 kHz")
    p.add_argument("--score",     action="store_true",
                   help="Run quality assessment (SpeechScore)")
    p.add_argument("--quick",     action="store_true",
                   help="Diarize + cut only — no AI processing")

    # Whisper
    p.add_argument("--model", default="small",
                   choices=["tiny","base","small","medium","large"],
                   help="Whisper model size")
    p.add_argument("--yt-captions", action="store_true",
                   help="Prefer YouTube captions over Whisper")

    # Auth
    p.add_argument("--hf-token", default=None, help="HuggingFace token")

    args = p.parse_args()

    if args.quick:
        args.clean = args.enhance = args.upscale = args.score = False

    # Banner
    dev = detect_device()
    mods = [k for k, v in _HAVE.items() if v]

    print(f"""
  {C.B}{'━'*56}
  RHEA VOICE PIPELINE
  {'━'*56}{C.X}
  Sources   : {len(args.sources)}
  Output    : {os.path.abspath(args.output)}
  Device    : {dev}
  Modules   : {', '.join(mods) or 'core only'}""")

    if args.enhance:
        chain = "Demucs → Separation → Enhancement"
        if args.upscale:
            chain += " → Upscale 48kHz"
        if args.score:
            chain += " → Quality Score"
        print(f"  {C.G}⚡ Full pipeline{C.X}  : {chain}")
    elif args.quick:
        print(f"  {C.Y}⚡ Quick mode{C.X}    : diarize + cut only")

    print()

    for i, source in enumerate(args.sources):
        if len(args.sources) > 1:
            print(f"\n  {'#'*56}")
            print(f"  Source {i+1}/{len(args.sources)}: {source}")
            print(f"  {'#'*56}")
        run_pipeline(source, args, i, len(args.sources))

    print(f"  {C.B}All done.{C.X}\n")


if __name__ == "__main__":
    main()
