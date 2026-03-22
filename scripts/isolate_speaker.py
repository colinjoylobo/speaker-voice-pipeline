#!/usr/bin/env python3
"""
Speaker Audio Isolator — Extract a specific speaker's audio from YouTube videos.

Pipeline:
  1. yt-dlp      → download audio
  2. pyannote    → speaker diarization (who speaks when)
  3. whisper     → transcription (what they say)
  4. align       → map transcript segments to speakers
  5. user picks  → interactive speaker selection
  6. ffmpeg      → cut & export speaker's audio

Usage:
  python3 isolate_speaker.py URL1 [URL2 ...] [-o OUTPUT_DIR] [--model small|medium|large]
  python3 isolate_speaker.py URL --speaker SPEAKER_01   # skip interactive selection
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import numpy as np

# ─── Helpers ───────────────────────────────────────────────────────────────────

def log(msg, prefix="→"):
    print(f"  {prefix} {msg}")

def log_step(n, msg):
    print(f"\n{'='*60}")
    print(f"  Step {n}: {msg}")
    print(f"{'='*60}")


# ─── Step 1: Download ─────────────────────────────────────────────────────────

def download_audio(url, output_dir):
    """Download audio from YouTube, return path to WAV file and video title."""
    log(f"Downloading: {url}")

    # Get title first
    result = subprocess.run(
        ["yt-dlp", "--get-title", "--no-warnings", url],
        capture_output=True, text=True
    )
    title = result.stdout.strip() or "video"
    safe_title = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)[:80]
    log(f"Title: {title}")

    wav_path = os.path.join(output_dir, f"{safe_title}.wav")

    if os.path.exists(wav_path):
        log(f"Already downloaded: {wav_path}")
        return wav_path, safe_title

    subprocess.run([
        "yt-dlp",
        "-x", "--audio-format", "wav",
        "--audio-quality", "0",
        "-o", wav_path,
        "--no-warnings",
        url
    ], check=True)

    # yt-dlp may add extension, find the actual file
    if not os.path.exists(wav_path):
        # Check with double extension
        for f in Path(output_dir).glob(f"{safe_title}*"):
            if f.suffix == ".wav":
                wav_path = str(f)
                break

    log(f"Saved: {wav_path}")
    return wav_path, safe_title


# ─── Step 2: Speaker Diarization ──────────────────────────────────────────────

def diarize(wav_path, hf_token):
    """Run pyannote speaker diarization, return list of {start, end, speaker}."""
    log("Running speaker diarization (pyannote)...")

    from pyannote.audio import Pipeline as PyannotePipeline

    pipeline = PyannotePipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token
    )

    # Use MPS if available
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    try:
        pipeline.to(device)
        log(f"Using device: {device}")
    except Exception:
        log("MPS failed, falling back to CPU")
        device = torch.device("cpu")

    result = pipeline(wav_path)

    # pyannote 3.x returns DiarizeOutput; extract the Annotation
    diarization = getattr(result, "speaker_diarization", result)

    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "speaker": speaker
        })

    speakers = set(s["speaker"] for s in segments)
    log(f"Found {len(speakers)} speakers: {', '.join(sorted(speakers))}")
    log(f"Total segments: {len(segments)}")
    return segments


# ─── Step 3a: YouTube Captions (fast alternative) ─────────────────────────────

def download_yt_captions(url, output_dir):
    """Download YouTube auto-captions as timestamped segments."""
    log("Fetching YouTube captions...")

    json_path = os.path.join(output_dir, "yt_subs.json")
    subtitle_path = os.path.join(output_dir, "yt_subs")

    # Download auto-generated captions in json3 format
    result = subprocess.run([
        "yt-dlp",
        "--write-auto-sub", "--sub-lang", "en,hi",
        "--sub-format", "json3",
        "--skip-download",
        "-o", subtitle_path,
        "--no-warnings",
        url
    ], capture_output=True, text=True)

    # Find the downloaded subtitle file
    for ext in [".en.json3", ".hi.json3", ".json3"]:
        candidate = subtitle_path + ext
        if os.path.exists(candidate):
            log(f"Found captions: {candidate}")
            with open(candidate) as f:
                data = json.load(f)

            segments = []
            for event in data.get("events", []):
                if "segs" not in event:
                    continue
                text = "".join(s.get("utf8", "") for s in event["segs"]).strip()
                if not text:
                    continue
                start_ms = event.get("tStartMs", 0)
                dur_ms = event.get("dDurationMs", 0)
                segments.append({
                    "start": round(start_ms / 1000, 3),
                    "end": round((start_ms + dur_ms) / 1000, 3),
                    "text": text
                })

            log(f"Got {len(segments)} caption segments")
            return segments

    log("No YouTube captions available, falling back to Whisper", prefix="!")
    return None


# ─── Step 3b: Transcription ───────────────────────────────────────────────────

def transcribe(wav_path, model_size="small"):
    """Run Whisper transcription, return list of {start, end, text}."""
    log(f"Transcribing with Whisper ({model_size})...")

    import whisper

    model = whisper.load_model(model_size)
    result = model.transcribe(wav_path, word_timestamps=True)

    segments = []
    for seg in result["segments"]:
        segments.append({
            "start": round(seg["start"], 3),
            "end": round(seg["end"], 3),
            "text": seg["text"].strip()
        })

    log(f"Transcribed {len(segments)} segments")
    return segments


# ─── Step 4: Align transcript with speakers ───────────────────────────────────

def align_transcript_with_speakers(transcript_segments, diarization_segments):
    """For each transcript segment, find the speaker with most overlap."""
    aligned = []

    for tseg in transcript_segments:
        t_start, t_end = tseg["start"], tseg["end"]
        best_speaker = "UNKNOWN"
        best_overlap = 0

        for dseg in diarization_segments:
            d_start, d_end = dseg["start"], dseg["end"]
            overlap = max(0, min(t_end, d_end) - max(t_start, d_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = dseg["speaker"]

        aligned.append({
            "start": t_start,
            "end": t_end,
            "text": tseg["text"],
            "speaker": best_speaker
        })

    return aligned


# ─── Step 5: Speaker preview ──────────────────────────────────────────────────

def show_speaker_preview(aligned_segments, diarization_segments):
    """Show summary per speaker with sample quotes and total speaking time."""
    speakers = {}

    # Compute total speaking time from diarization
    for seg in diarization_segments:
        spk = seg["speaker"]
        if spk not in speakers:
            speakers[spk] = {"duration": 0.0, "quotes": []}
        speakers[spk]["duration"] += seg["end"] - seg["start"]

    # Collect quotes
    for seg in aligned_segments:
        spk = seg["speaker"]
        if spk in speakers and len(speakers[spk]["quotes"]) < 5:
            speakers[spk]["quotes"].append(seg["text"])

    print(f"\n{'─'*60}")
    print(f"  SPEAKERS FOUND")
    print(f"{'─'*60}")

    for i, (spk, info) in enumerate(sorted(speakers.items())):
        mins = int(info["duration"] // 60)
        secs = int(info["duration"] % 60)
        print(f"\n  [{i}] {spk}  ({mins}m {secs}s of speech)")
        for q in info["quotes"]:
            preview = q[:100] + "..." if len(q) > 100 else q
            print(f"      \"{preview}\"")

    print(f"\n{'─'*60}")
    return sorted(speakers.keys())


# ─── Step 6: Extract speaker audio ────────────────────────────────────────────

def extract_speaker_audio(wav_path, diarization_segments, speaker, output_path,
                          merge_gap=0.3, min_duration=0.5, padding=0.1):
    """Cut all segments for a speaker from the original audio."""
    log(f"Extracting audio for {speaker}...")

    from pydub import AudioSegment

    audio = AudioSegment.from_wav(wav_path)

    # Filter segments for this speaker
    segs = [s for s in diarization_segments if s["speaker"] == speaker]
    segs.sort(key=lambda s: s["start"])

    if not segs:
        log(f"No segments found for {speaker}!", prefix="✗")
        return None

    # Merge segments with small gaps
    merged = [segs[0].copy()]
    for seg in segs[1:]:
        if seg["start"] - merged[-1]["end"] < merge_gap:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(seg.copy())

    # Filter short segments
    merged = [s for s in merged if (s["end"] - s["start"]) >= min_duration]

    log(f"Extracting {len(merged)} segments (merged from {len(segs)} raw)...")

    # Build combined audio
    combined = AudioSegment.empty()
    silence = AudioSegment.silent(duration=300)  # 300ms between clips

    clips_dir = os.path.join(os.path.dirname(output_path), "clips")
    os.makedirs(clips_dir, exist_ok=True)

    for i, seg in enumerate(merged):
        start_ms = max(0, int((seg["start"] - padding) * 1000))
        end_ms = min(len(audio), int((seg["end"] + padding) * 1000))
        clip = audio[start_ms:end_ms]

        # Save individual clip
        clip_name = f"{speaker}_clip_{i:04d}.wav"
        clip.export(os.path.join(clips_dir, clip_name), format="wav")

        if len(combined) > 0:
            combined += silence
        combined += clip

    combined.export(output_path, format="wav")

    total_secs = len(combined) / 1000
    mins = int(total_secs // 60)
    secs = int(total_secs % 60)
    log(f"Exported: {output_path} ({mins}m {secs}s)")
    log(f"Individual clips: {clips_dir}/ ({len(merged)} files)")
    return output_path


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def process_video(url, output_dir, model_size="small", auto_speaker=None,
                   hf_token=None, all_speakers=False, yt_captions=False):
    """Full pipeline for a single video."""
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Download
    log_step(1, "Download audio")
    wav_path, title = download_audio(url, output_dir)

    # Step 2: Diarize
    log_step(2, "Speaker diarization")
    cache_path = os.path.join(output_dir, f"{title}_diarization.json")
    if os.path.exists(cache_path):
        log(f"Loading cached diarization: {cache_path}")
        with open(cache_path) as f:
            diar_segments = json.load(f)
    else:
        diar_segments = diarize(wav_path, hf_token)
        with open(cache_path, "w") as f:
            json.dump(diar_segments, f, indent=2)
        log(f"Cached: {cache_path}")

    # Step 3: Transcribe
    log_step(3, "Transcription")
    trans_cache = os.path.join(output_dir, f"{title}_transcript.json")
    if os.path.exists(trans_cache):
        log(f"Loading cached transcript: {trans_cache}")
        with open(trans_cache) as f:
            trans_segments = json.load(f)
    else:
        trans_segments = None
        if yt_captions:
            trans_segments = download_yt_captions(url, output_dir)
        if trans_segments is None:
            trans_segments = transcribe(wav_path, model_size)
        with open(trans_cache, "w") as f:
            json.dump(trans_segments, f, indent=2)
        log(f"Cached: {trans_cache}")

    # Step 4: Align
    log_step(4, "Align transcript with speakers")
    aligned = align_transcript_with_speakers(trans_segments, diar_segments)

    # Save aligned transcript
    aligned_path = os.path.join(output_dir, f"{title}_aligned.json")
    with open(aligned_path, "w") as f:
        json.dump(aligned, f, indent=2, ensure_ascii=False)
    log(f"Saved aligned transcript: {aligned_path}")

    # Step 5: Speaker selection
    log_step(5, "Speaker selection")
    speaker_list = show_speaker_preview(aligned, diar_segments)

    if all_speakers:
        # Extract all speakers without prompting
        log(f"Extracting ALL {len(speaker_list)} speakers...")
        results = []
        for selected in speaker_list:
            log_step(6, f"Extract audio — {selected}")
            out_path = os.path.join(output_dir, f"{title}_{selected}.wav")
            extract_speaker_audio(wav_path, diar_segments, selected, out_path)
            results.append(out_path)

        print(f"\n{'='*60}")
        print(f"  DONE: {title}")
        for r in results:
            print(f"  Output: {r}")
        print(f"  Transcript: {aligned_path}")
        print(f"{'='*60}\n")
        return results

    if auto_speaker:
        if auto_speaker in speaker_list:
            selected = auto_speaker
        else:
            log(f"Speaker '{auto_speaker}' not found. Available: {speaker_list}", prefix="✗")
            return None
    else:
        while True:
            choice = input(f"\n  Select speaker [0-{len(speaker_list)-1}] or name (e.g. SPEAKER_01): ").strip()
            if choice.isdigit() and 0 <= int(choice) < len(speaker_list):
                selected = speaker_list[int(choice)]
                break
            elif choice in speaker_list:
                selected = choice
                break
            else:
                print(f"  Invalid choice. Try again.")

    log(f"Selected: {selected}")

    # Step 6: Extract
    log_step(6, "Extract audio")
    out_path = os.path.join(output_dir, f"{title}_{selected}.wav")
    extract_speaker_audio(wav_path, diar_segments, selected, out_path)

    print(f"\n{'='*60}")
    print(f"  DONE: {title}")
    print(f"  Combined: {out_path}")
    print(f"  Clips:    {output_dir}/clips/")
    print(f"  Transcript: {aligned_path}")
    print(f"{'='*60}\n")

    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Isolate a speaker's audio from YouTube videos"
    )
    parser.add_argument("urls", nargs="+", help="YouTube URLs")
    parser.add_argument("-o", "--output", default="./speaker_output",
                        help="Output directory (default: ./speaker_output)")
    parser.add_argument("--model", default="small", choices=["tiny", "base", "small", "medium", "large"],
                        help="Whisper model size (default: small)")
    parser.add_argument("--speaker", default=None,
                        help="Auto-select speaker (e.g. SPEAKER_01)")
    parser.add_argument("--all-speakers", action="store_true",
                        help="Extract ALL speakers (no interactive prompt)")
    parser.add_argument("--yt-captions", action="store_true",
                        help="Use YouTube captions instead of Whisper (much faster)")
    parser.add_argument("--hf-token", default=None,
                        help="HuggingFace token (or set HF_TOKEN env var)")

    args = parser.parse_args()

    # Get HF token
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if not hf_token:
        try:
            from huggingface_hub import get_token
            hf_token = get_token()
        except Exception:
            pass

    if not hf_token:
        print("Error: HuggingFace token required for pyannote diarization.")
        print("  Set HF_TOKEN env var, pass --hf-token, or run `huggingface-cli login`")
        sys.exit(1)

    output_base = os.path.abspath(args.output)
    os.makedirs(output_base, exist_ok=True)

    print(f"\n  Speaker Audio Isolator")
    print(f"  Videos: {len(args.urls)}")
    print(f"  Whisper model: {args.model}")
    print(f"  Output: {output_base}\n")

    results = []
    for i, url in enumerate(args.urls):
        print(f"\n{'#'*60}")
        print(f"  Video {i+1}/{len(args.urls)}: {url}")
        print(f"{'#'*60}")

        # Each video gets its own subdirectory
        video_dir = os.path.join(output_base, f"video_{i+1}")
        result = process_video(url, video_dir, args.model, args.speaker,
                               hf_token, args.all_speakers, args.yt_captions)
        results.append(result)

    print(f"\n{'#'*60}")
    print(f"  ALL DONE — {len([r for r in results if r])} / {len(args.urls)} videos processed")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
