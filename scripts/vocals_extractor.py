import os
import sys
from collections import defaultdict
import soundfile as sf
import numpy as np

# =========================================
# 🔧 CONFIGURATION
# =========================================
_RHEA_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FILE    = os.path.join(_RHEA_DIR, "source_audio.wav")
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
OUTPUT_FOLDER = os.path.join(_RHEA_DIR, "output")
# =========================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

if not os.path.exists(INPUT_FILE):
    print(f"❌ File not found: {INPUT_FILE}")
    sys.exit()

# =========================================
# STEP 1 — Convert to WAV if needed
# =========================================
if INPUT_FILE.lower().endswith(".wav"):
    RAW_AUDIO = INPUT_FILE
    print(f"\n📂 STEP 1: Input is already WAV — skipping conversion.")
else:
    RAW_AUDIO = os.path.join(OUTPUT_FOLDER, "podcast_raw.wav")
    print("\n📂 STEP 1: Converting to WAV...")
    import subprocess
    ret = subprocess.run(["ffmpeg", "-y", "-i", INPUT_FILE, RAW_AUDIO]).returncode
    if ret != 0 or not os.path.exists(RAW_AUDIO):
        print("❌ Conversion failed. Make sure ffmpeg is installed: brew install ffmpeg")
        sys.exit()
    print(f"✅ Converted → {RAW_AUDIO}")

# =========================================
# STEP 2 — Diarize Speakers
# =========================================
print("\n🔊 STEP 2: Detecting speakers (may take a few minutes)...")

from pyannote.audio import Pipeline
import torch

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pipeline = pipeline.to(device)
print(f"{'⚡ Using GPU' if torch.cuda.is_available() else '💻 Using CPU (will be slower)'}")

diarization = pipeline(RAW_AUDIO)

# =========================================
# STEP 3 — Print Speaker Breakdown
# =========================================
print("\n📋 STEP 3: Speaker breakdown — identify which speaker is RHEA:\n")

segments = [(turn, None, spk) for turn, _, spk in diarization.itertracks(yield_label=True)]

speaker_times   = defaultdict(float)
speaker_samples = {}

for segment, _, speaker in segments:
    duration = segment.end - segment.start
    speaker_times[speaker] += duration
    if speaker not in speaker_samples:
        speaker_samples[speaker] = f"{int(segment.start // 60)}m {int(segment.start % 60)}s"

print(f"  {'Speaker':<15} {'Total Time':<15} {'First heard at'}")
print(f"  {'-'*48}")
for speaker, total in sorted(speaker_times.items()):
    minutes  = int(total // 60)
    seconds  = int(total % 60)
    first_at = speaker_samples.get(speaker, "?")
    print(f"  🎙️  {speaker:<12} {minutes}m {seconds}s{'':8} {first_at}")

print(f"\n💡 Tip: Play a clip from each speaker to identify Rhea's voice:")
print(f"   afplay \"{RAW_AUDIO}\"\n")

# ── Ask user to pick the speaker
while True:
    answer = input("👆 Which speaker is Rhea? Enter speaker ID (e.g. SPEAKER_00): ").strip()
    if answer in speaker_times:
        HER_SPEAKER = answer
        print(f"✅ Got it! Extracting {HER_SPEAKER}...\n")
        break
    else:
        print(f"⚠️  '{answer}' not found. Choose from: {list(speaker_times.keys())}")

# =========================================
# STEP 4 — Extract Rhea's Segments
# =========================================
print(f"\n✂️  STEP 4: Extracting {HER_SPEAKER} (Rhea's) segments...")

audio_data, sample_rate = sf.read(RAW_AUDIO)
pad_samples = int(0.3 * sample_rate)  # 300ms silence between clips
if audio_data.ndim == 2:
    SILENCE_PAD = np.zeros((pad_samples, audio_data.shape[1]))
else:
    SILENCE_PAD = np.zeros(pad_samples)

her_chunks = []
seg_count  = 0
skipped    = 0
total_ms   = 0

for segment, _, speaker in segments:
    if speaker == HER_SPEAKER:
        start_sample = int(segment.start * sample_rate)
        end_sample   = int(segment.end * sample_rate)
        chunk        = audio_data[start_sample:end_sample]
        duration_ms  = int((segment.end - segment.start) * 1000)

        if duration_ms < 1500:
            skipped += 1
            continue

        her_chunks.append(chunk)
        her_chunks.append(SILENCE_PAD)
        seg_count += 1
        total_ms  += duration_ms

print(f"  ✅ Kept    : {seg_count} segments")
print(f"  ⏭️  Skipped : {skipped} (too short < 1.5s)")

if len(her_chunks) == 0:
    print(f"⚠️  No segments found for {HER_SPEAKER}.")
    sys.exit()

# =========================================
# STEP 5 — Export Combined + Individual Clips
# =========================================
print("\n💾 STEP 5: Exporting audio...")

# ── Combined single file
COMBINED_FILE = os.path.join(OUTPUT_FOLDER, "rhea_voice_combined.wav")
sf.write(COMBINED_FILE, np.concatenate(her_chunks), sample_rate)

# ── Individual clips (best for TTS training)
CLIPS_FOLDER = os.path.join(OUTPUT_FOLDER, "clips")
os.makedirs(CLIPS_FOLDER, exist_ok=True)

clip_index = 0
for segment, _, speaker in segments:
    if speaker == HER_SPEAKER:
        start_sample = int(segment.start * sample_rate)
        end_sample   = int(segment.end * sample_rate)
        chunk        = audio_data[start_sample:end_sample]
        duration_ms  = int((segment.end - segment.start) * 1000)

        if duration_ms < 1500:
            continue

        sf.write(os.path.join(CLIPS_FOLDER, f"rhea_clip_{clip_index:04d}.wav"), chunk, sample_rate)
        clip_index += 1

total_min = int(total_ms / 1000 // 60)
total_sec = int(total_ms / 1000 % 60)

print(f"""
🎉 DONE!
  🎙️  Speaker extracted  : {HER_SPEAKER} (Rhea Chakraborty)
  📦  Total segments     : {seg_count}
  ⏱️  Total duration     : {total_min}m {total_sec}s
  💾  Combined file      : {COMBINED_FILE}
  📁  Individual clips   : {CLIPS_FOLDER}/ ({clip_index} files)

💡 Next steps for TTS training:
   1. Review clips in /clips/ — delete any with noise or Vijay's voice bleeding in
   2. Normalize volume:
      ffmpeg -i rhea_voice_combined.wav -af loudnorm=I=-20 rhea_voice_normalized.wav
""")


 