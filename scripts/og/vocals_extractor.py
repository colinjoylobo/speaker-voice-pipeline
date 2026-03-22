import os
import sys
import json
from collections import defaultdict
import soundfile as sf
import numpy as np

# =========================================
# CONFIGURATION
# =========================================
_RHEA_DIR     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_FILE    = os.path.join(_RHEA_DIR, "runpod_package", "source_audio.wav")
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
OUTPUT_FOLDER = os.path.dirname(os.path.abspath(__file__))
DIARIZATION_CACHE = os.path.join(OUTPUT_FOLDER, "diarization_result.json")
HER_SPEAKER   = "SPEAKER_01"  # Rhea — already identified
# =========================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

if not os.path.exists(INPUT_FILE):
    print(f"File not found: {INPUT_FILE}")
    sys.exit()

# =========================================
# STEP 1 — Input is already WAV, skip conversion
# =========================================
print("\nSTEP 1: Input is already WAV — skipping conversion.")
RAW_AUDIO = INPUT_FILE

# =========================================
# STEP 2 — Diarize Speakers (or load cached)
# =========================================
if os.path.exists(DIARIZATION_CACHE):
    print(f"\nSTEP 2: Loading cached diarization from {DIARIZATION_CACHE}")
    with open(DIARIZATION_CACHE) as f:
        seg_data = json.load(f)
else:
    print("\nSTEP 2: Detecting speakers (may take a few minutes)...")

    from pyannote.audio import Pipeline
    import torch

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=HF_TOKEN
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    pipeline = pipeline.to(device)
    print(f"Using device: {device}")

    result = pipeline(RAW_AUDIO)
    diarization = result.speaker_diarization

    seg_data = []
    for turn, _, spk in diarization.itertracks(yield_label=True):
        seg_data.append({'start': turn.start, 'end': turn.end, 'speaker': spk})

    with open(DIARIZATION_CACHE, 'w') as f:
        json.dump(seg_data, f)
    print(f"Saved diarization to {DIARIZATION_CACHE}")

# =========================================
# STEP 3 — Speaker Breakdown
# =========================================
print("\nSTEP 3: Speaker breakdown:\n")

speaker_times = defaultdict(float)
for seg in seg_data:
    speaker_times[seg['speaker']] += seg['end'] - seg['start']

print(f"  {'Speaker':<15} {'Total Time':<15}")
print(f"  {'-'*30}")
for speaker, total in sorted(speaker_times.items()):
    tag = " <-- RHEA" if speaker == HER_SPEAKER else ""
    print(f"  {speaker:<15} {int(total//60)}m {int(total%60)}s{tag}")

# =========================================
# STEP 4 — Extract Rhea's Segments
# =========================================
print(f"\nSTEP 4: Extracting {HER_SPEAKER} (Rhea) segments...")

audio_data, sample_rate = sf.read(RAW_AUDIO)

pad_samples = int(0.3 * sample_rate)
if audio_data.ndim == 2:
    SILENCE_PAD = np.zeros((pad_samples, audio_data.shape[1]))
else:
    SILENCE_PAD = np.zeros(pad_samples)

her_chunks = []
seg_count  = 0
skipped    = 0
total_ms   = 0

CLIPS_FOLDER = os.path.join(OUTPUT_FOLDER, "clips")
os.makedirs(CLIPS_FOLDER, exist_ok=True)

clip_index = 0
for seg in seg_data:
    if seg['speaker'] == HER_SPEAKER:
        start_sample = int(seg['start'] * sample_rate)
        end_sample   = int(seg['end'] * sample_rate)
        chunk        = audio_data[start_sample:end_sample]
        duration_ms  = int((seg['end'] - seg['start']) * 1000)

        if duration_ms < 1500:
            skipped += 1
            continue

        her_chunks.append(chunk)
        her_chunks.append(SILENCE_PAD)
        seg_count += 1
        total_ms  += duration_ms

        sf.write(os.path.join(CLIPS_FOLDER, f"rhea_clip_{clip_index:04d}.wav"), chunk, sample_rate)
        clip_index += 1

print(f"  Kept    : {seg_count} segments")
print(f"  Skipped : {skipped} (too short < 1.5s)")

if len(her_chunks) == 0:
    print(f"No segments found for {HER_SPEAKER}.")
    sys.exit()

# =========================================
# STEP 5 — Export Combined
# =========================================
print("\nSTEP 5: Exporting audio...")

COMBINED_FILE = os.path.join(OUTPUT_FOLDER, "rhea_voice_combined.wav")
sf.write(COMBINED_FILE, np.concatenate(her_chunks), sample_rate)

total_min = int(total_ms / 1000 // 60)
total_sec = int(total_ms / 1000 % 60)

print(f"""
DONE!
  Speaker extracted  : {HER_SPEAKER} (Rhea)
  Total segments     : {seg_count}
  Total duration     : {total_min}m {total_sec}s
  Combined file      : {COMBINED_FILE}
  Individual clips   : {CLIPS_FOLDER}/ ({clip_index} files)
""")
