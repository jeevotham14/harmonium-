"""Extract clean per-note WAV samples and exact frequency catalog from a harmonium recording.

Segments chromatic sustained notes from a mono WAV file using FFT-YIN pitch tracking,
measures exact median F0 (Hz), Western note name, cents offset, spectral centroid,
85% rolloff, flatness, and H1..H12 harmonic ratios, and writes one clean trimmed WAV
per unique chromatic note (picking the longest/cleanest take if played multiple times)
plus `notes_catalog.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Allow running directly as `python scripts/extract_harmonium_samples.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import PitchConfig
from music.swara import hz_to_western_note
from pitch.yin_detector import YinPitchDetector


def extract_samples(
    wav_path: Path,
    out_dir: Path,
    fmin_hz: float = 28.0,
    fmax_hz: float = 1200.0,
    frame_size: int = 8192,
    hop_size: int = 2048,
    min_duration_s: float = 0.85,
) -> list[dict]:
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(y, axis=1, dtype=np.float32)

    det = YinPitchDetector(
        sr,
        PitchConfig(
            frame_size=frame_size,
            hop_size=hop_size,
            fmin_hz=fmin_hz,
            fmax_hz=fmax_hz,
            silence_rms_threshold=0.015,
            min_confidence=0.60,
        ),
    )

    segments: list[list[tuple[float, float, float, float, float]]] = []
    cur: list[tuple[float, float, float, float, float]] = []

    for start in range(0, mono.size - frame_size, hop_size):
        est = det.detect(mono[start : start + frame_size])
        t = (start + frame_size * 0.5) / float(sr)
        if est.voiced:
            midi_f = 69.0 + 12.0 * np.log2(est.f0_hz / 440.0)
            if not cur:
                cur = [(t, est.f0_hz, midi_f, est.confidence, est.rms)]
            else:
                prev_midi = float(np.median([x[2] for x in cur[-4:]]))
                if abs(midi_f - prev_midi) < 0.45:
                    cur.append((t, est.f0_hz, midi_f, est.confidence, est.rms))
                else:
                    if len(cur) >= 6:
                        segments.append(cur)
                    cur = [(t, est.f0_hz, midi_f, est.confidence, est.rms)]
        else:
            if len(cur) >= 6:
                segments.append(cur)
            cur = []
    if len(cur) >= 6:
        segments.append(cur)

    # Group by nearest MIDI note and keep the longest clean take
    best_by_midi: dict[int, tuple[float, float, float, float, float, list]] = {}
    for seg in segments:
        t0, t1 = seg[0][0], seg[-1][0]
        dur = t1 - t0
        if dur < min_duration_s:
            continue
        f_med = float(np.median([x[1] for x in seg]))
        conf_med = float(np.median([x[3] for x in seg]))
        rms_med = float(np.median([x[4] for x in seg]))
        midi = int(round(69.0 + 12.0 * np.log2(f_med / 440.0)))
        prev = best_by_midi.get(midi)
        if prev is None or dur > prev[0]:
            best_by_midi[midi] = (dur, t0, t1, f_med, conf_med, seg)

    out_dir.mkdir(parents=True, exist_ok=True)
    catalog: list[dict] = []

    for midi in sorted(best_by_midi.keys()):
        dur, t0, t1, f_med, conf_med, seg = best_by_midi[midi]
        note_name, cents_off = hz_to_western_note(f_med)

        # Trim 80 ms inside segment boundaries to avoid key noise / release bleed,
        # keep gentle 12 ms fade-in / 30 ms fade-out for clean sample edges.
        trim_start = int(round((t0 + 0.08) * sr))
        trim_end = int(round((t1 - 0.08) * sr))
        if trim_end <= trim_start + sr // 4:
            trim_start = int(round(t0 * sr))
            trim_end = int(round(t1 * sr))
        trim_start = max(0, trim_start)
        trim_end = min(mono.size, trim_end)
        clip = mono[trim_start:trim_end].copy()

        # Peak-normalize gently to 0.85 so every sample has consistent headroom
        peak = float(np.max(np.abs(clip))) if clip.size else 0.0
        if peak > 1e-4:
            clip = clip / peak * 0.85

        fade_in = min(int(0.012 * sr), clip.size // 10)
        fade_out = min(int(0.030 * sr), clip.size // 10)
        if fade_in > 0:
            clip[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            clip[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

        # Measure real harmonic spectrum at midpoint of trimmed clip
        win_len = min(16384, clip.size)
        mid = max(0, (clip.size - win_len) // 2)
        win_seg = clip[mid : mid + win_len]
        sp = np.abs(np.fft.rfft(win_seg * np.hanning(win_len)))
        fr = np.fft.rfftfreq(win_len, d=1.0 / sr)
        sp_sum = float(np.sum(sp)) + 1e-12
        centroid = float(np.sum(fr * sp) / sp_sum)
        roll85 = float(fr[np.searchsorted(np.cumsum(sp), 0.85 * sp_sum)])
        flatness = float(np.exp(np.mean(np.log(sp + 1e-12))) / (np.mean(sp) + 1e-12))

        band = max(4.0, f_med * 0.08)
        h1_mask = (fr >= f_med - band) & (fr <= f_med + band)
        h1 = float(np.max(sp[h1_mask])) if np.any(h1_mask) else 1e-12
        harmonics: list[float] = []
        for k in range(1, 13):
            mk = (fr >= k * f_med - band) & (fr <= k * f_med + band)
            val = float(np.max(sp[mk])) / (h1 + 1e-12) if np.any(mk) else 0.0
            harmonics.append(round(val, 4))

        out_wav = out_dir / f"{note_name}.wav"
        sf.write(str(out_wav), clip, sr, subtype="PCM_16")

        catalog.append(
            {
                "note": note_name,
                "midi": midi,
                "frequency_hz": round(f_med, 3),
                "cents_offset_a440": round(cents_off, 2),
                "confidence": round(conf_med, 4),
                "source_start_s": round(t0, 3),
                "source_end_s": round(t1, 3),
                "sample_duration_s": round(clip.size / float(sr), 3),
                "spectral_centroid_hz": round(centroid, 1),
                "rolloff_85_hz": round(roll85, 1),
                "spectral_flatness": round(flatness, 5),
                "harmonics_h1_h12": harmonics,
                "wav_file": out_wav.name,
            }
        )

    cat_path = out_dir / "notes_catalog.json"
    cat_path.write_text(json.dumps({"sample_rate": sr, "source": wav_path.name, "notes": catalog}, indent=2), encoding="utf-8")
    return catalog


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "recordings" / "reference_harmonium.wav"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models" / "harmonium_samples"
    cat = extract_samples(src, dst)
    print(f"Extracted {len(cat)} chromatic harmonium notes to {dst}")
    for entry in cat:
        print(
            f"  {entry['note']:<4} (MIDI {entry['midi']:2d}) | {entry['frequency_hz']:7.2f} Hz "
            f"({entry['cents_offset_a440']:+5.1f}c) | dur={entry['sample_duration_s']:.2f}s | "
            f"cent={entry['spectral_centroid_hz']:6.0f}Hz | roll85={entry['rolloff_85_hz']:6.0f}Hz | "
            f"conf={entry['confidence']*100:5.1f}%"
        )
