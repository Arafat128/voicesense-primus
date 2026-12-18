"""Standalone smoke test for live audio PD screening inference."""
from __future__ import annotations

import os
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict_audio import predict_from_audio


def _make_synthetic_vowel_wav(path: Path, sr: int = 16000, duration: float = 4.0) -> None:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    f0 = 150.0 + 1.5 * np.sin(2 * np.pi * 3.0 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = (
        0.55 * np.sin(phase)
        + 0.25 * np.sin(2 * phase)
        + 0.12 * np.sin(3 * phase)
        + 0.05 * np.sin(4 * phase)
    )
    fade = int(0.05 * sr)
    sig[:fade] *= np.linspace(0.0, 1.0, fade)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    pcm = np.clip(sig * 0.7, -1.0, 1.0)
    pcm16 = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def main() -> None:
    dataset_dir = os.getenv("VOICESENSE_AUDIO_DIR")
    if dataset_dir and Path(dataset_dir).exists():
        wavs = list(Path(dataset_dir).rglob("*.wav"))[:2]
        assert wavs, f"No WAV files found under {dataset_dir}"
        for wav in wavs:
            r = predict_from_audio(wav, language_mode="english", require_quality_ok=False)
            assert r["status"] in ("ok", "rejected"), f"Unexpected status: {r}"
            print(wav.name, r["status"], r.get("primary", {}).get("prediction"))
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            _make_synthetic_vowel_wav(tmp_path)
            r = predict_from_audio(tmp_path, language_mode="english", require_quality_ok=False)
            assert r["status"] == "ok", f"Synthetic vowel prediction failed: {r}"
            p = r["primary"]
            assert 0.0 <= float(p["probability_pd"]) <= 1.0
            assert "explanation" in p
            print("synthetic_vowel_ok", "pred=", p["prediction"], "p_pd=", round(float(p["probability_pd"]), 3), "quality_ok=", r["quality"]["ok"])
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    print("live predict smoke test OK")


if __name__ == "__main__":
    main()
