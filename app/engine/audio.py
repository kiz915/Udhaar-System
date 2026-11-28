"""Audio conversion helpers using ffmpeg (mono 16 kHz WAV)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def convert_to_wav_16k(audio_bytes: bytes, suffix: str = ".webm") -> bytes:
    """Convert uploaded audio bytes into mono 16 kHz PCM WAV using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is not installed on this system")

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / f"input{suffix}"
        out_path = Path(tmpdir) / "output.wav"
        in_path.write_bytes(audio_bytes)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(in_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"ffmpeg conversion failed: {proc.stderr.strip()}")
        return out_path.read_bytes()
