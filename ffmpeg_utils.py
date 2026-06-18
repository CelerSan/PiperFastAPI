import subprocess
import tempfile
from pathlib import Path

SUPPORTED_FORMATS = ["wav", "mp3", "opus", "flac", "aac"]

def convert_audio(input_bytes: bytes, output_format: str) -> bytes:
    if output_format not in SUPPORTED_FORMATS:
        raise ValueError(f"Format non supporté : {output_format}")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
        tmp_in.write(input_bytes)
        tmp_in_path = Path(tmp_in.name)

    tmp_out_path = tmp_in_path.with_suffix(f".{output_format}")

    try:
        cmd = [
            "ffmpeg",
            "-i", str(tmp_in_path),
            "-f", output_format,
            "-y",  # overwrite
            str(tmp_out_path)
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        with open(tmp_out_path, "rb") as f:
            return f.read()
    finally:
        tmp_in_path.unlink(missing_ok=True)
        tmp_out_path.unlink(missing_ok=True)