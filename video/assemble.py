"""Join the voice clips and mux them under the rendered Manim video, then sanity-check it.

Usage (video_tools env): python video/assemble.py [path/to/rendered.mp4]
Output: video/build/explainer.mp4
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).parent
BUILD = HERE / "build"
TAIL_S = 3.5  # credits card after the last line (matches explainer.TAIL_S)


def main() -> None:
    man = json.loads((BUILD / "audio" / "manifest.json").read_text())
    clips = [sf.read(BUILD / "audio" / f"{m['i']:02d}.wav")[0] for m in man]
    sr = sf.info(BUILD / "audio" / "00.wav").samplerate
    voice = np.concatenate(clips + [np.zeros(int(TAIL_S * sr))])
    sf.write(BUILD / "voice.wav", voice, sr)
    video = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        HERE / "media" / "videos" / "explainer" / "1080p30" / "Explainer.mp4"
    out = BUILD / "explainer.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(BUILD / "voice.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", str(out)], check=True)

    def dur(p, stream):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
                            "stream=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
        return float(r.stdout.strip() or "nan")
    v, a = dur(video, "v:0"), len(voice) / sr
    print(f"video {v:.2f}s  voice {a:.2f}s  drift {v - a:+.2f}s")
    vol = subprocess.run(["ffmpeg", "-nostats", "-i", str(out), "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    print("loudness:", [ln.strip() for ln in vol.splitlines()[-12:] if "I:" in ln or "Peak:" in ln])
    print("wrote", out)


if __name__ == "__main__":
    main()
