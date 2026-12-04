"""Voice every line of lines.json with Kokoro-82M (Apache-2.0, CPU), then check each clip.

Writes build/audio/NN.wav (24 kHz mono) and build/audio/manifest.json with each line's
duration and a Whisper transcript, so the animation is timed from the real audio (audio
first) and a garbled clip is caught without anyone listening.

Usage (video_tools env): python video/tts.py [--only 3,5] [--check]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).parent
OUT = HERE / "build" / "audio"
SR = 24_000
VOICES = json.loads((HERE / "voices.json").read_text())  # who -> engine; Qwen lines are voiced by tts_qwen.py
PAUSE = re.compile(r"\[pause ([\d.]+)\]")  # "[pause 0.5]" in a line's "say" = that much silence
GAP_S = 0.25  # silence padded after each line (comic pauses come from the "..." in the text)


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


_NORM = None


def wer(ref: str, hyp: str) -> float:
    """Word error rate after Whisper's English normaliser ("three hundred thousand" == "300,000")."""
    global _NORM
    if _NORM is None:
        from whisper_normalizer.english import EnglishTextNormalizer
        _NORM = EnglishTextNormalizer()
    r, h = words(_NORM(ref)), words(_NORM(hyp))
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d.copy(), i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return float(d[len(h)] / max(1, len(r)))


def synth(lines: list[dict], only: set[int] | None) -> None:
    from kokoro import KPipeline

    pipes = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for i, ln in enumerate(lines):
        if only and i not in only:
            continue
        v = VOICES[ln["who"]]
        if v["engine"] != "kokoro":
            continue
        pipe = pipes.setdefault("a", KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M"))
        chunks = []
        for k, part in enumerate(PAUSE.split(ln["say"])):
            if k % 2:
                chunks.append(np.zeros(int(float(part) * SR), dtype=np.float32))
            elif part.strip():
                chunks += [np.asarray(a) for _, _, a in pipe(part.strip(), voice=v["voice"], speed=v["speed"])]
        audio = np.concatenate(chunks + [np.zeros(int(GAP_S * SR), dtype=np.float32)])
        sf.write(OUT / f"{i:02d}.wav", audio, SR)
        print(f"{i:02d} {ln['who']:8s} {len(audio) / SR:5.2f}s  {ln['text'][:60]}")


def check(lines: list[dict]) -> None:
    from faster_whisper import WhisperModel

    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    man, total = [], 0.0
    for i, ln in enumerate(lines):
        f = OUT / f"{i:02d}.wav"
        dur = sf.info(f).duration
        segs, _ = model.transcribe(str(f), beam_size=5)
        hyp = " ".join(s.text for s in segs).strip()
        ref = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", PAUSE.sub(" ", ln["say"])).replace("...", " ")  # drop markup
        e = wer(ref, hyp)
        man.append(dict(i=i, scene=ln["scene"], who=ln["who"], text=ln["text"], duration=round(dur, 3),
                        transcript=hyp, wer=round(e, 3), start=round(total, 3)))
        total += dur
        flag = "  <-- CHECK" if e > 0.15 else ""
        print(f"{i:02d} {dur:5.2f}s wer={e:.2f}{flag}  {hyp[:80]}")
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"total {total:.1f}s ({total / 60:.2f} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--check", action="store_true", help="only run the Whisper check")
    a = ap.parse_args()
    lines = json.loads((HERE / "lines.json").read_text())
    if not a.check:
        synth(lines, {int(x) for x in a.only.split(",")} if a.only else None)
    check(lines)
