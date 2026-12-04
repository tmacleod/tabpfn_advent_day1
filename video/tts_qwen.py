"""Voice the cast with Qwen3-TTS (Apache-2.0) on the GPU; voices.json says how each character is made.

  qwen-design  VoiceDesign: the voice is described in words ("style") plus each line's own "instruct",
               so delivery can change line by line. Each generation re-imagines the voice, so every
               segment is voiced TAKES times and the choice keeps the character consistent:
                 pick=consistent    the take whose speaker embedding is closest to the character's
                                    average over all of this run's takes
                 pick=lowest_pitch  the take with the lowest median F0 (a deeper Santa)
               "wer_slack" lets the pick choose among takes up to that much worse than the best WER.
  qwen-clone   design once, then clone: VoiceDesign voices "ref_text" from "design" (best of
               2*TAKES, saved as voices/<who>_ref.wav and reused), then the Base model clones that
               clip for every line, so a narrator sounds the same throughout. --new-ref redoes it.
               The reference is the most typical accurate take, or the deepest one if
               "ref_pick" is "lowest_pitch" (Santa: designed voices drift high, a clone keeps the pitch).
  qwen-custom  CustomVoice preset "speaker" plus "style"/"instruct" (kept for the earlier Cabby).

"[pause 0.5]" in a line's "say" inserts that much silence; the parts around it are voiced (and picked)
separately. Takes go to build/audio/takes/; a take must first match the text best by Whisper WER.

Usage (qwen env): python video/tts_qwen.py [--only 1,3] [--who cabby] [--takes 4] [--new-ref]
Then run tts.py --check (video_tools env) to rebuild the manifest.
"""
import argparse
import json
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

HERE = Path(__file__).parent
OUT = HERE / "build" / "audio"
REFS = HERE / "voices"
SR = 24_000  # the Kokoro clips' rate and the speaker encoder's; everything is joined at this rate
GAP_S = 0.25
MODELS = {"qwen-custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen-design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
          "qwen-base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"}
PAUSE = re.compile(r"\[pause ([\d.]+)\]")


def segments(say: str) -> list:
    """'Great! [pause 0.5] Here...' -> ['Great!', 0.5, 'Here...']"""
    parts = PAUSE.split(say)
    out = []
    for k, p in enumerate(parts):
        if k % 2:
            out.append(float(p))
        elif p.strip():
            out.append(p.strip())
    return out


def trim(a: np.ndarray, sr: int, thresh_db: float = -45.0, pad_s: float = 0.04) -> np.ndarray:
    """Cut leading/trailing silence so durations measure speech, not padding."""
    win = int(0.02 * sr)
    if len(a) < win:
        return a
    frames = np.lib.stride_tricks.sliding_window_view(a, win)[::win]
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    loud = np.where(db > thresh_db + 20 * np.log10(np.abs(a).max() + 1e-9))[0]
    if not len(loud):
        return a
    s, e = max(0, loud[0] * win - int(pad_s * sr)), min(len(a), (loud[-1] + 1) * win + int(pad_s * sr))
    return a[s:e]


def load(engine: str):
    from qwen_tts import Qwen3TTSModel
    return Qwen3TTSModel.from_pretrained(MODELS[engine], device_map="cuda:0", dtype=torch.bfloat16,
                                         attn_implementation="sdpa")


def to_sr(wavs, sr) -> np.ndarray:
    w = torch.as_tensor(np.asarray(wavs[0], np.float32))
    return trim((AF.resample(w, sr, SR) if sr != SR else w).numpy(), SR)


def median_f0(a: np.ndarray) -> float:
    f0, voiced, _ = librosa.pyin(a, fmin=50, fmax=400, sr=SR)
    return float(np.nanmedian(f0[voiced])) if voiced.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="line numbers, e.g. 1,3")
    ap.add_argument("--who", default=None, help="characters, e.g. cabby,santa")
    ap.add_argument("--takes", type=int, default=4)
    ap.add_argument("--new-ref", action="store_true", help="re-design the cloned voices' reference clips")
    a = ap.parse_args()
    from faster_whisper import WhisperModel

    from tts import wer  # same normaliser as the final check

    torch.cuda.set_per_process_memory_fraction(0.3)  # the display shares this card
    lines = json.loads((HERE / "lines.json").read_text())
    voices = json.loads((HERE / "voices.json").read_text())
    only = {int(x) for x in a.only.split(",")} if a.only else None
    whos = set(a.who.split(",")) if a.who else None
    todo = [(i, ln) for i, ln in enumerate(lines) if voices[ln["who"]]["engine"].startswith("qwen")
            and (not only or i in only) and (not whos or ln["who"] in whos)]
    whisper = WhisperModel("small.en", device="cpu", compute_type="int8")
    (OUT / "takes").mkdir(parents=True, exist_ok=True)
    REFS.mkdir(exist_ok=True)

    def score(audio: np.ndarray, text: str) -> tuple[float, str]:
        a16 = AF.resample(torch.from_numpy(audio), SR, 16_000).numpy()  # array in: skips PyAV decoding
        hyp = " ".join(x.text for x in whisper.transcribe(a16, beam_size=5)[0]).strip()
        return wer(text.replace("...", " "), hyp), hyp

    def takes_of(name: str, text: str, seed: int, gen) -> list[dict]:
        out = []
        for t in range(a.takes):
            torch.manual_seed(seed + t)
            audio = gen(text)
            sf.write(OUT / "takes" / f"{name}_t{t}.wav", audio, SR)
            e, hyp = score(audio, text)
            out.append(dict(t=t, audio=audio, wer=e, hyp=hyp))
            print(f"  {name} t{t}: {len(audio) / SR:5.2f}s wer={e:.2f}  {hyp[:70]}", flush=True)
        return out

    # Each line becomes a list of slots: a float (silence) or a list of candidate takes for one text segment.
    slots: dict[int, list] = {}
    clone_whos = sorted({ln["who"] for _, ln in todo if voices[ln["who"]]["engine"] == "qwen-clone"})
    need_ref = [w for w in clone_whos if a.new_ref or not (REFS / f"{w}_ref.wav").exists()]
    ref_cands: dict[str, list] = {}

    for engine in ("qwen-custom", "qwen-design"):
        mine = [(i, ln) for i, ln in todo if voices[ln["who"]]["engine"] == engine]
        if not mine and not (engine == "qwen-design" and need_ref):
            continue
        model = load(engine)
        if engine == "qwen-design":
            for w in need_ref:  # the clone reference is itself a designed voice
                v = voices[w]
                print(f"{w} reference", flush=True)
                gen = lambda s, v=v: to_sr(*model.generate_voice_design(text=s, language="English", instruct=v["design"]))
                a.takes *= 2
                ref_cands[w] = takes_of(f"ref_{w}", v["ref_text"], 7, gen)
                a.takes //= 2
        for i, ln in mine:
            v = voices[ln["who"]]
            instruct = (v["style"] + " " + ln.get("instruct", "")).strip()
            if engine == "qwen-custom":
                gen = lambda s: to_sr(*model.generate_custom_voice(text=s, language="English", speaker=v["speaker"],
                                                                   instruct=instruct))
            else:
                gen = lambda s: to_sr(*model.generate_voice_design(text=s, language="English", instruct=instruct))
            print(f"{i:02d} {ln['who']}", flush=True)
            slots[i] = [s if isinstance(s, float) else takes_of(f"{i:02d}_s{k}", s, 1000 * i + 100 * k, gen)
                        for k, s in enumerate(segments(ln["say"]))]
        del model
        torch.cuda.empty_cache()

    # The Base model supplies speaker embeddings (for picking) and does the cloning.
    base = load("qwen-base")
    emb = lambda x: torch.nn.functional.normalize(
        base.model.extract_speaker_embedding(audio=x.astype(np.float32), sr=SR).float(), dim=-1).cpu().numpy()

    def best_wer(cands: list[dict], slack: float = 0.0) -> list[dict]:
        """Takes as accurate as the best one (within `slack`, voices.json "wer_slack")."""
        lo = min(round(c["wer"], 2) for c in cands)
        return [c for c in cands if round(c["wer"], 2) <= lo + slack]

    for w, cands in ref_cands.items():  # reference: an accurate take with the most typical voice
        for c in cands:
            c["emb"] = emb(c["audio"])
        centre = np.mean([c["emb"] for c in cands], axis=0)
        ok = best_wer(cands, voices[w].get("wer_slack", 0.0))
        if voices[w].get("ref_pick") == "lowest_pitch":
            for c in ok:
                c["f0"] = median_f0(c["audio"])
                print(f"  ref_{w} t{c['t']}: f0={c['f0']:.0f}Hz", flush=True)
            pick = min(ok, key=lambda c: c["f0"])
        else:
            pick = max(ok, key=lambda c: float(c["emb"] @ centre))
        sf.write(REFS / f"{w}_ref.wav", pick["audio"], SR)
        print(f"{w} reference -> take {pick['t']} ({len(pick['audio']) / SR:.2f}s)", flush=True)

    for i, ln in todo:
        v = voices[ln["who"]]
        if v["engine"] != "qwen-clone":
            continue
        ref = sf.read(REFS / f"{ln['who']}_ref.wav")[0].astype(np.float32)
        prompt = base.create_voice_clone_prompt(ref_audio=(ref, SR), ref_text=v["ref_text"])
        gen = lambda s: to_sr(*base.generate_voice_clone(text=s, language="English", voice_clone_prompt=prompt))
        print(f"{i:02d} {ln['who']} (clone)", flush=True)
        slots[i] = [s if isinstance(s, float) else takes_of(f"{i:02d}_s{k}", s, 1000 * i + 100 * k, gen)
                    for k, s in enumerate(segments(ln["say"]))]

    # Pick one take per segment, then join each line.
    for c in (c for parts in slots.values() for s in parts if isinstance(s, list) for c in s):
        c["emb"] = emb(c["audio"])
    centres = {}
    for w in {ln["who"] for i, ln in todo if i in slots}:
        mine = [c for i, ln in todo if i in slots and ln["who"] == w for s in slots[i] if isinstance(s, list) for c in s]
        centres[w] = np.mean([c["emb"] for c in mine], axis=0)
    for i, ln in todo:
        if i not in slots:
            continue
        v = voices[ln["who"]]
        pieces, notes = [], []
        for k, s in enumerate(slots[i]):
            if isinstance(s, float):
                pieces.append(np.zeros(int(s * SR), np.float32))
                continue
            ok = best_wer(s, v.get("wer_slack", 0.0))
            if v.get("pick") == "lowest_pitch":
                for c in ok:
                    c["f0"] = median_f0(c["audio"])
                c = min(ok, key=lambda c: c["f0"])
                notes.append(f"s{k}:t{c['t']} wer={c['wer']:.2f} f0={c['f0']:.0f}Hz")
            else:
                c = max(ok, key=lambda c: float(c["emb"] @ centres[ln["who"]]))
                notes.append(f"s{k}:t{c['t']} wer={c['wer']:.2f} sim={float(c['emb'] @ centres[ln['who']]):.3f}")
            pieces.append(c["audio"])
        audio = np.concatenate(pieces + [np.zeros(int(GAP_S * SR), np.float32)])
        sf.write(OUT / f"{i:02d}.wav", audio, SR)
        print(f"{i:02d} {ln['who']:8s} -> {len(audio) / SR:5.2f}s  " + "  ".join(notes), flush=True)


if __name__ == "__main__":
    main()
