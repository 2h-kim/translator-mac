"""Streaming-style STT benchmark.

Each talk is cut into utterances with Silero VAD (as the live pipeline would),
each utterance is transcribed on its own, and the joined text is scored against
the human-made YouTube captions. Latency is simulated on a virtual clock:
an utterance becomes ready ENDPOINT_S after its last speech sample, decoding is
serial, and latency = (time the final text is available) - (speech end).
"""
import json
import re
import statistics
import sys
import time
from pathlib import Path

import jiwer
import mlx.core as mx
import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from whisper_normalizer.english import EnglishTextNormalizer

from mlx_audio.stt.utils import load_model

SR = 16000
WIN_START, WIN_END = 30.0, 630.0   # score 10 minutes per talk
ENDPOINT_S = 0.4                   # silence needed to close an utterance
MAX_UTT_S = 15.0                   # force a cut for long unbroken speech

MODELS = {
    "parakeet-v3": ("mlx-community/parakeet-tdt-0.6b-v3", {}),
    "qwen3-asr-1.7b": ("mlx-community/Qwen3-ASR-1.7B-8bit", {"language": "English"}),
    "qwen3-asr-1.7b-4bit": ("mlx-community/Qwen3-ASR-1.7B-4bit", {"language": "English"}),
    "cohere-transcribe-2": ("CohereLabs/cohere-transcribe-2.0", {"language": "en"}),
}

norm = EnglishTextNormalizer()


def ts(s):
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def read_vtt(path):
    cues = []
    blocks = re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8"))
    for b in blocks:
        m = re.search(r"(\d+:\d+:\d+\.\d+)\s+-->\s+(\d+:\d+:\d+\.\d+)[^\n]*\n(.*)", b, re.S)
        if not m:
            continue
        text = re.sub(r"<[^>]+>", "", m.group(3)).replace("\n", " ")
        text = re.sub(r"\([^)]*\)|\[[^\]]*\]|♪", " ", text)      # (Laughter), [Music]
        text = re.sub(r"^\s*[A-Z][A-Za-z .]{0,25}:\s", " ", text)  # "Speaker: "
        cues.append((ts(m.group(1)), ts(m.group(2)), text.strip()))
    return cues


def reference_window(cues):
    inside = [c for c in cues if c[0] >= WIN_START and c[1] <= WIN_END and c[2]]
    return inside[0][0], inside[-1][1], " ".join(c[2] for c in inside)


def segment(audio, vad):
    stamps = get_speech_timestamps(
        torch.from_numpy(audio), vad, sampling_rate=SR,
        min_silence_duration_ms=int(ENDPOINT_S * 1000),
        max_speech_duration_s=MAX_UTT_S, speech_pad_ms=100,
    )
    return [(s["start"], s["end"]) for s in stamps]


def run_model(name, files, vad):
    repo, kw = MODELS[name]
    model = load_model(repo)
    model.generate(mx.array(np.zeros(SR * 2, dtype=np.float32)), **kw)  # warm-up
    out = {}
    for wav in files:
        cues = read_vtt(wav.with_suffix(".en.vtt"))
        t0, t1, ref = reference_window(cues)
        audio, sr = sf.read(str(wav), dtype="float32", start=int(t0 * SR), stop=int(t1 * SR))
        assert sr == SR
        utts, clock_free, lat, compute = [], 0.0, [], 0.0
        for s, e in segment(audio, vad):
            started = time.perf_counter()
            text = model.generate(mx.array(audio[s:e]), **kw).text.strip()
            took = time.perf_counter() - started
            compute += took
            end_s = e / SR
            begin = max(end_s + ENDPOINT_S, clock_free)   # wait for endpoint and for the decoder
            clock_free = begin + took
            lat.append(clock_free - end_s)
            utts.append({"start": s / SR, "end": end_s, "sec": took, "text": text})
        hyp = " ".join(u["text"] for u in utts)
        m = jiwer.process_words(norm(ref), norm(hyp))
        out[wav.stem] = {
            "wer": m.wer, "sub": m.substitutions, "del": m.deletions, "ins": m.insertions,
            "ref_words": len(norm(ref).split()), "audio_sec": t1 - t0,
            "rtf": compute / (t1 - t0),
            "lat_median": statistics.median(lat), "lat_p95": float(np.percentile(lat, 95)),
            "lat_max": max(lat), "utt_median_sec": statistics.median(u["end"] - u["start"] for u in utts),
            "n_utts": len(utts), "ref": ref, "hyp": hyp, "utts": utts,
        }
        r = out[wav.stem]
        print(f"{name:20s} {wav.stem:22s} WER {r['wer']*100:5.1f}%  lat med {r['lat_median']:.2f}s "
              f"p95 {r['lat_p95']:.2f}s  RTF {r['rtf']:.3f}", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    del model
    mx.clear_cache()


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    files = sorted(p for p in Path("audio").glob("*.wav")
                   if not p.name.startswith("_") and p.with_suffix(".en.vtt").exists())
    vad = load_silero_vad(onnx=True)
    for n in names:
        run_model(n, files, vad)
