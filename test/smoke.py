import sys, time
from mlx_audio.stt.utils import load_model
for repo, kw in [("mlx-community/parakeet-tdt-0.6b-v3", {}),
                 ("mlx-community/Qwen3-ASR-1.7B-8bit", {"language": "English"}),
                 ("CohereLabs/cohere-transcribe-2.0", {"language": "en"})]:
    try:
        t = time.time(); m = load_model(repo); tl = time.time() - t
        m.generate("audio/_smoke.wav", **kw)  # warmup
        t = time.time(); r = m.generate("audio/_smoke.wav", **kw); tg = time.time() - t
        print(f"\n== {repo} load {tl:.1f}s  gen {tg:.2f}s for 20s audio (RTF {tg/20:.3f})\n{r.text}", flush=True)
        del m
    except Exception as e:
        print(f"\n== {repo} FAILED: {type(e).__name__}: {str(e)[:400]}", flush=True)
