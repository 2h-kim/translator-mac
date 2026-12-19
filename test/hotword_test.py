"""Does a recognition-hint list change what Qwen3-ASR hears? Re-runs the benchmark utterances with hints and
compares target words and WER against the run without hints. Also scores a guarded variant (no hints for
clips under 2 s; fall back to the plain result when the output echoes the hint list)."""
import json, re, glob, os
os.environ["HF_HUB_OFFLINE"] = "1"
import soundfile as sf, mlx.core as mx, jiwer
from mlx_audio.stt.utils import load_model
from bench import read_vtt, reference_window
HOT = ["Sirena", "Bronnie Ware", "Tencent", "SixthSense", "Shekhar Kapur", "Camara Laye", "Nessun dorma", "Meimei", "Kyunki", "isthri"]
KEYS = ["sirena", "bronnie", "tencent", "sixthsense", "shekhar", "camara", "nessun", "meimei", "kyunki", "isthri"]
norm = lambda t: " ".join(re.findall(r"[a-z0-9']+", t.lower()))
snap = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/*")))[-1]
asr = load_model(snap)
d = json.load(open("results/qwen3-asr-1.7b.json"))
out = {}; R, B, H, G = [], [], [], []; echo = 0; same = 0; total = 0
for talk, v in d.items():
    t0, t1, _ = reference_window(read_vtt(f"audio/{talk}.en.vtt"))
    audio, sr = sf.read(f"audio/{talk}.wav", dtype="float32", start=int(t0 * 16000), stop=int(t1 * 16000))
    hot, guarded = [], []
    for i, u in enumerate(v["utts"]):
        seg = mx.array(audio[int(u["start"] * sr): int(u["end"] * sr)])
        if i < 5:                                           # sanity: without hints the earlier text must come back
            same += norm(asr.generate(seg, language="English").text) == norm(u["text"]); total += 1
        t = asr.generate(seg, language="English", hotwords=HOT).text.strip()
        hot.append(t)
        is_echo = sum(1 for h in HOT if h.lower() in t.lower()) >= 3
        echo += is_echo
        guarded.append(u["text"] if (u["end"] - u["start"] < 2.0 or is_echo) else t)
    ref = v["ref"] if isinstance(v["ref"], str) else " ".join(v["ref"])
    R.append(norm(ref)); B.append(norm(" ".join(u["text"] for u in v["utts"]))); H.append(norm(" ".join(hot))); G.append(norm(" ".join(guarded)))
    out[talk] = {"hot": hot, "guarded": guarded}
    print(talk, "WER no-hint %.2f  hint %.2f  guarded %.2f" % tuple(100 * jiwer.wer(R[-1], x[-1]) for x in (B, H, G)), flush=True)
print(f"sanity (no-hint rerun equals earlier text): {same}/{total}")
print("word        ref  no-hint  hint  guarded")
for k in KEYS: print(f"{k:11s} {sum(r.count(k) for r in R):3d}  {sum(r.count(k) for r in B):6d}  {sum(r.count(k) for r in H):4d}  {sum(r.count(k) for r in G):6d}")
print("overall WER no-hint %.2f  hint %.2f  guarded %.2f" % tuple(100 * jiwer.wer(R, x) for x in (B, H, G)))
print("list echoes", echo)
json.dump(out, open("results/hotword_test.json", "w"), ensure_ascii=False)
