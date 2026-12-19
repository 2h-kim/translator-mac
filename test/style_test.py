"""Does a style instruction keep Hy-MT2 1.8B in polite Korean? Same 251 sentences as trans_bench."""
import json, re, time, statistics as st
from pathlib import Path
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from sacrebleu.metrics import CHRF
from trans_report import refs

STYLE = "formal polite spoken Korean, every sentence ending in 합니다/습니다 style (존댓말)"
PROMPTS = {
 "default": "Translate the following text into Korean. Note that you should only output the translated result without any additional explanation:\n\n{src}",
 "style": "Please translate the following text into Korean. Note that the translation style must strictly conform to [" + STYLE + "]:\n\n{src}",
 "tasks": "[Source Text]\n{src}\n\n[Translation Tasks]\n1. Use " + STYLE + ".\n2. Translate the [Source Text] into Korean.",
}
POLITE = re.compile(r"(니다|니까|요|죠|시오|세요)[\"'”’)\]]*$")
def polite_rate(text):
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    ok = [bool(POLITE.search(s.rstrip(".?!…~ "))) for s in sents]
    return sum(ok), len(ok)

model, tok = load("mlx-community/Hy-MT2-1.8B-8bit")
sampler, lp = make_sampler(temp=0.7, top_p=0.6, top_k=20), make_logits_processors(repetition_penalty=1.05)
data = json.loads(Path("results/trans_hy-mt2-1.8b-8bit.json").read_text())
chrf = CHRF(); out = {}
for name, tpl in PROMPTS.items():
    pol = tot = 0; times = []; scores = []; res = {}
    for talk, units in data.items():
        hyp = []
        for u in units:
            p = tok.apply_chat_template([{"role": "user", "content": tpl.format(src=u["src"])}], add_generation_prompt=True, tokenize=False)
            t = time.perf_counter()
            ko = generate(model, tok, prompt=p, max_tokens=256, sampler=sampler, logits_processors=lp, verbose=False).strip()
            times.append(time.perf_counter() - t); hyp.append(ko)
            a, b = polite_rate(ko); pol += a; tot += b
        res[talk] = hyp
        scores.append(chrf.corpus_score([" ".join(hyp)], [[refs(talk, units[-1]["end"])[1]]]).score)
    out[name] = res
    print(f"{name:8s} polite sentences {pol}/{tot} = {100*pol/tot:.1f}%   chrF {st.mean(scores):.1f}   median {st.median(times):.2f}s", flush=True)
Path("results/style_test.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for talk, i in [("indian_tharoor", 3), ("indian_tharoor", 6), ("singapore_mahbubani", 11), ("chinese_yanglan", 5)]:
    print(f"\nEN: {data[talk][i]['src']}")
    for n in PROMPTS: print(f"  {n:8s}: {out[n][talk][i]}")
