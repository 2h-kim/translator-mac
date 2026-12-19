"""Score trans_bench.py output: English WER before/after correction, Korean chrF, call time."""
import glob
import json
import os
import statistics as st
from pathlib import Path

import jiwer
import numpy as np
from sacrebleu.metrics import CHRF
from whisper_normalizer.english import EnglishTextNormalizer

from bench import read_vtt, reference_window

norm, chrf = EnglishTextNormalizer(), CHRF()


def refs(talk, last_end):
    en = read_vtt(f"audio/{talk}.en.vtt")
    t0, _, _ = reference_window(en)
    lim = t0 + last_end + 0.5
    pick = lambda cues: " ".join(c[2] for c in cues if c[0] >= t0 - 0.01 and c[1] <= lim and c[2])
    return pick(en), pick(read_vtt(f"audio/{talk}.ko.vtt"))


for path in sorted(glob.glob("results/trans_*.json")):
    name = os.path.basename(path)[6:-5]
    data = json.loads(Path(path).read_text())
    general = "corrected" in next(iter(data.values()))[0]
    conds = ["ko_plain", "ko_corr", "ko_aware"] if general else ["ko_plain", "ko_aware"]
    print(f"\n===== {name} =====")
    tot = {"raw": [0, 0], "cor": [0, 0]}
    score = {c: [] for c in conds}
    changed = n_units = 0
    for talk, units in data.items():
        ref_en, ref_ko = refs(talk, units[-1]["end"])
        row = f"{talk:22s}"
        if general:
            for key, field in (("raw", "src"), ("cor", "corrected")):
                m = jiwer.process_words(norm(ref_en), norm(" ".join(u[field] for u in units)))
                tot[key][0] += m.substitutions + m.deletions + m.insertions
                tot[key][1] += len(norm(ref_en).split())
                row += f" WER {key} {m.wer*100:5.1f}"
            changed += sum(norm(u["src"]) != norm(u["corrected"]) for u in units)
        n_units += len(units)
        for c in conds:
            s = chrf.corpus_score([" ".join(u[c] for u in units)], [[ref_ko]]).score
            score[c].append(s)
            row += f"  {c[3:]} {s:5.1f}"
        print(row)
    if general:
        print(f"WER total: raw {100*tot['raw'][0]/tot['raw'][1]:.2f}% -> corrected {100*tot['cor'][0]/tot['cor'][1]:.2f}%"
              f"  (errors {tot['raw'][0]} -> {tot['cor'][0]}, sentences changed {changed}/{n_units})")
    print("chrF mean: " + "  ".join(f"{c[3:]} {st.mean(v):.1f}" for c, v in score.items()))
    allu = [u for units in data.values() for u in units]
    for t in (["t_correct"] if general else []) + ["t_plain", "t_aware"]:
        v = [u[t] for u in allu]
        print(f"{t:10s} median {st.median(v):.2f}s  p95 {np.percentile(v, 95):.2f}s  max {max(v):.2f}s")
