"""Correction-layer and EN->KO translation experiment on real ASR output.

Input: Qwen3-ASR utterances from results/qwen3-asr-1.7b.json (first WINDOW_S of each talk),
merged into sentence units. For each general LLM:
  correct : fix ASR errors using previous sentences     -> English WER before/after
  plain   : translate the raw ASR sentence              (path A)
  corr    : translate the corrected sentence            (path B = correct + translate)
  aware   : one call, context + "input may contain ASR errors" (path C)
Translation-only models (Hy-MT2) run plain and a context variant.
"""
import json
import re
import sys
import time
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

WINDOW_S = 180.0
CTX = 3

MODELS = {
    "qwen3.5-4b": {"repo": "mlx-community/Qwen3.5-4B-4bit", "kind": "general"},
    "gemma3-12b": {"repo": "mlx-community/gemma-3-12b-it-qat-4bit", "kind": "general"},
    "hy-mt2-7b": {"repo": "mlx-community/Hy-MT2-7B-4bit", "kind": "mt"},
    "hy-mt2-1.8b-4bit": {"repo": "mlx-community/Hy-MT2-1.8B-4bit", "kind": "mt"},
    "hy-mt2-1.8b-8bit": {"repo": "mlx-community/Hy-MT2-1.8B-8bit", "kind": "mt"},
    "hy-mt3-7b": {"repo": "models/hy-mt3-7b-4bit", "kind": "mt"},
    "hy-mt3-1.8b-4bit": {"repo": "models/hy-mt3-1.8b-4bit", "kind": "mt"},
    "hy-mt3-1.8b-8bit": {"repo": "models/hy-mt3-1.8b-8bit", "kind": "mt"},
}

CORRECT_SYS = (
    "You fix speech recognition errors in a live English transcript. "
    "Using the previous sentences as context, correct only words that were clearly misrecognized "
    "(wrong homophones, garbled names, broken numbers). Do not rephrase, do not add or remove content, "
    "keep the speaker's wording. If nothing is wrong, return the sentence unchanged. "
    "Output only the corrected current sentence."
)
PLAIN_SYS = (
    "You are a professional English-to-Korean interpreter producing live subtitles. "
    "Translate the sentence into natural spoken Korean (합니다/해요 체). Output only the Korean translation."
)
AWARE_SYS = (
    "You are a professional English-to-Korean interpreter producing live subtitles. "
    "The English text comes from automatic speech recognition and may contain misrecognized words; "
    "use the previous sentences to infer what the speaker actually meant and translate that meaning. "
    "Translate only the current sentence into natural spoken Korean (합니다/해요 체), keeping terms "
    "consistent with the previous translations. Output only the Korean translation."
)


def sentence_units(utts):
    units, buf, start = [], [], None
    for u in utts:
        if u["end"] > WINDOW_S:
            break
        if not u["text"]:
            continue
        if start is None:
            start = u["start"]
        buf.append(u["text"])
        if re.search(r"[.?!][\"')\]]?$", u["text"]) or u["end"] - start > 25:
            units.append({"start": start, "end": u["end"], "src": " ".join(buf)})
            buf, start = [], None
    return units


class LLM:
    def __init__(self, repo, mt=False):
        self.model, self.tok = load(repo)
        self.mt = mt
        if mt:  # sampling recommended on the Hy-MT2 model card
            self.sampler = make_sampler(temp=0.7, top_p=0.6, top_k=20)
            self.lp = make_logits_processors(repetition_penalty=1.05)
        else:
            self.sampler, self.lp = make_sampler(temp=0.0), None

    def chat(self, system, user, max_tokens=256):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        try:
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        t = time.perf_counter()
        out = generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens,
                       sampler=self.sampler, logits_processors=self.lp, verbose=False)
        took = time.perf_counter() - t
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
        return out.split("\n")[0].strip() if not self.mt else out.strip(), took


def run(name):
    cfg = MODELS[name]
    llm = LLM(cfg["repo"], mt=cfg["kind"] == "mt")
    llm.chat(None if llm.mt else PLAIN_SYS, "Hello." if not llm.mt else "Translate the following text into Korean. Note that you should only output the translated result without any additional explanation:\n\nHello.")
    asr = json.loads(Path("results/qwen3-asr-1.7b.json").read_text())
    out = {}
    for talk, r in asr.items():
        units = sentence_units(r["utts"])
        for i, u in enumerate(units):
            prev = units[max(0, i - CTX):i]
            ctx_src = "\n".join(p["src"] for p in prev) or "(none)"
            if llm.mt:
                u["ko_plain"], u["t_plain"] = llm.chat(None, (
                    "Translate the following text into Korean. Note that you should only output the "
                    f"translated result without any additional explanation:\n\n{u['src']}"))
                u["ko_aware"], u["t_aware"] = llm.chat(None, (
                    f"[Background Information]\nPrevious sentences of the same talk (speech recognition output):\n{ctx_src}\n\n"
                    "Please translate the following text into Korean, taking the provided background "
                    f"information into consideration.\n\n[Source Text]\n{u['src']}"))
                continue
            u["corrected"], u["t_correct"] = llm.chat(
                CORRECT_SYS, f"Previous sentences:\n{ctx_src}\n\nCurrent sentence:\n{u['src']}")
            u["ko_plain"], u["t_plain"] = llm.chat(PLAIN_SYS, u["src"])
            u["ko_corr"], u["t_corr"] = llm.chat(PLAIN_SYS, u["corrected"])
            ctx_pairs = "\n".join(f"EN: {p['src']}\nKO: {p['ko_aware']}" for p in prev) or "(none)"
            u["ko_aware"], u["t_aware"] = llm.chat(
                AWARE_SYS, f"Previous sentences and their translations:\n{ctx_pairs}\n\nCurrent sentence:\n{u['src']}")
        out[talk] = units
        print(name, talk, len(units), "units", flush=True)
        Path(f"results/trans_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    for n in sys.argv[1:] or list(MODELS):
        run(n)
