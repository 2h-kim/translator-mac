"""Glossary suggestions from saved sessions, fully on this Mac.

usage: suggest.py SESSION_DIR [SESSION_DIR ...] [--glossary FILE] [--model REPO_OR_DIR] [--max N] [--no-translate]
Reads each SESSION_DIR/transcript.jsonl, picks names and terms that keep coming up and are not in the
glossary yet, and proposes a Korean rendering for each with the translation model.
Prints JSON lines: {"type":"terms","items":[{"term","ko","count","example"}]} then {"type":"done",..}
Words listed in FILE.skip (one per line, turned down earlier) are not proposed again.
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"                 # never touch the network at run time, whatever the caller's environment says
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.umask(0o077)                                     # transcripts and notes are readable by this user only
import sys
sys.modules["onnxruntime"] = None                   # its usage-statistics client must never load in this process

import argparse
import collections
import glob
import json
import re
import sys
import time

MT_REPO = os.environ.get("MT_MODEL", "mlx-community/Hy-MT2-1.8B-4bit")
TERM_PROMPT = ("Translate the following text into Korean. Note that you should only output the translated "
               "result without any additional explanation:\n\n{src}")
WORD = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9]*(?:[-'’][A-Za-zÀ-ÿ0-9]+)*")
STOP = set("""a about above after again against all almost also although always am among an and another any anybody
anyone anything are aren't around as at back be because been before being below between both but by came can can't
cannot come could couldn't did didn't do does doesn't doing don't done down during each either else enough even ever
every everybody everyone everything few first for from get gets getting go goes going gone got had hadn't has hasn't
have haven't having he he's her here here's hers herself him himself his how however i i'd i'll i'm i've if in into
is isn't it it's its itself just kind know last least less let let's like little lot lots made make makes many may
maybe me might mine more most much must my myself need never new next no nobody none nor not nothing now of off often
oh ok okay on once one only onto or other others our ours ourselves out over own people per perhaps please put quite
rather really right said same say says see seen shall she she's should shouldn't since so some somebody someone
something sometimes still such take than thank thanks that that's the their theirs them themselves then there there's
these they they'd they'll they're they've thing things think this those though three through time to today together
too toward two under until up upon us use used very want was wasn't way we we'd we'll we're we've well went were
weren't what what's when where whether which while who who's whom whose why will with within without won't would
wouldn't yeah year years yes yet you you'd you'll you're you've your yours yourself yourselves
monday tuesday wednesday thursday friday saturday sunday january february march april june july august september
october november december mr mrs ms dr um uh hmm actually basically going got lot bit sort
zero four five six seven eight nine ten eleven twelve twenty thirty forty fifty sixty seventy eighty ninety
hundred thousand million billion trillion point percent half second third""".split())


def emit(**ev):
    print(json.dumps(ev, ensure_ascii=False), flush=True)


def local_path(repo):
    if os.path.isdir(repo):
        return repo
    hub = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
    snaps = sorted(glob.glob(os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"model not downloaded: {repo}")
    return snaps[-1]


def read_sentences(dirs):
    out = []
    for d in dirs:
        path = os.path.join(d, "transcript.jsonl")
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            src = rec.get("src", "") if isinstance(rec, dict) else ""
            if not isinstance(src, str):
                continue
            out += [s.strip() for s in re.split(r"(?<=[.?!…])\s+", src) if s.strip()]
    return list(dict.fromkeys(out))              # the same sentence twice is one piece of evidence


def known(glossary):
    have = set()
    for path in (glossary, glossary + ".skip" if glossary else ""):
        if path and os.path.exists(path):
            for line in open(path, encoding="utf-8", errors="replace"):
                a = line.partition("\t")[0].strip()
                if a and not a.startswith("#"):
                    have.add(a.lower())
    return have


def special(w):
    """Acronyms and mixed spellings: API, GPT-4, iPhone, k8s."""
    if w.lower() in STOP:
        return False
    return (len(w) >= 2 and w.isupper()) or any(c.isdigit() for c in w) or any(c.isupper() for c in w[1:])


def candidates(sentences, min_count, pieces=None):
    """pieces(word) -> number of tokenizer pieces; a word the model holds as one piece is too common to need help."""
    toks = [[re.sub(r"['’]s$", "", w) for w in WORD.findall(s)] for s in sentences]
    lower_seen = {w for ws in toks for w in ws if w[0].islower()}
    mid_caps = {w for ws in toks for w in ws[1:] if w[0].isupper()}

    def name_like(w, first):
        if not w[0].isupper() or w.lower() in STOP or len(w) < 2:
            return False
        if special(w):
            return True
        if w.lower() in lower_seen:              # also written in lower case somewhere: an ordinary word
            return False
        return (not first) or w in mid_caps      # a capital at the start of a sentence proves nothing by itself

    count, example = collections.Counter(), {}

    def add(term, s):
        count[term] += 1
        example.setdefault(term, s)

    for s, ws in zip(sentences, toks):
        run = []
        for i, w in enumerate(ws + [""]):
            if w and (name_like(w, i == 0) or (special(w) and w.lower() not in STOP)):
                run.append(w)
                continue
            if run:
                add(" ".join(run[:4]), s)
                if len(run) > 1:
                    for r in run[:4]:
                        add(r, s)
            run = []
        low = [w.lower() for w in ws]
        for i in range(len(low) - 1):            # ordinary-word terms: the same pair of words in several sentences
            g = low[i:i + 2]
            if all(x not in STOP and len(x) > 2 and ws[i + k][0].islower() for k, x in enumerate(g)):
                add(" ".join(g), s)

    keep = {}
    for term, c in count.items():
        phrase = term == term.lower()
        if c < (max(3, min_count) if phrase else min_count):
            continue
        if pieces and " " not in term and not special(term) and pieces(term) < 2:
            continue                             # India, French: every model knows these
        keep[term] = c
    for term in list(keep):                      # "cell phones" and "cell phone" are one term
        if term.endswith("s") and term[:-1] in keep:
            keep[term[:-1]] += keep.pop(term)
    for term in list(keep):                      # "Tharoor" adds nothing next to "Shashi Tharoor" said as often
        for other, c in keep.items():
            if other != term and term in keep and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", other) \
                    and c >= 0.8 * keep[term]:
                del keep[term]
                break
    return keep, example


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--glossary", default="")
    ap.add_argument("--model", default=MT_REPO)
    ap.add_argument("--max", type=int, default=30)
    ap.add_argument("--min", type=int, default=2, help="how many times a word must come up")
    ap.add_argument("--no-translate", action="store_true")
    a = ap.parse_args()

    t0 = time.perf_counter()
    sentences = read_sentences(a.sessions)
    pieces = None
    try:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(local_path(a.model))
        pieces = lambda w: len(tk.encode(" " + w, add_special_tokens=False))
    except Exception as e:
        print(f"no tokenizer, common names are not filtered: {e}", file=sys.stderr)
    keep, example = candidates(sentences, a.min, pieces)
    have = known(a.glossary)
    terms = sorted((t for t in keep if t.lower() not in have), key=lambda t: (-keep[t], t.lower()))[:a.max]
    items = [{"term": t, "ko": "", "count": keep[t], "example": example[t][:160]} for t in terms]

    if items and not a.no_translate:
        try:
            from mlx_lm import generate, load
            model, tok = load(local_path(a.model))
            for it in items:
                p = tok.apply_chat_template([{"role": "user", "content": TERM_PROMPT.format(src=it["term"])}],
                                            add_generation_prompt=True, tokenize=False)
                ko = generate(model, tok, prompt=p, max_tokens=24).strip().splitlines()[0].strip(" .\"'")
                it["ko"] = ko if re.search(r"[가-힣]", ko) else ""    # keep only a Korean answer
        except Exception as e:                   # the list is still useful without the Korean column
            emit(type="note", message=f"번역어 제안을 만들지 못했습니다: {e}")

    emit(type="terms", items=items)
    emit(type="done", sentences=len(sentences), sec=round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
