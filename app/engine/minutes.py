"""Meeting minutes from a saved session, fully on this Mac.

usage: minutes.py SESSION_DIR [--model REPO_OR_DIR] [--out FILE]
Reads SESSION_DIR/transcript.jsonl, writes SESSION_DIR/minutes.md (Korean).
Progress goes to stdout as JSON lines: {"type":"progress","done":i,"total":n}, {"type":"done","path":..,"sec":..}
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"                 # never touch the network at run time, whatever the caller's environment says
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.umask(0o077)                                     # transcripts and notes are readable by this user only
import sys
sys.modules["onnxruntime"] = None                   # its usage-statistics client must never load in this process

import argparse
import glob
import json
import re
import sys
import time

DEFAULT_MODEL = os.environ.get("MINUTES_MODEL", "mlx-community/gemma-4-26b-a4b-it-4bit")
FALLBACK_MODEL = "mlx-community/Qwen3.5-4B-4bit"      # used when the chosen model is not on this Mac
FOREIGN = re.compile(r"[\u4e00-\u9fff\u0e00-\u0e7f\u3040-\u30ff\u0400-\u04ff]")   # scripts that must not appear
CHUNK_WORDS = int(os.environ.get("MINUTES_CHUNK_WORDS", "1800"))          # transcript words per pass; longer sessions are summarized in parts first

RULES = """Rules:
- Write in Korean, in plain declarative sentences (~했습니다 / ~합니다).
- Use only what is in the transcript. Do not add facts, names, numbers, dates, or owners that are not stated.
- The transcript comes from automatic speech recognition, so some words may be misheard. Do not guess at garbled parts.
- "상대" is the other party, "나" is the user of this tool. Use people's names only when the transcript states them.
- Keep product names, people's names and technical terms in their original English spelling.
- Every transcript line starts with its clock time in brackets. End each bullet with the time of the line it is based on, written as (HH:MM:SS)."""

FINAL_FORMAT = """Output exactly this Markdown structure and nothing else:

## 요약
(3 to 5 sentences on what this session was about and its outcome)

## 주요 내용
- (5 to 10 bullets, the main points in the order they came up, each ending with its time, e.g. "- 출시일을 다시 검토했습니다. (10:02:15)")

## 결정 사항
- (each decision that was explicitly made; write "- 없음" if there were none)

## 할 일
- (one bullet per action item, e.g. "- Sarah: 견적서 발송 (금요일까지)"; include follow-ups someone said they would do; leave out the owner or the deadline when it is not stated; write "- 없음" if there were none)

## 확인이 필요한 것
- (open questions or points left unresolved; write "- 없음" if there were none)"""

PART_PROMPT = """Below is part {i} of {n} of a meeting or talk transcript.
Write notes for this part as Korean bullet points: main points, decisions made, action items (with owner and deadline when stated), and open questions. Mark each bullet with one of [내용] [결정] [할 일] [미해결].

{rules}

Transcript part:
{text}"""

FINAL_PROMPT = """Below is {what} of a meeting or talk. Write the minutes.

{rules}

{fmt}

{label}:
{text}"""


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


def read_transcript(session_dir):
    lines = []
    recs = []
    with open(os.path.join(session_dir, "transcript.jsonl"), encoding="utf-8", errors="replace") as f:
        for x in f:
            try:
                r = json.loads(x)
            except ValueError:                   # a line cut short by a crash: skip it, keep the rest
                continue
            if isinstance(r, dict) and r.get("src"):
                recs.append(r)
    for r in sorted(recs, key=lambda r: r.get("start", 0)):
        lines.append(f"[{r.get('time', '')}] {r.get('speaker', '상대')}: {r['src']}")
    return lines


def chunks(lines, limit):
    out, cur, n = [], [], 0
    for ln in lines:
        w = len(ln.split())
        if cur and n + w > limit:
            out.append(cur); cur, n = [], 0
        cur.append(ln); n += w
    if cur:
        out.append(cur)
    return out


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", text.strip())
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out")
    a = ap.parse_args()

    lines = read_transcript(a.session_dir)
    if not lines:
        emit(type="error", message="기록이 비어 있습니다")
        sys.exit(2)

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    t0 = time.perf_counter()
    try:
        path = local_path(a.model)
    except FileNotFoundError:
        emit(type="note", message=f"{a.model} 모델이 없어 {FALLBACK_MODEL}로 만듭니다")
        a.model = FALLBACK_MODEL
        path = local_path(a.model)
    model, tok = load(path)
    sampler = make_sampler(temp=0.3, top_p=0.9)
    lp = make_logits_processors(repetition_penalty=1.05)

    def ask(prompt, max_tokens):
        msgs = [{"role": "user", "content": prompt}]
        try:
            p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        out = ""
        for _ in range(3):          # small models sometimes slip into another script; ask again when that happens
            out = clean(generate(model, tok, prompt=p, max_tokens=max_tokens, sampler=sampler, logits_processors=lp))
            if not FOREIGN.search(out):
                break
        return out

    parts = chunks(lines, CHUNK_WORDS)
    total = len(parts) + (1 if len(parts) > 1 else 0)
    if len(parts) == 1:
        body = ask(FINAL_PROMPT.format(what="the transcript", rules=RULES, fmt=FINAL_FORMAT,
                                       label="Transcript", text="\n".join(parts[0])), 1500)
        emit(type="progress", done=1, total=1)
    else:
        notes = []
        for i, part in enumerate(parts, 1):
            notes.append(f"(부분 {i}, {part[0][:10]} ~ {part[-1][:10]})\n" +
                         ask(PART_PROMPT.format(i=i, n=len(parts), rules=RULES, text="\n".join(part)), 900))
            emit(type="progress", done=i, total=total)
        body = ask(FINAL_PROMPT.format(what="notes taken on each part of the transcript, in order", rules=RULES,
                                       fmt=FINAL_FORMAT, label="Notes", text="\n\n".join(notes)), 1800)
        emit(type="progress", done=total, total=total)

    first, last = lines[0][1:9], lines[-1][1:9]
    head = f"# 회의록\n\n- 시간: {first} ~ {last}\n- 문장 수: {len(lines)}\n- 자동 생성된 요약입니다. 중요한 내용은 transcript.md 원문으로 확인하세요.\n\n"
    out = a.out or os.path.join(a.session_dir, "minutes.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(head + body + "\n")
    emit(type="done", path=out, sec=round(time.perf_counter() - t0, 1), parts=len(parts), model=a.model)


if __name__ == "__main__":
    main()
