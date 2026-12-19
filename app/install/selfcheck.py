"""Checks an installation: models on disk, engine runs with the network blocked, latency, saving, minutes.
usage: selfcheck.py [--minutes] [--clip WAV] [--mt REPO] [--seconds N]
Run it with the installed Python:  ~/LiveCaption/venv/bin/python selfcheck.py"""
import argparse, json, os, shutil, statistics, struct, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.join(os.path.dirname(HERE), "engine")
NO_NET = "(version 1)(allow default)(deny network*)"
TARGET_MEDIAN, TARGET_P95 = 2.5, 4.0
results = []


def note(ok, name, detail=""):
    results.append(ok)
    print(f"[{'통과' if ok else '실패'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def sandboxed(cmd):
    """Run under a sandbox profile that denies all network access, when the tool is available."""
    return (["/usr/bin/sandbox-exec", "-p", NO_NET] + cmd) if os.path.exists("/usr/bin/sandbox-exec") else cmd


def run_engine(clip, seconds, mt, sessions_dir):
    import numpy as np, soundfile as sf
    audio, sr = sf.read(clip, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == 16000, "test clip must be 16 kHz"
    audio = audio[: int(seconds * sr)]
    env = dict(os.environ, SESSIONS_DIR=sessions_dir, GLOSSARY=os.path.join(HERE, "test", "glossary.tsv"))
    if mt:
        env["MT_MODEL"] = mt
    p = subprocess.Popen(sandboxed([sys.executable, os.path.join(ENGINE_DIR, "engine.py")]),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    ready = threading.Event(); lat = []; info = {"final": 0, "ko": [], "t": []}
    def reader():
        for line in p.stdout:
            ev = json.loads(line)
            if ev["type"] in ("ready", "fatal"):
                info.update(ev); ready.set()
            elif ev["type"] == "final": info["final"] += 1
            elif ev["type"] == "trans_done":
                lat.append(ev["latency"]); info["ko"].append(ev["text"]); info["t"].append(time.perf_counter())
            elif ev["type"] == "session": info["dir"] = ev["dir"]
    threading.Thread(target=reader, daemon=True).start()
    t_load = time.perf_counter()
    if not ready.wait(300) or info.get("type") == "fatal":
        p.kill(); return None, info
    info["load_sec"] = time.perf_counter() - t_load
    t0 = time.perf_counter(); step = 1600
    for i in range(0, len(audio), step):
        chunk = audio[i:i + step].astype("<f4").tobytes()
        try:
            p.stdin.write(struct.pack("<BI", 0, len(chunk)) + chunk); p.stdin.flush()
        except BrokenPipeError:
            break
        time.sleep(max(0, t0 + (i + step) / 16000 - time.perf_counter()))
    info["t0"] = t0
    p.stdin.close(); p.wait(timeout=120)
    return lat, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=os.path.join(HERE, "test", "test_2min.wav"))
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--mt", default="")
    ap.add_argument("--minutes", action="store_true", help="also generate minutes from the test session")
    a = ap.parse_args()

    import platform
    note(platform.machine() == "arm64", "Apple Silicon", platform.machine())
    try:
        import mlx.core as mx, mlx_lm, mlx_audio, silero_vad, torch  # noqa: F401
        note(True, "Python 패키지", f"mlx {mx.__version__}")
        import importlib.util
        note(importlib.util.find_spec("onnxruntime") is None, "onnxruntime 없음 (사용 통계를 밖으로 보내는 패키지)",
             "" if importlib.util.find_spec("onnxruntime") is None else "venv/bin/python -m pip uninstall -y onnxruntime 로 지우세요")
    except Exception as e:  # noqa: BLE001
        note(False, "Python 패키지", repr(e)); return finish()

    sys.path.insert(0, HERE)
    import download_models as dm
    for name, repo, _ in dm.REQUIRED:
        note(dm.have(repo), f"모델: {name}", repo)
    for name, repo, _ in dm.MINUTES + dm.BIG_MT:
        print(f"[{'있음' if dm.have(repo) else '없음'}] 선택 모델: {name} — {repo}")
    if not all(results):
        return finish()

    if not os.path.exists(a.clip):
        print(f"시험 음성이 없습니다: {a.clip}\n영어 음성 파일(16 kHz mono wav)을 --clip 으로 지정하면 엔진·지연·기록까지 점검합니다.")
        return finish()
    work = tempfile.mkdtemp(prefix="livecaption-check-")
    print(f"엔진 시험: {a.seconds:.0f}초 분량을 실시간 속도로 넣습니다 (네트워크 차단 상태)…", flush=True)
    lat, info = run_engine(a.clip, a.seconds, a.mt, work)
    if lat is None:
        note(False, "엔진 시작", str(info.get("message", "ready 신호 없음"))); return finish()
    note(True, "네트워크 차단 상태에서 엔진 시작", f"모델 불러오기 {info['load_sec']:.1f}초, 번역 모델 {info.get('mt')}")
    note(len(lat) >= 3, "인식·번역 결과", f"{len(lat)}문장")
    if lat:
        s = sorted(lat); med = statistics.median(s); p95 = s[max(0, int(len(s) * 0.95) - 1)]
        note(med <= TARGET_MEDIAN and p95 <= TARGET_P95, "지연(말 끝 → 번역 완료)",
             f"중앙값 {med:.2f}초 (목표 {TARGET_MEDIAN}), 95% {p95:.2f}초 (목표 {TARGET_P95}), 최대 {s[-1]:.2f}초")
        if a.seconds >= 1200:          # long run: does latency drift upward?
            first = [l for l, t in zip(lat, info["t"]) if t - info["t0"] <= 600]
            last = [l for l, t in zip(lat, info["t"]) if t - info["t0"] > a.seconds - 600]
            if first and last:
                m1, m2 = statistics.median(first), statistics.median(last)
                note(m2 <= m1 * 1.2, "지연 증가 여부", f"처음 10분 {m1:.2f}초 → 마지막 10분 {m2:.2f}초")
        ko = " ".join(info["ko"])
        note("소프트 파워" in ko, "용어집 적용", "soft power → 소프트 파워")
    d = info.get("dir", "")
    saved = os.path.exists(os.path.join(d, "transcript.jsonl")) and os.path.exists(os.path.join(d, "transcript.md"))
    note(saved, "기록 저장", d)
    if a.minutes and saved:
        import re
        print("회의록 시험 (네트워크 차단 상태)…", flush=True)
        r = subprocess.run(sandboxed([sys.executable, os.path.join(ENGINE_DIR, "minutes.py"), d]),
                           capture_output=True, text=True)
        path = os.path.join(d, "minutes.md")
        text = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
        stamps = len(re.findall(r"\(\d{2}:\d{2}:\d{2}\)", text))
        last = (r.stdout.strip().splitlines() or ["{}"])[-1]
        note(r.returncode == 0 and "## 요약" in text and stamps >= 3, "회의록 생성", f"시각 표기 {stamps}곳, {last[:120]}")
    print(f"시험 결과물: {work}")
    finish()


def finish():
    print("\n결과: " + ("모두 통과" if all(results) else f"실패 {results.count(False)}건"))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
