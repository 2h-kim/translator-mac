"""Feed wav file(s) to the engine at real-time pace and print what comes back, with latency stats.
usage: feed.py SYSTEM_WAV START DUR [MIC_WAV MIC_START]"""
import json, os, struct, subprocess, sys, threading, time, statistics as st
import numpy as np, soundfile as sf
def clip(path, start, dur):
    a, sr = sf.read(path, dtype="float32", start=int(start * 16000), stop=int((start + dur) * 16000)); return a
dur = float(sys.argv[3])
tracks = {0: clip(sys.argv[1], float(sys.argv[2]), dur)}
if len(sys.argv) > 5: tracks[1] = clip(sys.argv[4], float(sys.argv[5]), dur)
p = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "engine", "engine.py")],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
ready = threading.Event(); lat = []; counts = {"partial": 0, "final": 0, "drop": 0}; rows = {}
def reader():
    for line in p.stdout:
        ev = json.loads(line); t = ev["type"]
        if t == "ready": ready.set()
        elif t == "session": print("session dir:", ev["dir"], flush=True)
        elif t in counts:
            counts[t] += 1
            if t == "final":
                rows[ev["sid"]] = ev
                who = "상대" if ev["stream"] == 0 else "나"
                print(f"[{ev['start']:6.1f}-{ev['end']:6.1f}] {who} EN: {ev['src']}", flush=True)
        elif t == "trans_done":
            lat.append(ev["latency"])
            print(f"{'':19s} KO: {ev['text']}   (latency {ev['latency']}s)", flush=True)
threading.Thread(target=reader, daemon=True).start()
ready.wait()
t0 = time.perf_counter(); step = 1600
for i in range(0, int(dur * 16000), step):
    for sid, audio in tracks.items():
        chunk = audio[i:i + step].astype("<f4").tobytes()
        if chunk: p.stdin.write(struct.pack("<BI", sid, len(chunk)) + chunk)
    p.stdin.flush()
    time.sleep(max(0, t0 + (i + step) / 16000 - time.perf_counter()))
p.stdin.close(); p.wait()
time.sleep(0.3)
lat.sort()
print(f"\nsentences {len(lat)}  partial events {counts['partial']}  merged-away rows {counts['drop']}")
print(f"latency (speech end -> translation done): median {st.median(lat):.2f}s  p95 {lat[int(len(lat)*0.95)-1]:.2f}s  max {lat[-1]:.2f}s")
