import json, glob, os, statistics as st
res = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob("results/*.json"))}
files = sorted(next(iter(res.values())))
print(f"{'WER %':22s}" + "".join(f"{m:>22s}" for m in res))
for f in files:
    print(f"{f:22s}" + "".join(f"{res[m][f]['wer']*100:22.1f}" for m in res))
print(f"{'MEAN':22s}" + "".join(f"{st.mean(res[m][f]['wer'] for f in files)*100:22.1f}" for m in res))
for key, label in [("lat_median","latency median s"),("lat_p95","latency p95 s"),("lat_max","latency max s"),("rtf","RTF")]:
    print(f"{label:22s}" + "".join(f"{st.mean(res[m][f][key] for f in files):22.3f}" for m in res))
print("\nerror breakdown (sub/del/ins per 100 ref words)")
for f in files:
    print(f"{f:22s}" + "".join(f"{'%.1f/%.1f/%.1f' % tuple(100*res[m][f][k]/res[m][f]['ref_words'] for k in ('sub','del','ins')):>22s}" for m in res))
r = res[next(iter(res))][files[0]]
print("\nutterances/file ~", r["n_utts"], " median utt sec", round(r["utt_median_sec"],1))
