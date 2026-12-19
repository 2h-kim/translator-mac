import sys, json, yt_dlp
queries = {
 "indian":   ["TED Shashi Tharoor why nations should pursue soft power", "TED Devdutt Pattanaik East vs West myths", "TED Kiran Bedi a police chief with a difference", "TED Pranav Mistry SixthSense"],
 "chinese":  ["TED Yang Lan the generation that's remaking China", "TED Kai-Fu Lee how AI can save our humanity"],
 "singapore":["TED Kishore Mahbubani how the West can adapt to a rising Asia", "TED Chade-Meng Tan everyday compassion at Google"],
 "british":  ["TED Ken Robinson do schools kill creativity"],
 "us":       ["TED Brene Brown the power of vulnerability"],
 "other":    ["TED Hans Rosling the best stats you've ever seen", "TED Chimamanda Adichie the danger of a single story"],
}
opts = {"quiet": True, "no_warnings": True, "skip_download": True}
with yt_dlp.YoutubeDL(opts) as ydl:
    for accent, qs in queries.items():
        for q in qs:
            try:
                r = ydl.extract_info(f"ytsearch2:{q}", download=False)
            except Exception as e:
                print(accent, "ERR", q, str(e)[:100]); continue
            for e in r.get("entries", []):
                subs = e.get("subtitles") or {}
                en = [k for k in subs if k.startswith("en")]
                print(f"{accent}\t{e['id']}\t{e.get('duration')}\tmanual_en={en}\t{e.get('channel')}\t{e.get('title')[:70]}")
