"""Caption engine: framed PCM on stdin -> JSON-line events on stdout. No network.

stdin frames : [stream:u8][nbytes:u32 LE][payload]
               stream 0   = system audio ("상대", transcribed + translated), mono float32 LE @16 kHz
               stream 1   = microphone   ("나", transcribed only), same format
               stream 255 = control, payload is JSON:
                   {"cmd":"start","sessions_dir":..,"glossary":..,"endpoint_ms":..,"mic_gate":..}
                   {"cmd":"stop"}
                   {"cmd":"translate","id":n,"text":"한국어 문장"}     typed Korean -> English (no audio)
               Audio that arrives before any control frame opens a session by itself (used by tests);
               closing stdin ends the session and the process.
stdout events: {"type":"ready"}
               {"type":"session","dir":"..."}
               {"type":"partial","sid":n,"stream":s,"src":"..."}       provisional source for row n
               {"type":"final","sid":n,"stream":s,"start":t,"end":t,"src":"..."}
               {"type":"trans_delta","sid":n,"text":"..."}             cumulative Korean
               {"type":"trans_done","sid":n,"text":"...","latency":x,"asr_sec":a,"mt_sec":m}
               {"type":"drop","sid":n}                                 row merged into an earlier one
               {"type":"session_end","dir":"...","sentences":n}
               {"type":"compose_delta","id":n,"text":"..."} / {"type":"compose_done","id":n,"text":"...","sec":x}
Session files: <dir>/transcript.jsonl (appended per sentence), <dir>/transcript.md (at session end).
"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"                 # never touch the network at run time, whatever the caller's environment says
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.umask(0o077)                                     # transcripts and notes are readable by this user only
sys.modules["onnxruntime"] = None                   # its usage-statistics client must never load in this process

import datetime
import glob
import itertools
import json
import queue
import re
import struct
import sys
import threading
import time

import numpy as np

SR = 16000
FRAME = 512                                   # Silero VAD window at 16 kHz
PAD = int(0.1 * SR)
ON, OFF = 0.5, 0.35                           # speech probability thresholds
MAX_SEG = int(10.0 * SR)                      # unbroken speech longer than this is cut
CUT_WINDOW = int(2.0 * SR)                    # ...at the quietest point of its last 2 s
SOFT1, SOFT1_SIL = int(5.0 * SR), int(0.25 * SR)   # after 5 s of unbroken speech a 0.25 s pause is enough
SOFT2, SOFT2_SIL = int(7.5 * SR), int(0.1 * SR)    # after 7.5 s, 0.1 s
WAIT_SHORT = int(1.0 * SR)                    # extra wait for a short fragment that ends with punctuation
WAIT_OPEN = int(2.0 * SR)                     # extra wait for text with no sentence-final punctuation
PARTIAL_EVERY = int(1.5 * SR)
MIN_WORDS = 4
LAG_WARN = float(os.environ.get("LAG_WARN", "6"))     # seconds behind speech before the app is told
CONTROL = 255

HERE = os.path.dirname(os.path.abspath(__file__))
ASR_REPO = os.environ.get("ASR_MODEL", "mlx-community/Qwen3-ASR-1.7B-4bit")
MT_REPO = os.environ.get("MT_MODEL", "mlx-community/Hy-MT2-1.8B-4bit")
DEFAULTS = {
    "sessions_dir": os.environ.get("SESSIONS_DIR", os.path.join(os.path.dirname(os.path.dirname(HERE)), "sessions")),
    "glossary": os.environ.get("GLOSSARY", os.path.join(HERE, "glossary.tsv")),
    "endpoint_ms": float(os.environ.get("ENDPOINT_MS", "400")),
    "mic_gate": os.environ.get("MIC_GATE", "0") == "1",
    "diarize": os.environ.get("DIARIZE", "0") == "1",
}
SPK_REPO = os.environ.get("SPEAKER_MODEL", "aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX")

STYLE = "formal polite spoken Korean, every sentence ending in 합니다/습니다 style (존댓말)"
EN_PROMPT = ("Translate the following text into English. Note that you should only output the translated "
             "result without any additional explanation:\n\n{src}")
MT_PROMPT = ("Please translate the following text into Korean. Note that the translation style must "
             "strictly conform to [" + STYLE + "]:\n\n{src}")
SPEAKER = {0: "상대", 1: "나"}

_out_lock = threading.Lock()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def emit(**ev):
    with _out_lock:
        sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def local_path(repo):
    """Resolve a hub repo id to its cached snapshot folder so loading needs no network."""
    if os.path.isdir(repo):
        return repo
    hub = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
    snaps = sorted(glob.glob(os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"model not downloaded: {repo}")
    return snaps[-1]


def load_glossary(path):
    """Glossary file, one entry per line. Lines starting with # are ignored.
         term<TAB>Korean   recognition hint + fixed translation
         term              recognition hint only
    Returns (translation pairs, recognition hints)."""
    terms, hot = [], []
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            a, _, b = line.partition("\t")
            a, b = a.strip(), b.strip()
            if not a:
                continue
            if a not in hot:
                hot.append(a)
            if b:
                terms.append((a, b))
    return terms, hot


def complete_sentence(text):
    return bool(re.search(r"[.?!…][\"')\]]*$", text)) and len(text.split()) >= MIN_WORDS


class Utt:
    """One closed stretch of speech waiting for recognition / commit."""

    def __init__(self, stream, sid, start, end, audio, forced=False):
        self.stream, self.sid, self.start, self.end, self.audio = stream, sid, start, end, audio
        self.forced = forced          # cut out of running speech: commit as soon as recognized
        self.contested = False        # new speech began before this was recognized
        self.text = None
        self.deadline = None
        self.asr_sec = 0.0


class Stream:
    def __init__(self, idx, vad, session):
        self.idx, self.vad, self.session = idx, vad, session
        self.buf = np.zeros(0, dtype=np.float32)
        self.hist = np.zeros(0, dtype=np.float32)
        self.hist_off = 0
        self.n = 0
        self.t0 = None                # wall clock of sample 0
        self.in_speech = False
        self.seg_start = 0
        self.sid = None
        self.sil = 0
        self.probs = []               # (sample index at frame end, speech probability) for the open segment
        self.pending = None           # recognized-or-in-flight utterance not yet committed
        self.last_partial = 0
        self.partial_busy = False
        self.speech_spans = []        # (start, end) of closed speech, for microphone gating

    def audio(self, a, b):
        return self.hist[a - self.hist_off: b - self.hist_off].copy()


class Vad:
    """Silero VAD (16 kHz) computed with numpy from the weights that ship inside the silero_vad package.

    The network is tiny (STFT, four convolutions, one LSTM cell), so it needs no runtime of its own.
    onnxruntime must not be used here or anywhere else: version 1.32 carries a usage-statistics client
    that keeps a device id under ~/Library/Application Support/Microsoft and uploads machine details."""

    def __init__(self):
        import importlib.util
        from safetensors.numpy import load_file
        folder = importlib.util.find_spec("silero_vad").submodule_search_locations[0]     # located, not imported
        w = load_file(os.path.join(folder, "data", "silero_vad_16k.safetensors"))
        self.stft = w["stft_conv.weight"][:, 0, :]                                        # (258, 256)
        self.convs = [(w[f"conv{i}.weight"], w[f"conv{i}.bias"], stride) for i, stride in ((1, 1), (2, 2), (3, 2), (4, 1))]
        self.w_ih, self.w_hh = w["lstm_cell.weight_ih"], w["lstm_cell.weight_hh"]
        self.b = w["lstm_cell.bias_ih"] + w["lstm_cell.bias_hh"]
        self.out_w, self.out_b = w["final_conv.weight"][0, :, 0], float(w["final_conv.bias"][0])
        self.reset_states()

    def reset_states(self):
        self.h = np.zeros(128, dtype=np.float32)
        self.c = np.zeros(128, dtype=np.float32)
        self.ctx = np.zeros(64, dtype=np.float32)

    @staticmethod
    def conv(x, weight, bias, stride):
        """x (channels, time), weight (out, channels, 3), padding 1."""
        x = np.pad(x, ((0, 0), (1, 1)))
        win = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1)[:, ::stride, :]     # (channels, time_out, 3)
        flat = win.transpose(1, 0, 2).reshape(win.shape[1], -1)                           # (time_out, channels * 3)
        return np.maximum(weight.reshape(len(weight), -1) @ flat.T + bias[:, None], 0)

    def __call__(self, frame):
        x = np.concatenate([self.ctx, np.asarray(frame, dtype=np.float32)])
        self.ctx = x[-64:]
        x = np.pad(x, (0, 64), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x, 256)[::128]                 # (4, 256)
        spec = frames @ self.stft.T                                                       # (4, 258)
        x = np.sqrt(spec[:, :129] ** 2 + spec[:, 129:] ** 2).T                            # (129, 4)
        for weight, bias, stride in self.convs:
            x = self.conv(x, weight, bias, stride)
        gates = self.w_ih @ x[:, 0] + self.w_hh @ self.h + self.b
        i, f, g, o = np.split(gates, 4)
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        self.c = sig(f) * self.c + sig(i) * np.tanh(g)
        self.h = sig(o) * np.tanh(self.c)
        return float(sig(self.out_w @ np.maximum(self.h, 0) + self.out_b))


class Speakers:
    """Tells the people on the system stream apart, one decision per sentence, as the talk goes on.

    Each sentence gets a voice embedding. It joins the closest known voice when similar enough, otherwise
    it starts a new one. Short clips carry too little voice to open a new speaker, so they join the closest
    voice or stay with whoever spoke last. Thresholds come from test/ measurements on 7 speakers:
    same voice >= 2 s scores 0.5-0.75, different voices stay under 0.28 in 99% of pairs."""
    NEW, SHORT_OK, MIN_NEW, SHORT = 0.30, 0.25, 2.0, 1.5

    def __init__(self):
        self.cents, self.last = [], None

    def assign(self, emb, seconds):
        sims = [float(emb @ (c / np.linalg.norm(c))) for c in self.cents]
        best = int(np.argmax(sims)) if sims else None
        if best is None:
            self.cents.append(emb.copy()); k = 0
        elif seconds < self.SHORT:
            k = best if sims[best] >= self.SHORT_OK else (self.last if self.last is not None else best)
        elif sims[best] >= self.NEW:
            k = best
            self.cents[k] = self.cents[k] + emb
        elif seconds >= self.MIN_NEW:
            self.cents.append(emb.copy()); k = len(self.cents) - 1
        else:
            k = self.last if self.last is not None else best
        self.last = k
        return k + 1


class Session:
    """Everything that belongs to one start..stop run."""

    def __init__(self, cfg):
        self.endpoint = int(float(cfg["endpoint_ms"]) / 1000 * SR)
        self.mic_gate = bool(cfg["mic_gate"])
        self.speakers = Speakers() if cfg.get("diarize") else None
        self.cfg_glossary = cfg["glossary"]
        self.terms, hot = load_glossary(cfg["glossary"])
        self.hot = hot or None
        self.streams = {}
        self.records = []
        self.eof = False
        self.started = datetime.datetime.now()
        self.dir = os.path.join(os.path.expanduser(cfg["sessions_dir"]), self.started.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.jsonl = open(os.path.join(self.dir, "transcript.jsonl"), "a", encoding="utf-8")

    def write_markdown(self):
        recs = sorted(self.records, key=lambda r: r["start"])
        lines = [f"# 세션 기록 {self.started.strftime('%Y-%m-%d %H:%M')}", ""]
        for r in recs:
            lines.append(f"**[{r['time']}] {r['speaker']}**  ")
            lines.append(r["src"] + ("  " if r["ko"] else ""))
            if r["ko"]:
                lines.append(r["ko"])
            lines.append("")
        with open(os.path.join(self.dir, "transcript.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.q = queue.PriorityQueue()
        self.seq = itertools.count()
        self.waiting = 0
        self.sids = itertools.count(1)
        self.busy = False
        self.session = None
        self.vads = {}                # stream index -> VAD model (reused across sessions)

    def put(self, prio, kind, payload):
        if kind in ("asr", "mt"):
            self.waiting += 1                # sentences not yet recognized or translated
        self.q.put((prio, next(self.seq), kind, payload))

    # ---- control -----------------------------------------------------------------------------
    def start_session(self, cfg=None):
        with self.lock:
            if self.session is not None:
                self.end_session()
            c = dict(DEFAULTS)
            c.update({k: v for k, v in (cfg or {}).items() if k in DEFAULTS and v not in (None, "")})
            try:
                self.session = Session(c)
            except OSError as e:                    # the folder for transcripts cannot be written
                log(f"cannot start a session in {c.get('sessions_dir')}: {e!r}")
                emit(type="fatal", message=f"기록 폴더에 쓸 수 없습니다: {c.get('sessions_dir')}")
                os._exit(3)
            for v in self.vads.values():
                v.reset_states()
            emit(type="session", dir=self.session.dir)
            log(f"session started: {self.session.dir}, recognition hints {len(self.session.hot or [])}, fixed translations {len(self.session.terms)}")

    def end_session(self):
        """Flush open speech, then queue the job that writes the files and reports the end."""
        with self.lock:
            ses = self.session
            if ses is None:
                return
            ses.eof = True
            for st in ses.streams.values():
                if st.in_speech:
                    self.close(st, st.n, forced=True)
                    st.in_speech = False
                u, st.pending = st.pending, None
                if u is not None and u.text is not None:
                    self.commit(u)
                elif u is not None:
                    u.forced = True
            self.session = None
        # sorts after everything already queued; jobs queued by later commits (prio 1) still run first
        self.put(8, "end", ses)

    def control(self, payload):
        try:
            msg = json.loads(payload.decode("utf-8"))
        except Exception as e:      # noqa: BLE001
            log("bad control frame", e)
            return
        if msg.get("cmd") == "start":
            self.start_session(msg)
        elif msg.get("cmd") == "stop":
            self.end_session()
        elif msg.get("cmd") == "translate" and str(msg.get("text", "")).strip():
            self.put(1, "compose", (msg.get("id", 0), str(msg["text"]).strip(), self.session))

    # ---- audio side (reader thread) ----------------------------------------------------------
    def stream(self, ses, idx):
        if idx not in ses.streams:
            if idx not in self.vads:
                self.vads[idx] = Vad()
            ses.streams[idx] = Stream(idx, self.vads[idx], ses)
        return ses.streams[idx]

    def feed(self, idx, samples, autostart=False):
        if idx not in SPEAKER:
            return                                  # not a stream this engine knows
        # a broken driver can hand over NaN or huge values; one such sample poisons the detector state for good
        samples = np.clip(np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        if self.session is None:
            if not autostart:
                return                              # audio outside a session is ignored
            self.start_session()
        ses = self.session
        st = self.stream(ses, idx)
        if st.t0 is None:
            st.t0 = time.perf_counter()
            if len([x for x in ses.streams.values() if x.t0 is not None]) == 1:
                ses.started = datetime.datetime.now()
        st.buf = np.concatenate([st.buf, samples])
        while len(st.buf) >= FRAME:
            frame, st.buf = st.buf[:FRAME], st.buf[FRAME:]
            p = st.vad(frame)
            with self.lock:
                if self.session is not ses:
                    return
                st.hist = np.concatenate([st.hist, frame])
                st.n += FRAME
                self.on_frame(st, p)

    def on_frame(self, st, p):
        n, ses = st.n, st.session
        if not st.in_speech:
            if p >= ON:
                st.in_speech, st.sil, st.probs = True, 0, []
                start = max(st.hist_off, n - FRAME - PAD)
                u = st.pending
                if u is not None and u.text is not None:      # fragment still waiting: continue it
                    st.seg_start, st.sid, st.pending = u.start, u.sid, None
                else:
                    st.seg_start, st.sid = start, next(self.sids)
                    if u is not None:
                        u.contested = True                    # decided when its recognition returns
                st.last_partial = n
            elif st.pending is not None and st.pending.deadline is not None and n >= st.pending.deadline:
                u, st.pending = st.pending, None
                self.commit(u)
        else:
            st.probs.append((n, p))
            st.sil = st.sil + 1 if p < OFF else 0
            length = n - st.seg_start
            need = ses.endpoint if length < SOFT1 else (SOFT1_SIL if length < SOFT2 else SOFT2_SIL)
            if st.sil * FRAME >= min(need, ses.endpoint):
                end = min(n, n - st.sil * FRAME + PAD)
                # a cut on a shortened pause is mid-speech: commit it without waiting for a continuation
                self.close(st, end, forced=need < ses.endpoint and st.sil * FRAME < ses.endpoint)
                st.in_speech = False
            elif length >= MAX_SEG:
                cand = [(pp, i) for i, pp in st.probs if n - CUT_WINDOW <= i <= n - int(0.3 * SR)]
                cut = min(cand)[1] if cand else n
                self.close(st, cut, forced=True)
                st.seg_start, st.sid = cut, next(self.sids)
                st.probs = [(i, pp) for i, pp in st.probs if i > cut]
                st.last_partial = n
            elif (n - st.last_partial >= PARTIAL_EVERY and not st.partial_busy
                  and not self.busy and self.q.empty()):
                st.partial_busy, st.last_partial = True, n
                self.put(2, "partial", (st, st.sid, st.audio(st.seg_start, n)))
        # drop history nobody can still need
        keep_from = min(([st.seg_start] if st.in_speech else [n - SR])
                        + ([st.pending.start] if st.pending is not None else []))
        if keep_from - st.hist_off > SR * 5:
            st.hist, st.hist_off = st.hist[keep_from - st.hist_off:], keep_from

    def close(self, st, end, forced):
        if end - st.seg_start < int(0.25 * SR):
            return
        u = Utt(st, st.sid, st.seg_start, end, st.audio(st.seg_start, end), forced=forced)
        st.speech_spans = [s for s in st.speech_spans if s[1] > end - 30 * SR] + [(u.start, u.end)]
        old = st.pending
        if old is not None:                 # an earlier one is still unresolved: let it stand alone
            old.forced = True
            if old.text is not None:
                self.commit(old)
        st.pending = None if forced else u
        self.put(0, "asr", u)

    # ---- model side (worker thread) ----------------------------------------------------------
    def on_asr(self, u, text):
        st, ses = u.stream, u.stream.session
        u.text = text
        if not text:
            if st.pending is u:
                st.pending = None
            emit(type="drop", sid=u.sid)
            return
        emit(type="partial", sid=u.sid, stream=st.idx, src=text)
        done = complete_sentence(text)
        if u.forced or ses.eof or st.pending is not u:
            if st.pending is u:
                st.pending = None
            self.commit(u)
        elif u.contested:
            st.pending = None
            if done or not st.in_speech:
                self.commit(u)
            else:                                   # join the fragment to the speech now in progress
                emit(type="drop", sid=st.sid)
                st.seg_start, st.sid = u.start, u.sid
        elif done:
            st.pending = None
            self.commit(u)
        else:
            wait = WAIT_SHORT if re.search(r"[.?!…][\"')\]]*$", text) else WAIT_OPEN
            u.deadline = u.end + ses.endpoint + wait

    def commit(self, u):
        st, ses = u.stream, u.stream.session
        if st.idx == 1 and ses.mic_gate and self.overlaps_system(u):
            emit(type="drop", sid=u.sid)
            return
        if st.idx == 0 and ses.speakers is not None and getattr(u, "emb", None) is not None:
            u.speaker = ses.speakers.assign(u.emb, (u.end - u.start) / SR)
        emit(type="final", sid=u.sid, stream=st.idx, start=round(u.start / SR, 2),
             end=round(u.end / SR, 2), src=u.text, speaker=getattr(u, "speaker", 0))
        if st.idx == 0:
            self.put(1, "mt", u)
        else:
            self.record(u, None)

    def overlaps_system(self, u):
        sysst = u.stream.session.streams.get(0)
        if sysst is None:
            return False
        spans = list(sysst.speech_spans) + ([(sysst.seg_start, sysst.n)] if sysst.in_speech else [])
        ov = sum(max(0, min(u.end, b) - max(u.start, a)) for a, b in spans)
        return ov > 0.5 * (u.end - u.start)

    def record(self, u, ko):
        ses = u.stream.session
        who = f"화자 {u.speaker}" if getattr(u, "speaker", 0) else SPEAKER.get(u.stream.idx, str(u.stream.idx))
        rec = {"sid": u.sid, "speaker": who,
               "start": round(u.start / SR, 2), "end": round(u.end / SR, 2),
               "time": (ses.started + datetime.timedelta(seconds=u.start / SR)).strftime("%H:%M:%S"),
               "src": u.text, "ko": ko}
        ses.records.append(rec)
        if not ses.jsonl.closed:
            ses.jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ses.jsonl.flush()

    @staticmethod
    def mt_prompt(ses, src):
        hits = [(a, b) for a, b in ses.terms if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", src, re.I)]
        head = ""
        if hits:
            head = "Reference the following translations:\n" + "\n".join(f"{a} translates to {b}" for a, b in hits) + "\n\n"
        return head + MT_PROMPT.format(src=src)

    def worker(self):
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        try:
            path = local_path(ASR_REPO)
            try:
                asr = load_model(path)
            except ValueError:
                # some models are identified by their repo name, which a snapshot folder path does not carry;
                # HF_HUB_OFFLINE keeps this lookup inside the local cache
                asr = load_model(ASR_REPO)
        except FileNotFoundError as e:
            emit(type="fatal", message=f"인식 모델이 없습니다: {ASR_REPO} (install/download_models.py --model 로 먼저 받아 주세요)")
            log(repr(e))
            os._exit(3)
        except Exception as e:
            emit(type="fatal", message=f"인식 모델을 불러오지 못했습니다: {ASR_REPO} ({type(e).__name__}: {e})")
            log(repr(e))
            os._exit(3)

        spk = None                     # voice embedding model, optional
        try:
            from mlx_audio.codec.models.ecapa_tdnn import EcapaSpeakerEmbeddingExtractor
            spk = EcapaSpeakerEmbeddingExtractor.from_pretrained(SPK_REPO)
            spk.encode(mx.array(np.zeros(SR, dtype=np.float32)))
        except Exception as e:
            log(f"speaker model not available ({type(e).__name__}); speakers will not be told apart")

        def voice(u):
            """Voice embedding of a system-stream utterance, or None."""
            if spk is None or u.stream.idx != 0 or u.stream.session.speakers is None:
                return None
            try:
                e = np.array(spk.encode(mx.array(u.audio))).reshape(-1).astype(np.float32)
                n = float(np.linalg.norm(e))
                return e / n if n > 0 else None
            except Exception as ex:
                log("voice embedding failed: " + repr(ex))
                return None

        # MLX keeps freed buffers for reuse; without a limit that pool only grows with the longest inputs seen.
        cache_mb = int(os.environ.get("MLX_CACHE_MB", "128"))
        if cache_mb >= 0:
            mx.set_cache_limit(cache_mb * 2**20)
        mem = {"at": time.time(), "most": 0, "skipped": 0, "lag_at": 0.0}

        def memlog():
            if time.time() - mem["at"] >= 60:
                mem["at"] = time.time()
                log("memory MB: active %.0f  cache %.0f  peak %.0f | queue: waiting %d, most at once %d, partials skipped %d" % (
                    mx.get_active_memory() / 2**20, mx.get_cache_memory() / 2**20, mx.get_peak_memory() / 2**20,
                    self.waiting, mem["most"], mem["skipped"]))
                mem["most"] = mem["skipped"] = 0

        plain = {"on": False}          # set when the chosen model does not take language / hint arguments

        def transcribe(audio, lang, hot):
            if not plain["on"]:
                try:
                    kw = {"language": lang} if lang else {}
                    if hot:
                        kw["hotwords"] = hot
                    return asr.generate(mx.array(audio), **kw).text.strip()
                except TypeError:
                    plain["on"] = True
            return asr.generate(mx.array(audio)).text.strip()

        def recognize(audio, st, hints=True):
            """Recognition hints help with names (measured: 0/10 -> 8/10 rare names) but short clips tend to
            come back as the hint list itself, so clips under 2 s get no hints and an echoed list is redone."""
            lang = "English" if st.idx == 0 else None
            hot = st.session.hot if hints and len(audio) >= 2 * SR else None
            text = transcribe(audio, lang, hot)
            if hot:
                low = text.lower()
                hit = sum(1 for h in hot if h.lower() in low)
                if hit >= min(3, len(hot)) and len(text.split()) <= sum(len(h.split()) for h in hot) + 3:
                    text = transcribe(audio, lang, None)
            return text

        transcribe(np.zeros(SR, dtype=np.float32), "English", None)
        mt_repo = MT_REPO
        try:
            mt_path = local_path(mt_repo)
        except FileNotFoundError:
            emit(type="note", message=f"번역 모델 {mt_repo}이(가) 없어 기본 모델로 실행합니다")
            mt_repo = "mlx-community/Hy-MT2-1.8B-4bit"
            mt_path = local_path(mt_repo)
        mt, tok = load(mt_path)
        sampler = make_sampler(temp=0.7, top_p=0.6, top_k=20)
        lp = make_logits_processors(repetition_penalty=1.05)
        log("models loaded")
        emit(type="ready", asr=ASR_REPO, mt=mt_repo, speakers=spk is not None)
        while True:
            _, _, kind, payload = self.q.get()
            self.busy = True
            try:
                mem["most"] = max(mem["most"], self.waiting)
                if kind in ("asr", "mt"):
                    self.waiting -= 1
                memlog()
                if kind == "quit":
                    return
                if kind == "end":
                    ses = payload
                    with self.lock:
                        ses.write_markdown()
                        ses.jsonl.close()
                    emit(type="session_end", dir=ses.dir, sentences=len(ses.records))
                    mx.clear_cache()                     # hand unused buffers back between sessions
                elif kind == "asr":
                    t = time.perf_counter()
                    text = recognize(payload.audio, payload.stream)
                    payload.emb = voice(payload)
                    payload.asr_sec = time.perf_counter() - t
                    with self.lock:
                        self.on_asr(payload, text)
                elif kind == "partial":
                    st, sid, audio = payload
                    if self.waiting > 0:                 # real sentences are waiting: provisional text can go
                        mem["skipped"] += 1
                        text = ""
                    else:
                        text = recognize(audio, st, hints=False)      # provisional text: plain and fast
                    with self.lock:
                        st.partial_busy = False
                        if text and st.in_speech and st.sid == sid and self.session is st.session:
                            emit(type="partial", sid=sid, stream=st.idx, src=text)
                elif kind == "mt":
                    u = payload
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": self.mt_prompt(u.stream.session, u.text)}],
                        add_generation_prompt=True, tokenize=False)
                    t = time.perf_counter()
                    text = ""
                    for r in stream_generate(mt, tok, prompt=prompt, max_tokens=256, sampler=sampler,
                                             logits_processors=lp):
                        text += r.text
                        emit(type="trans_delta", sid=u.sid, text=text.strip())
                    # the style instruction sometimes tacks a stray "합니다" onto an already finished sentence
                    text = re.sub(r"(니다|니까|요)[.?!]?\s+합니다\.?\s*$", r"\1.", text.strip())
                    text = re.sub(r"니다(습니다|합니다)", "니다", text)
                    mt_sec = time.perf_counter() - t
                    latency = time.perf_counter() - (u.stream.t0 + u.end / SR)
                    if latency > LAG_WARN and time.time() - mem["lag_at"] > 20:
                        mem["lag_at"] = time.time()
                        emit(type="lag", seconds=round(latency, 1), waiting=self.waiting)
                        log(f"falling behind: {latency:.1f} s after speech, {self.waiting} sentences waiting")
                    emit(type="trans_done", sid=u.sid, text=text, latency=round(latency, 2),
                         asr_sec=round(u.asr_sec, 2), mt_sec=round(mt_sec, 2))
                    with self.lock:
                        self.record(u, text)
                elif kind == "compose":
                    cid, ko, ses = payload
                    # fixed translations work in reverse here: Korean term -> its English original
                    pairs = load_glossary(ses.cfg_glossary if ses else DEFAULTS["glossary"])[0]
                    hits = [(b, a) for a, b in pairs if b in ko]
                    head = ("Reference the following translations:\n" + "\n".join(f"{b} translates to {a}" for b, a in hits)
                            + "\n\n") if hits else ""
                    prompt = tok.apply_chat_template([{"role": "user", "content": head + EN_PROMPT.format(src=ko)}],
                                                     add_generation_prompt=True, tokenize=False)
                    t = time.perf_counter()
                    text = ""
                    for r in stream_generate(mt, tok, prompt=prompt, max_tokens=256, sampler=sampler,
                                             logits_processors=lp):
                        text += r.text
                        emit(type="compose_delta", id=cid, text=text.strip())
                    text = text.strip()
                    emit(type="compose_done", id=cid, text=text, sec=round(time.perf_counter() - t, 2))
                    with self.lock:
                        if ses is not None and ses is self.session and not ses.jsonl.closed:
                            now = datetime.datetime.now()
                            at = round((now - ses.started).total_seconds(), 2)
                            rec = {"sid": f"c{cid}", "speaker": "나(입력)", "start": at, "end": at,
                                   "time": now.strftime("%H:%M:%S"), "src": text, "ko": ko}
                            ses.records.append(rec)
                            ses.jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            ses.jsonl.flush()
            except Exception as e:      # noqa: BLE001  keep the engine alive on a bad job
                log(f"job {kind} failed: {e!r}")
            finally:
                self.busy = False


def main():
    eng = Engine()
    th = threading.Thread(target=eng.worker, daemon=True)
    th.start()
    stdin = sys.stdin.buffer
    explicit = False                      # becomes True once the host sends a control frame
    while True:
        head = stdin.read(5)
        if len(head) < 5:
            break
        idx, nbytes = struct.unpack("<BI", head)
        data = stdin.read(nbytes)
        if len(data) < nbytes:
            break
        if idx == CONTROL:
            explicit = True
            eng.control(data)
        else:
            eng.feed(idx, np.frombuffer(data[: nbytes // 4 * 4], dtype="<f4"), autostart=not explicit)
    eng.end_session()
    eng.put(9, "quit", None)
    th.join()


if __name__ == "__main__":
    main()
