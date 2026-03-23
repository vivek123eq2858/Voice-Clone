"""
Voice Similarity Tester
========================
Compare actual voice (English) vs cloned voice (Hindi) across multiple metrics.

Metrics:
  1. Speaker Embedding Cosine Similarity  (resemblyzer)
  2. MFCC Correlation                     (librosa / scipy)
  3. Pitch Contour Similarity             (autocorrelation)
  4. Spectral Centroid Similarity         (timbral match)
  5. Energy / Rhythm Similarity           (RMS envelope)

Install:
    pip install resemblyzer librosa soundfile numpy scipy matplotlib tkinter

Run:
    python voice_similarity_tester.py
"""

import os
import time
import threading
import tempfile
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import soundfile as sf
import sounddevice as sd

# ── optional imports ──────────────────────────────────────────────────────────
try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    from pathlib import Path
    RESEMBLYZER_OK = True
except ImportError:
    RESEMBLYZER_OK = False

try:
    import librosa
    LIBROSA_OK = True
except ImportError:
    LIBROSA_OK = False

try:
    from scipy.signal import correlate
    from scipy.stats import pearsonr
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False


# ══════════════════════════════════════════════════════════════════════════════
#  Similarity Engine
# ══════════════════════════════════════════════════════════════════════════════

class SimilarityEngine:

    def __init__(self):
        self._encoder = None

    def _get_encoder(self):
        if self._encoder is None and RESEMBLYZER_OK:
            self._encoder = VoiceEncoder()
        return self._encoder

    # ── 1. Speaker embedding similarity ──────────────────────────────────────

    def speaker_embedding_similarity(self, path1: str, path2: str) -> float:
        """Cosine similarity of d-vector embeddings (0–1). Language-independent."""
        if not RESEMBLYZER_OK:
            return None
        enc = self._get_encoder()
        w1  = preprocess_wav(Path(path1))
        w2  = preprocess_wav(Path(path2))
        e1  = enc.embed_utterance(w1)
        e2  = enc.embed_utterance(w2)
        cos = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))
        return round(cos, 4)

    # ── 2. MFCC correlation ───────────────────────────────────────────────────

    def mfcc_similarity(self, path1: str, path2: str) -> float:
        """Mean MFCC vector cosine similarity — captures vocal tract / timbre."""
        if not LIBROSA_OK:
            return self._mfcc_fallback(path1, path2)
        y1, sr1 = librosa.load(path1, sr=16000)
        y2, sr2 = librosa.load(path2, sr=16000)
        m1 = librosa.feature.mfcc(y=y1, sr=sr1, n_mfcc=20).mean(axis=1)
        m2 = librosa.feature.mfcc(y=y2, sr=sr2, n_mfcc=20).mean(axis=1)
        cos = float(np.dot(m1, m2) / (np.linalg.norm(m1) * np.linalg.norm(m2) + 1e-9))
        return round((cos + 1) / 2, 4)   # map [-1,1] → [0,1]

    def _mfcc_fallback(self, path1, path2) -> float:
        """Simple spectral fallback when librosa unavailable."""
        d1, sr1 = sf.read(path1, dtype="float32")
        d2, sr2 = sf.read(path2, dtype="float32")
        if d1.ndim > 1: d1 = d1.mean(axis=1)
        if d2.ndim > 1: d2 = d2.mean(axis=1)
        s1 = np.abs(np.fft.rfft(d1[:sr1]))[:512]
        s2 = np.abs(np.fft.rfft(d2[:sr2]))[:512]
        l  = min(len(s1), len(s2))
        cos = float(np.dot(s1[:l], s2[:l]) /
                    (np.linalg.norm(s1[:l]) * np.linalg.norm(s2[:l]) + 1e-9))
        return round((cos + 1) / 2, 4)

    # ── 3. Pitch similarity ───────────────────────────────────────────────────

    def pitch_similarity(self, path1: str, path2: str) -> float:
        """Compare fundamental frequency distributions."""
        p1 = self._estimate_pitch_series(path1)
        p2 = self._estimate_pitch_series(path2)
        if p1 is None or p2 is None:
            return None
        # Compare mean and std of voiced frames
        m1, s1 = np.mean(p1), np.std(p1)
        m2, s2 = np.mean(p2), np.std(p2)
        mean_sim = 1 - min(abs(m1 - m2) / (max(m1, m2) + 1e-9), 1.0)
        std_sim  = 1 - min(abs(s1 - s2) / (max(s1, s2) + 1e-9), 1.0)
        return round((mean_sim * 0.6 + std_sim * 0.4), 4)

    def _estimate_pitch_series(self, path):
        data, sr = sf.read(path, dtype="float32")
        if data.ndim > 1: data = data.mean(axis=1)
        if LIBROSA_OK:
            f0, voiced, _ = librosa.pyin(data, fmin=60, fmax=400, sr=sr)
            voiced_f0 = f0[voiced] if f0 is not None else None
            return voiced_f0 if voiced_f0 is not None and len(voiced_f0) > 0 else None
        # Fallback: autocorrelation per frame
        frame_len = int(sr * 0.04)
        pitches   = []
        for i in range(0, len(data) - frame_len, frame_len // 2):
            frame = data[i:i+frame_len]
            rms   = np.sqrt(np.mean(frame**2))
            if rms < 0.01:
                continue
            if SCIPY_OK:
                corr     = correlate(frame, frame, mode="full")[frame_len-1:]
                min_lag  = int(sr / 400)
                max_lag  = int(sr / 60)
                if max_lag < len(corr):
                    lag = np.argmax(corr[min_lag:max_lag]) + min_lag
                    if lag > 0:
                        pitches.append(sr / lag)
        return np.array(pitches) if pitches else None

    # ── 4. Spectral centroid similarity ──────────────────────────────────────

    def spectral_similarity(self, path1: str, path2: str) -> float:
        """Compare mean spectral centroid — brightness/timbre of voice."""
        d1, sr1 = sf.read(path1, dtype="float32")
        d2, sr2 = sf.read(path2, dtype="float32")
        if d1.ndim > 1: d1 = d1.mean(axis=1)
        if d2.ndim > 1: d2 = d2.mean(axis=1)
        if LIBROSA_OK:
            c1 = float(np.mean(librosa.feature.spectral_centroid(y=d1, sr=sr1)))
            c2 = float(np.mean(librosa.feature.spectral_centroid(y=d2, sr=sr2)))
        else:
            c1 = self._spectral_centroid(d1, sr1)
            c2 = self._spectral_centroid(d2, sr2)
        sim = 1 - min(abs(c1 - c2) / (max(c1, c2) + 1e-9), 1.0)
        return round(sim, 4)

    def _spectral_centroid(self, data, sr):
        spec  = np.abs(np.fft.rfft(data))
        freqs = np.fft.rfftfreq(len(data), 1/sr)
        return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-9))

    # ── 5. Energy / rhythm similarity ────────────────────────────────────────

    def energy_similarity(self, path1: str, path2: str) -> float:
        """Compare normalised RMS envelope shape — speaking rhythm."""
        d1, sr1 = sf.read(path1, dtype="float32")
        d2, sr2 = sf.read(path2, dtype="float32")
        if d1.ndim > 1: d1 = d1.mean(axis=1)
        if d2.ndim > 1: d2 = d2.mean(axis=1)
        e1 = self._rms_envelope(d1, sr1)
        e2 = self._rms_envelope(d2, sr2)
        # Resample to same length
        n  = min(len(e1), len(e2), 200)
        e1 = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(e1)), e1)
        e2 = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(e2)), e2)
        if SCIPY_OK:
            r, _ = pearsonr(e1, e2)
            return round((float(r) + 1) / 2, 4)
        dot = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-9)
        return round(float((dot + 1) / 2), 4)

    def _rms_envelope(self, data, sr, frame_ms=20):
        frame_len = int(sr * frame_ms / 1000)
        return np.array([
            np.sqrt(np.mean(data[i:i+frame_len]**2))
            for i in range(0, len(data)-frame_len, frame_len)
        ])

    # ── Full report ───────────────────────────────────────────────────────────

    def full_report(self, path1: str, path2: str, log=None) -> dict:
        results = {}

        if log: log("  Computing speaker embedding similarity...")
        results["Speaker Identity"]   = self.speaker_embedding_similarity(path1, path2)

        if log: log("  Computing MFCC / timbre similarity...")
        results["Timbre (MFCC)"]      = self.mfcc_similarity(path1, path2)

        if log: log("  Computing pitch similarity...")
        results["Pitch Pattern"]      = self.pitch_similarity(path1, path2)

        if log: log("  Computing spectral centroid similarity...")
        results["Spectral Brightness"] = self.spectral_similarity(path1, path2)

        if log: log("  Computing energy / rhythm similarity...")
        results["Rhythm / Energy"]    = self.energy_similarity(path1, path2)

        # Overall score (weighted)
        weights = {
            "Speaker Identity":   0.35,
            "Timbre (MFCC)":      0.25,
            "Pitch Pattern":      0.20,
            "Spectral Brightness":0.10,
            "Rhythm / Energy":    0.10,
        }
        total_w = 0
        total_s = 0
        for k, w in weights.items():
            v = results.get(k)
            if v is not None:
                total_s += v * w
                total_w += w
        results["__overall__"] = round(total_s / total_w, 4) if total_w > 0 else None
        return results


# ══════════════════════════════════════════════════════════════════════════════
#  Audio Recorder
# ══════════════════════════════════════════════════════════════════════════════

class AudioRecorder:
    def __init__(self, sr=22050):
        self.sr         = sr
        self._frames    = []
        self._recording = False
        self._stream    = None

    def start(self):
        self._frames    = []
        self._recording = True
        def cb(indata, frames, t, status):
            if self._recording: self._frames.append(indata.copy())
        self._stream = sd.InputStream(samplerate=self.sr, channels=1,
                                      callback=cb, dtype="float32")
        self._stream.start()

    def stop(self):
        self._recording = False
        if self._stream:
            self._stream.stop(); self._stream.close(); self._stream = None

    def save(self, path):
        if not self._frames: return False
        sf.write(path, np.concatenate(self._frames), self.sr)
        return True

    @property
    def is_recording(self): return self._recording


# ══════════════════════════════════════════════════════════════════════════════
#  Scrollable Frame
# ══════════════════════════════════════════════════════════════════════════════

class ScrollableFrame(tk.Frame):
    def __init__(self, parent, bg, **kw):
        super().__init__(parent, bg=bg, **kw)
        self._cv  = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self._vsb = tk.Scrollbar(self, orient="vertical", command=self._cv.yview)
        self._cv.configure(yscrollcommand=self._vsb.set)
        self._vsb.pack(side="right", fill="y")
        self._cv.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self._cv, bg=bg)
        self._win  = self._cv.create_window((0,0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self._cv.configure(
            scrollregion=self._cv.bbox("all")))
        self._cv.bind("<Configure>", lambda e: self._cv.itemconfig(
            self._win, width=e.width))
        self._cv.bind_all("<MouseWheel>", self._mw)
        self._cv.bind_all("<Button-4>",   self._mw)
        self._cv.bind_all("<Button-5>",   self._mw)

    def _mw(self, e):
        if   e.num == 4: self._cv.yview_scroll(-1, "units")
        elif e.num == 5: self._cv.yview_scroll(1,  "units")
        else:            self._cv.yview_scroll(int(-1*(e.delta/120)), "units")


# ══════════════════════════════════════════════════════════════════════════════
#  Main App
# ══════════════════════════════════════════════════════════════════════════════

class App(tk.Tk):
    BG     = "#08080a"
    CARD   = "#111114"
    BORDER = "#252528"
    TEXT   = "#f0eee8"
    MUTED  = "#68686e"
    ACCENT = "#38bdf8"   # sky blue
    GREEN  = "#4ade80"
    RED    = "#f87171"
    YELLOW = "#fbbf24"
    PURPLE = "#c084fc"

    METRIC_COLORS = {
        "Speaker Identity":    "#38bdf8",
        "Timbre (MFCC)":       "#4ade80",
        "Pitch Pattern":       "#c084fc",
        "Spectral Brightness": "#fb923c",
        "Rhythm / Energy":     "#f472b6",
    }

    def __init__(self):
        super().__init__()
        self.title("Voice Similarity Tester  —  EN vs HI")
        self.configure(bg=self.BG)
        self.geometry("860x820")
        self.minsize(700, 560)

        self.engine   = SimilarityEngine()
        self.rec_en   = AudioRecorder()
        self.rec_hi   = AudioRecorder()

        # ── SET YOUR AUDIO PATHS HERE ─────────────────────────────────────────
        EN_PATH = r"D:\Voice Clone\English.mp3"   # e.g. r"D:\Voice Clone\actual_english.wav"
        HI_PATH = r"D:\Voice Clone\Hindi.wav"   # e.g. r"D:\Voice Clone\cloned_hindi.wav"
        # ─────────────────────────────────────────────────────────────────────

        self.path_en  = tk.StringVar(value=EN_PATH)
        self.path_hi  = tk.StringVar(value=HI_PATH)
        self.status   = tk.StringVar(value="Load both audio files to begin")
        self._results = {}
        self._rec_secs = {"en": 0, "hi": 0}
        self._rec_timers = {"en": None, "hi": None}

        self._build_ui()

        # auto-load if paths were hardcoded
        if EN_PATH and os.path.exists(EN_PATH):
            self.after(200, lambda: self._set_path("en", EN_PATH))
        if HI_PATH and os.path.exists(HI_PATH):
            self.after(200, lambda: self._set_path("hi", HI_PATH))

    # ── helpers ───────────────────────────────────────────────────────────────

    def _card(self, p):
        return tk.Frame(p, bg=self.CARD,
                        highlightthickness=1, highlightbackground=self.BORDER)

    def _lbl(self, p, text, size=10, bold=False, color=None, bg=None):
        return tk.Label(p, text=text,
                        font=("Courier New", size, "bold" if bold else "normal"),
                        bg=bg or self.BG, fg=color or self.TEXT)

    def _btn(self, p, text, cmd, color=None, **kw):
        bg  = color or self.CARD
        fg  = "#000" if color and color != self.CARD else self.TEXT
        hbg = "#86efac" if color == self.GREEN else self.BORDER
        return tk.Button(p, text=text, command=cmd,
                         font=("Courier New", 10, "bold" if color else "normal"),
                         bg=bg, fg=fg, relief="flat",
                         highlightthickness=1, highlightbackground=self.BORDER,
                         activebackground=hbg, cursor="hand2",
                         padx=10, pady=6, **kw)

    def _section(self, p, text):
        tk.Label(p, text=text, font=("Courier New", 9, "bold"),
                 bg=self.BG, fg=self.MUTED, anchor="w"
                 ).pack(fill="x", padx=20, pady=(12, 3))

    def _log(self, msg):
        self.after(0, lambda m=msg: self._do_log(m))

    def _do_log(self, msg):
        self._log_box.configure(state="normal")
        self._log_box.insert("end", f"[{time.strftime('%H:%M:%S')}]  {msg}\n")
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    def _set_status(self, msg, color=None):
        self.after(0, lambda: (
            self.status.set(msg),
            self._sdot.configure(fg=color or self.MUTED)
        ))

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # title
        th = tk.Frame(self, bg=self.BG, pady=14); th.pack(fill="x", padx=20)
        self._lbl(th, "◈  VOICE SIMILARITY TESTER", size=14, bold=True,
                  color=self.ACCENT, bg=self.BG).pack(side="left")
        self._lbl(th, "actual (EN)  vs  cloned (HI)",
                  size=9, color=self.MUTED, bg=self.BG).pack(side="left", padx=12)

        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x")

        scroll = ScrollableFrame(self, bg=self.BG)
        scroll.pack(fill="both", expand=True)
        C = scroll.inner

        # ── Path input fields ──
        self._section(C, "01 ─── Audio File Paths  (paste path or use Browse)")
        pc = self._card(C); pc.pack(fill="x", padx=20, pady=(0, 4))
        pp = tk.Frame(pc, bg=self.CARD, padx=14, pady=12); pp.pack(fill="x")

        for label, var, lang, color in [
            ("🎙  Actual Voice (EN):", self.path_en, "en", self.ACCENT),
            ("🤖  Cloned Voice (HI):", self.path_hi, "hi", self.PURPLE),
        ]:
            row = tk.Frame(pp, bg=self.CARD); row.pack(fill="x", pady=4)
            tk.Label(row, text=label, font=("Courier New", 9, "bold"),
                     bg=self.CARD, fg=color, width=22, anchor="w"
                     ).pack(side="left")
            entry = tk.Entry(row, textvariable=var,
                             font=("Courier New", 9),
                             bg=self.BG, fg=self.TEXT,
                             insertbackground=self.ACCENT,
                             relief="flat",
                             highlightthickness=1,
                             highlightbackground=self.BORDER,
                             highlightcolor=color)
            entry.pack(side="left", fill="x", expand=True, padx=(0, 6))

            def make_browse(v=var, lt=lang):
                def browse():
                    path = filedialog.askopenfilename(
                        filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")])
                    if path:
                        v.set(path)
                        self._set_path(lt, path)
                return browse

            def make_load(v=var, lt=lang):
                def load():
                    p = v.get().strip()
                    if p and os.path.exists(p):
                        self._set_path(lt, p)
                    else:
                        messagebox.showerror("Not Found", f"File not found:\n{p}")
                return load

            tk.Button(row, text="Browse", command=make_browse(),
                      font=("Courier New", 9), bg=self.CARD, fg=self.TEXT,
                      relief="flat", highlightthickness=1,
                      highlightbackground=self.BORDER,
                      activebackground=self.BORDER,
                      cursor="hand2", padx=8, pady=4
                      ).pack(side="left", padx=(0, 4))
            tk.Button(row, text="Load", command=make_load(),
                      font=("Courier New", 9, "bold"), bg=color, fg="#000",
                      relief="flat", highlightthickness=0,
                      activebackground=self.BORDER,
                      cursor="hand2", padx=8, pady=4
                      ).pack(side="left")

        # ── Two voice input panels ──
        self._section(C, "02 ─── Voice Sample Preview & Record")
        panel_row = tk.Frame(C, bg=self.BG); panel_row.pack(fill="x", padx=20, pady=(0,4))
        panel_row.columnconfigure(0, weight=1)
        panel_row.columnconfigure(1, weight=1)

        self._build_voice_panel(panel_row, side=0,
                                title="🎙  Actual Voice",
                                subtitle="Original speaker  (English)",
                                lang_tag="en",
                                accent=self.ACCENT)

        self._build_voice_panel(panel_row, side=1,
                                title="🤖  Cloned Voice",
                                subtitle="Voice clone  (Hindi)",
                                lang_tag="hi",
                                accent=self.PURPLE)

        # ── Analyse button ──
        self._section(C, "03 ─── Run Similarity Analysis")
        ac = self._card(C); ac.pack(fill="x", padx=20, pady=(0,4))
        ap = tk.Frame(ac, bg=self.CARD, padx=14, pady=12); ap.pack(fill="x")
        br = tk.Frame(ap, bg=self.CARD); br.pack(anchor="center")
        self.analyse_btn = self._btn(br, "⚡  Analyse Similarity",
                                     self._run_analysis, color=self.ACCENT)
        self.analyse_btn.pack(side="left", padx=(0, 10))
        self._prog = ttk.Progressbar(br, mode="indeterminate", length=260)
        self._prog.pack(side="left")

        # ── Results ──
        self._section(C, "04 ─── Similarity Results")
        rc = self._card(C); rc.pack(fill="x", padx=20, pady=(0,4))
        rp = tk.Frame(rc, bg=self.CARD, padx=14, pady=14); rp.pack(fill="x")

        # Overall score
        ov = tk.Frame(rp, bg=self.CARD); ov.pack(fill="x", pady=(0,12))
        self._lbl(ov, "Overall Score:", size=11, bold=True,
                  color=self.MUTED, bg=self.CARD).pack(side="left")
        self._overall_lbl = tk.Label(ov, text="—",
                                     font=("Courier New", 22, "bold"),
                                     bg=self.CARD, fg=self.TEXT)
        self._overall_lbl.pack(side="left", padx=14)
        self._verdict_lbl = tk.Label(ov, text="",
                                     font=("Courier New", 11),
                                     bg=self.CARD, fg=self.MUTED)
        self._verdict_lbl.pack(side="left")

        tk.Frame(rp, bg=self.BORDER, height=1).pack(fill="x", pady=(0, 10))

        # Per-metric bars
        self._metric_widgets = {}
        for metric, color in self.METRIC_COLORS.items():
            self._metric_widgets[metric] = self._build_metric_row(rp, metric, color)

        # ── Waveform / spectrum chart ──
        self._section(C, "05 ─── Waveform Comparison")
        wc = self._card(C); wc.pack(fill="x", padx=20, pady=(0,4))
        self._chart_frame = tk.Frame(wc, bg=self.CARD, padx=14, pady=10)
        self._chart_frame.pack(fill="x")
        self._chart_placeholder = tk.Label(
            self._chart_frame,
            text="Run analysis to see waveform comparison",
            font=("Courier New", 9), bg=self.CARD, fg=self.MUTED)
        self._chart_placeholder.pack(pady=20)

        # ── Log ──
        self._section(C, "Log")
        lc = self._card(C); lc.pack(fill="x", padx=20, pady=(0,16))
        self._log_box = tk.Text(lc, height=6, font=("Courier New", 9),
                                bg="#06060a", fg="#8a8a92",
                                relief="flat", state="disabled",
                                padx=10, pady=6)
        self._log_box.pack(fill="x")

        # status bar
        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x")
        sb = tk.Frame(self, bg="#06060a", pady=6); sb.pack(fill="x", padx=20)
        self._sdot = tk.Label(sb, text="●", font=("Courier New", 9),
                              bg="#06060a", fg=self.MUTED)
        self._sdot.pack(side="left", padx=(0,5))
        tk.Label(sb, textvariable=self.status, font=("Courier New", 9),
                 bg="#06060a", fg=self.MUTED).pack(side="left")

    def _build_voice_panel(self, parent, side, title, subtitle, lang_tag, accent):
        c = self._card(parent)
        c.grid(row=0, column=side, sticky="nsew",
               padx=(0, 8) if side == 0 else (8, 0))
        p = tk.Frame(c, bg=self.CARD, padx=14, pady=12); p.pack(fill="x")

        # header
        tk.Label(p, text=title, font=("Courier New", 11, "bold"),
                 bg=self.CARD, fg=accent).pack(anchor="w")
        tk.Label(p, text=subtitle, font=("Courier New", 9),
                 bg=self.CARD, fg=self.MUTED).pack(anchor="w", pady=(0, 8))

        # record button
        rec_btn = self._btn(p, "⏺  Record", lambda lt=lang_tag: self._toggle_record(lt))
        rec_btn.pack(fill="x", pady=(0, 4))

        rec_lbl = tk.Label(p, text="", font=("Courier New", 9),
                           bg=self.CARD, fg=self.RED)
        rec_lbl.pack(anchor="w")

        # upload
        self._btn(p, "📂  Upload WAV / MP3",
                  lambda lt=lang_tag: self._upload(lt)
                  ).pack(fill="x", pady=(4, 4))

        # play
        play_btn = self._btn(p, "▶  Play Sample",
                             lambda lt=lang_tag: self._play_sample(lt))
        play_btn.configure(state="disabled")
        play_btn.pack(fill="x", pady=(0, 6))

        # file label
        file_lbl = tk.Label(p, text="No file loaded",
                            font=("Courier New", 8), bg=self.CARD,
                            fg=self.MUTED, anchor="w", wraplength=280)
        file_lbl.pack(fill="x")

        # duration label
        dur_lbl = tk.Label(p, text="", font=("Courier New", 8),
                           bg=self.CARD, fg=accent, anchor="w")
        dur_lbl.pack(fill="x")

        # store refs
        setattr(self, f"_rec_btn_{lang_tag}",  rec_btn)
        setattr(self, f"_rec_lbl_{lang_tag}",  rec_lbl)
        setattr(self, f"_play_btn_{lang_tag}", play_btn)
        setattr(self, f"_file_lbl_{lang_tag}", file_lbl)
        setattr(self, f"_dur_lbl_{lang_tag}",  dur_lbl)

    def _build_metric_row(self, parent, metric, color):
        fr = tk.Frame(parent, bg=self.CARD); fr.pack(fill="x", pady=4)

        # label
        tk.Label(fr, text=metric, font=("Courier New", 9),
                 bg=self.CARD, fg=self.MUTED, width=20, anchor="w"
                 ).pack(side="left")

        # bar background
        bar_bg = tk.Frame(fr, bg=self.BORDER, height=16, width=320)
        bar_bg.pack(side="left", padx=(8, 8))
        bar_bg.pack_propagate(False)

        bar_fg = tk.Frame(bar_bg, bg=color, height=16, width=0)
        bar_fg.place(x=0, y=0, relheight=1.0, width=0)

        # value label
        val_lbl = tk.Label(fr, text="—",
                           font=("Courier New", 9, "bold"),
                           bg=self.CARD, fg=color, width=7, anchor="e")
        val_lbl.pack(side="left")

        return {"bar_fg": bar_fg, "bar_bg": bar_bg, "val_lbl": val_lbl, "color": color}

    # ── recording ─────────────────────────────────────────────────────────────

    def _toggle_record(self, lang):
        rec = self.rec_en if lang == "en" else self.rec_hi
        if not rec.is_recording:
            self._start_rec(lang)
        else:
            self._stop_rec(lang)

    def _start_rec(self, lang):
        rec = self.rec_en if lang == "en" else self.rec_hi
        rec.start()
        btn = getattr(self, f"_rec_btn_{lang}")
        btn.configure(text="⏹  Stop", bg=self.RED, fg="#fff")
        self._rec_secs[lang] = 0
        self._tick_rec(lang)
        self._log(f"Recording [{lang.upper()}]...")

    def _tick_rec(self, lang):
        rec = self.rec_en if lang == "en" else self.rec_hi
        if rec.is_recording:
            self._rec_secs[lang] += 1
            lbl = getattr(self, f"_rec_lbl_{lang}")
            lbl.configure(text=f"● {self._rec_secs[lang]}s", fg=self.RED)
            self._rec_timers[lang] = self.after(1000, lambda: self._tick_rec(lang))

    def _stop_rec(self, lang):
        rec = self.rec_en if lang == "en" else self.rec_hi
        rec.stop()
        if self._rec_timers[lang]:
            self.after_cancel(self._rec_timers[lang])
        btn = getattr(self, f"_rec_btn_{lang}")
        btn.configure(text="⏺  Record", bg=self.CARD, fg=self.TEXT)
        lbl = getattr(self, f"_rec_lbl_{lang}")
        lbl.configure(text="")

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        if rec.save(tmp.name):
            self._set_path(lang, tmp.name)
        else:
            self._log(f"No audio captured [{lang.upper()}]")

    def _upload(self, lang):
        path = filedialog.askopenfilename(
            title=f"Select {'actual (EN)' if lang=='en' else 'cloned (HI)'} voice",
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")]
        )
        if path:
            self._set_path(lang, path)

    def _set_path(self, lang, path):
        if lang == "en":
            self.path_en.set(path)
        else:
            self.path_hi.set(path)

        lbl  = getattr(self, f"_file_lbl_{lang}")
        dlbl = getattr(self, f"_dur_lbl_{lang}")
        pbtn = getattr(self, f"_play_btn_{lang}")

        lbl.configure(text=os.path.basename(path), fg=self.TEXT)
        pbtn.configure(state="normal")

        # get duration
        try:
            data, sr = sf.read(path, dtype="float32")
            dur = len(data) / sr
            dlbl.configure(text=f"Duration: {dur:.1f}s")
        except Exception:
            dlbl.configure(text="")

        self._log(f"[{lang.upper()}] Loaded: {os.path.basename(path)}")
        self._set_status(f"[{lang.upper()}] sample loaded", self.ACCENT)

    def _play_sample(self, lang):
        path = self.path_en.get() if lang == "en" else self.path_hi.get()
        if path and os.path.exists(path):
            def play():
                data, sr = sf.read(path, dtype="float32")
                sd.play(data, sr); sd.wait()
            threading.Thread(target=play, daemon=True).start()

    # ── analysis ──────────────────────────────────────────────────────────────

    def _run_analysis(self):
        p1 = self.path_en.get()
        p2 = self.path_hi.get()

        if not p1 or not os.path.exists(p1):
            messagebox.showwarning("Missing", "Load the actual (EN) voice sample first.")
            return
        if not p2 or not os.path.exists(p2):
            messagebox.showwarning("Missing", "Load the cloned (HI) voice sample first.")
            return

        self.analyse_btn.configure(state="disabled", text="Analysing...")
        self._prog.start(10)
        self._set_status("Running similarity analysis...", self.YELLOW)
        self._log("Starting similarity analysis...")

        def worker():
            try:
                results = self.engine.full_report(p1, p2, log=self._log)
                self.after(0, lambda r=results: self._show_results(r))
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _show_results(self, results):
        self._prog.stop()
        self.analyse_btn.configure(state="normal", text="⚡  Analyse Similarity")
        self._results = results

        overall = results.get("__overall__")
        if overall is not None:
            pct   = round(overall * 100, 1)
            color = self.GREEN if pct >= 70 else (self.YELLOW if pct >= 45 else self.RED)
            verdict = (
                "Excellent clone match! 🎉" if pct >= 80 else
                "Good similarity"           if pct >= 65 else
                "Moderate similarity"       if pct >= 45 else
                "Low similarity — try a longer / cleaner sample"
            )
            self._overall_lbl.configure(text=f"{pct}%", fg=color)
            self._verdict_lbl.configure(text=verdict, fg=color)
            self._log(f"Overall score: {pct}%  — {verdict}")
        else:
            self._overall_lbl.configure(text="N/A", fg=self.MUTED)

        # per-metric bars
        for metric, widgets in self._metric_widgets.items():
            val = results.get(metric)
            if val is None:
                widgets["val_lbl"].configure(text="N/A")
                continue
            pct_m = round(val * 100, 1)
            color = widgets["color"]
            # animate bar width
            bar_w = int(320 * val)
            widgets["bar_fg"].place(width=bar_w)
            widgets["val_lbl"].configure(text=f"{pct_m}%")
            self._log(f"  {metric}: {pct_m}%")

        self._set_status("Analysis complete ✓", self.GREEN)
        self._draw_waveforms()

    def _draw_waveforms(self):
        if not MATPLOTLIB_OK:
            self._chart_placeholder.configure(
                text="Install matplotlib to see waveform charts:\n  pip install matplotlib")
            return

        # clear old chart
        for w in self._chart_frame.winfo_children():
            w.destroy()

        p1 = self.path_en.get()
        p2 = self.path_hi.get()

        try:
            d1, sr1 = sf.read(p1, dtype="float32")
            d2, sr2 = sf.read(p2, dtype="float32")
            if d1.ndim > 1: d1 = d1.mean(axis=1)
            if d2.ndim > 1: d2 = d2.mean(axis=1)

            fig, axes = plt.subplots(2, 2, figsize=(9, 4),
                                     facecolor="#111114")
            fig.subplots_adjust(hspace=0.5, wspace=0.35)

            styles = [
                (self.ACCENT,  "Actual Voice (EN)  — Waveform"),
                (self.PURPLE,  "Cloned Voice (HI)  — Waveform"),
            ]
            data_pairs = [(d1, sr1), (d2, sr2)]

            for i, ((data, sr), (color, title)) in enumerate(zip(data_pairs, styles)):
                # Waveform
                ax = axes[i][0]
                ax.set_facecolor("#0a0a0e")
                t  = np.linspace(0, len(data)/sr, num=min(len(data), 4000))
                d_down = np.interp(t, np.linspace(0, len(data)/sr, len(data)), data)
                ax.plot(t, d_down, color=color, linewidth=0.6, alpha=0.9)
                ax.set_title(title, color="#c0c0c8", fontsize=7, pad=4)
                ax.set_xlabel("Time (s)", color="#606068", fontsize=6)
                ax.set_ylabel("Amplitude", color="#606068", fontsize=6)
                ax.tick_params(colors="#606068", labelsize=6)
                for spine in ax.spines.values():
                    spine.set_edgecolor("#252528")

                # Spectrum
                ax2 = axes[i][1]
                ax2.set_facecolor("#0a0a0e")
                freqs = np.fft.rfftfreq(len(data), 1/sr)
                spec  = 20 * np.log10(np.abs(np.fft.rfft(data)) + 1e-9)
                # downsample for display
                max_f = 8000
                mask  = freqs <= max_f
                ax2.plot(freqs[mask], spec[mask], color=color, linewidth=0.5, alpha=0.85)
                ax2.set_title(title.replace("Waveform", "Spectrum"),
                              color="#c0c0c8", fontsize=7, pad=4)
                ax2.set_xlabel("Freq (Hz)", color="#606068", fontsize=6)
                ax2.set_ylabel("dB",        color="#606068", fontsize=6)
                ax2.tick_params(colors="#606068", labelsize=6)
                for spine in ax2.spines.values():
                    spine.set_edgecolor("#252528")

            canvas = FigureCanvasTkAgg(fig, master=self._chart_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="x")

        except Exception as e:
            tk.Label(self._chart_frame,
                     text=f"Chart error: {e}",
                     font=("Courier New", 9), bg=self.CARD,
                     fg=self.RED).pack(pady=10)

    def _on_error(self, msg):
        self._prog.stop()
        self.analyse_btn.configure(state="normal", text="⚡  Analyse Similarity")
        self._set_status("Analysis failed", self.RED)
        self._log(f"ERROR: {msg}")
        messagebox.showerror("Analysis Error", msg)


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    missing = []
    if not RESEMBLYZER_OK:  missing.append("resemblyzer")
    if not LIBROSA_OK:      missing.append("librosa")
    if not MATPLOTLIB_OK:   missing.append("matplotlib")

    if missing:
        print("\n" + "="*60)
        print("  Install for full functionality:")
        print(f"    pip install {' '.join(missing)} sounddevice soundfile numpy scipy")
        print("  Core analysis works without them (reduced metrics).")
        print("="*60 + "\n")

    App().mainloop()