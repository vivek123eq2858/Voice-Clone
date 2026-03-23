"""
Voice Clone Agent
=================
Uses Coqui TTS (XTTS v2) for fully LOCAL voice cloning — no API key required.

Install dependencies:
    pip install TTS sounddevice soundfile numpy

Then run:
    python voice_clone_agent.py
"""

import os
import threading
import tempfile
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf

# ── Lazy TTS import (so GUI loads instantly) ──────────────────────────────────
TTS_AVAILABLE = False
try:
    from TTS.api import TTS
    TTS_AVAILABLE = True
except ImportError:
    pass


# ══════════════════════════════════════════════════════════════════════════════
#  Audio Recorder
# ══════════════════════════════════════════════════════════════════════════════

class AudioRecorder:
    """Records microphone audio using sounddevice."""

    def __init__(self, samplerate=22050, channels=1):
        self.samplerate = samplerate
        self.channels   = channels
        self._frames    = []
        self._recording = False
        self._stream    = None

    def start(self):
        self._frames    = []
        self._recording = True

        def callback(indata, frames, time_info, status):
            if self._recording:
                self._frames.append(indata.copy())

        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            callback=callback,
            dtype="float32",
        )
        self._stream.start()

    def stop(self):
        self._recording = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def save(self, filepath: str) -> bool:
        if not self._frames:
            return False
        audio = np.concatenate(self._frames, axis=0)
        sf.write(filepath, audio, self.samplerate)
        return True

    @property
    def is_recording(self):
        return self._recording


# ══════════════════════════════════════════════════════════════════════════════
#  Voice Clone Engine  (Coqui XTTS-v2)
# ══════════════════════════════════════════════════════════════════════════════

class VoiceCloneEngine:
    """
    Wraps Coqui TTS XTTS-v2.
    Model is downloaded once (~2 GB) to ~/.local/share/tts/
    """

    MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

    LANGUAGES = {
        "English":          "en",
        "Hindi":            "hi",
        "Spanish":          "es",
        "French":           "fr",
        "German":           "de",
        "Italian":          "it",
        "Portuguese":       "pt",
        "Polish":           "pl",
        "Turkish":          "tr",
        "Russian":          "ru",
        "Dutch":            "nl",
        "Czech":            "cs",
        "Arabic":           "ar",
        "Chinese":          "zh-cn",
        "Japanese":         "ja",
        "Korean":           "ko",
    }

    def __init__(self):
        self.tts    = None
        self.loaded = False

    def load(self, progress_cb=None):
        """Load XTTS-v2 (downloads on first run)."""
        if not TTS_AVAILABLE:
            raise RuntimeError(
                "Coqui TTS is not installed.\nRun:  pip install TTS"
            )
        if progress_cb:
            progress_cb("Downloading / loading XTTS-v2  (~2 GB on first run) ...")
        self.tts    = TTS(self.MODEL_NAME)
        self.loaded = True
        if progress_cb:
            progress_cb("Model loaded successfully ✓")

    def synthesize(self, text: str, speaker_wav: str, language: str, output_path: str):
        """Clone voice from speaker_wav and synthesize text."""
        if not self.loaded:
            raise RuntimeError("Call load() first.")
        self.tts.tts_to_file(
            text=text,
            speaker_wav=speaker_wav,
            language=language,
            file_path=output_path,
        )

    @staticmethod
    def play(filepath: str):
        """Blocking playback via sounddevice."""
        data, sr = sf.read(filepath, dtype="float32")
        sd.play(data, sr)
        sd.wait()


# ══════════════════════════════════════════════════════════════════════════════
#  GUI
# ══════════════════════════════════════════════════════════════════════════════

class VoiceCloneApp(tk.Tk):

    # ── palette ──
    BG     = "#0c0c0e"
    CARD   = "#141416"
    BORDER = "#2a2a2e"
    TEXT   = "#f4f4f5"
    MUTED  = "#71717a"
    ACCENT = "#4ade80"    # green
    RED    = "#f87171"
    YELLOW = "#fbbf24"

    def __init__(self):
        super().__init__()
        self.title("Voice Clone Agent")
        self.configure(bg=self.BG)
        self.minsize(700, 780)

        self.engine           = VoiceCloneEngine()
        self.recorder         = AudioRecorder()
        self.speaker_wav_path = tk.StringVar(value="")
        self.selected_lang    = tk.StringVar(value="English")
        self.status_msg       = tk.StringVar(value="Ready — load model to begin")
        self._record_secs     = 0
        self._record_timer    = None
        self._output_file     = None

        self._build_ui()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _card_frame(self, parent):
        return tk.Frame(
            parent, bg=self.CARD,
            highlightthickness=1,
            highlightbackground=self.BORDER,
        )

    def _lbl(self, parent, text, size=11, bold=False, color=None, bg=None):
        w = "bold" if bold else "normal"
        return tk.Label(
            parent, text=text,
            font=("Courier New", size, w),
            bg=bg or self.BG,
            fg=color or self.TEXT,
        )

    def _btn(self, parent, text, cmd, accent=False, danger=False, **kw):
        bg  = self.ACCENT if accent else (self.RED if danger else self.CARD)
        fg  = "#000"      if accent else self.TEXT
        hbg = "#86efac"   if accent else self.BORDER
        return tk.Button(
            parent, text=text, command=cmd,
            font=("Courier New", 11, "bold" if accent else "normal"),
            bg=bg, fg=fg, relief="flat",
            highlightthickness=1, highlightbackground=self.BORDER,
            activebackground=hbg, activeforeground=fg,
            cursor="hand2", padx=12, pady=7, **kw,
        )

    def _log(self, msg):
        self._log_box.configure(state="normal")
        ts = time.strftime("%H:%M:%S")
        self._log_box.insert("end", f"[{ts}]  {msg}\n")
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    def _set_status(self, msg, color=None):
        self.status_msg.set(msg)
        self._status_dot.configure(fg=color or self.MUTED)

    # ── UI build ─────────────────────────────────────────────────────────────

    def _section(self, text):
        tk.Label(
            self, text=text,
            font=("Courier New", 10, "bold"),
            bg=self.BG, fg=self.MUTED, anchor="w",
        ).pack(fill="x", padx=24, pady=(14, 4))

    def _build_ui(self):
        # ── title bar ──
        title_row = tk.Frame(self, bg=self.BG, pady=18)
        title_row.pack(fill="x", padx=24)
        self._lbl(title_row, "◈  VOICE CLONE AGENT", size=15, bold=True,
                  color=self.ACCENT, bg=self.BG).pack(side="left")
        self._lbl(title_row, "powered by Coqui XTTS-v2  •  fully local",
                  size=9, color=self.MUTED, bg=self.BG).pack(side="left", padx=14)

        # ══ STEP 1: Load model ══
        self._section("01 ─── Load Model")
        c1 = self._card_frame(self)
        c1.pack(fill="x", padx=24, pady=(0, 4))
        p1 = tk.Frame(c1, bg=self.CARD, padx=16, pady=14)
        p1.pack(fill="x")
        self._lbl(p1, "XTTS-v2  |  17 languages  |  ~2 GB download (once)",
                  size=10, color=self.MUTED, bg=self.CARD).pack(anchor="w")
        tk.Frame(p1, bg=self.BORDER, height=1).pack(fill="x", pady=8)
        row = tk.Frame(p1, bg=self.CARD)
        row.pack(anchor="w")
        self.load_btn = self._btn(row, "⬇  Load / Initialize Model",
                                  self._load_model, accent=True)
        self.load_btn.pack(side="left")
        self.load_status_lbl = self._lbl(row, "", size=10, color=self.MUTED, bg=self.CARD)
        self.load_status_lbl.pack(side="left", padx=12)

        # ══ STEP 2: Voice sample ══
        self._section("02 ─── Provide Voice Sample  (≥ 6 s recommended)")
        c2 = self._card_frame(self)
        c2.pack(fill="x", padx=24, pady=(0, 4))
        p2 = tk.Frame(c2, bg=self.CARD, padx=16, pady=14)
        p2.pack(fill="x")

        # record row
        rrow = tk.Frame(p2, bg=self.CARD)
        rrow.pack(fill="x", pady=(0, 8))
        self.rec_btn = self._btn(rrow, "⏺  Record Voice", self._toggle_record)
        self.rec_btn.pack(side="left")
        self.rec_lbl = tk.Label(rrow, text="", font=("Courier New", 10),
                                bg=self.CARD, fg=self.RED)
        self.rec_lbl.pack(side="left", padx=10)

        # upload row
        urow = tk.Frame(p2, bg=self.CARD)
        urow.pack(fill="x", pady=(0, 8))
        self._lbl(urow, "— or —", size=10, color=self.MUTED, bg=self.CARD).pack(side="left", padx=(0, 10))
        self._btn(urow, "📂  Upload WAV / MP3", self._upload_sample).pack(side="left")

        self.sample_lbl = tk.Label(p2, text="No sample selected",
                                   font=("Courier New", 10),
                                   bg=self.CARD, fg=self.MUTED,
                                   anchor="w", wraplength=540)
        self.sample_lbl.pack(fill="x", pady=(2, 0))

        # ══ STEP 3: Synthesize ══
        self._section("03 ─── Synthesize Speech")
        c3 = self._card_frame(self)
        c3.pack(fill="x", padx=24, pady=(0, 4))
        p3 = tk.Frame(c3, bg=self.CARD, padx=16, pady=14)
        p3.pack(fill="x")

        # language
        lang_row = tk.Frame(p3, bg=self.CARD)
        lang_row.pack(fill="x", pady=(0, 10))
        self._lbl(lang_row, "Language:", size=10, color=self.MUTED, bg=self.CARD).pack(side="left", padx=(0, 8))
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                         fieldbackground=self.BG, background=self.CARD,
                         foreground=self.TEXT, selectforeground=self.TEXT,
                         selectbackground=self.CARD)
        cb = ttk.Combobox(lang_row, textvariable=self.selected_lang,
                          values=list(VoiceCloneEngine.LANGUAGES.keys()),
                          state="readonly", width=20)
        cb.pack(side="left")

        # text box
        self._lbl(p3, "Text to synthesize:", size=10, color=self.MUTED, bg=self.CARD).pack(anchor="w", pady=(0, 4))
        self.text_input = tk.Text(
            p3, height=5, font=("Courier New", 12),
            bg=self.BG, fg=self.TEXT, insertbackground=self.ACCENT,
            relief="flat", highlightthickness=1,
            highlightbackground=self.BORDER, highlightcolor=self.ACCENT,
            padx=10, pady=8, wrap="word",
        )
        self.text_input.pack(fill="x", pady=(0, 12))
        self.text_input.insert("1.0", "Hello! This is my cloned voice speaking to you.")

        # action buttons
        arow = tk.Frame(p3, bg=self.CARD)
        arow.pack(fill="x")
        self.synth_btn = self._btn(arow, "✦  Generate Speech", self._synthesize, accent=True)
        self.synth_btn.pack(side="left", padx=(0, 8))
        self.play_btn  = self._btn(arow, "▶  Play",     self._play_output)
        self.play_btn.configure(state="disabled")
        self.play_btn.pack(side="left", padx=(0, 8))
        self.save_btn  = self._btn(arow, "💾  Save WAV", self._save_output)
        self.save_btn.configure(state="disabled")
        self.save_btn.pack(side="left")

        # ══ Log ══
        self._section("Log")
        log_card = self._card_frame(self)
        log_card.pack(fill="both", expand=True, padx=24, pady=(0, 6))
        self._log_box = tk.Text(
            log_card, height=7, font=("Courier New", 10),
            bg="#09090b", fg="#a1a1aa",
            insertbackground=self.ACCENT,
            relief="flat", state="disabled",
            padx=12, pady=8,
        )
        self._log_box.pack(fill="both", expand=True)

        # ══ Status bar ══
        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x")
        sbar = tk.Frame(self, bg="#09090b", pady=8)
        sbar.pack(fill="x", padx=24)
        self._status_dot = tk.Label(sbar, text="●", font=("Courier New", 10),
                                    bg="#09090b", fg=self.MUTED)
        self._status_dot.pack(side="left", padx=(0, 6))
        tk.Label(sbar, textvariable=self.status_msg,
                 font=("Courier New", 10), bg="#09090b", fg=self.MUTED).pack(side="left")

    # ── Actions ───────────────────────────────────────────────────────────────

    def _load_model(self):
        if not TTS_AVAILABLE:
            messagebox.showerror(
                "Missing Library",
                "Coqui TTS is not installed.\n\nRun in terminal:\n\n"
                "  pip install TTS sounddevice soundfile numpy\n\n"
                "Then restart this app."
            )
            return
        if self.engine.loaded:
            self._log("Model already loaded ✓")
            return
        self.load_btn.configure(state="disabled", text="Loading...")
        self._set_status("Loading model...", self.YELLOW)

        def worker():
            try:
                self.engine.load(progress_cb=lambda m: self.after(0, lambda: self._log(m)))
                self.after(0, self._on_model_loaded)
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_error("Model load failed", err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_model_loaded(self):
        self.load_btn.configure(text="✓  Model Ready", bg="#14532d", fg="#bbf7d0", state="disabled")
        self.load_status_lbl.configure(text="XTTS-v2 loaded", fg=self.ACCENT)
        self._set_status("Model ready", self.ACCENT)
        self._log("XTTS-v2 is ready — provide a voice sample and type your text.")

    def _toggle_record(self):
        if not self.recorder.is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        self.recorder.start()
        self.rec_btn.configure(text="⏹  Stop Recording",
                               bg=self.RED, fg="#fff",
                               highlightbackground=self.RED)
        self._record_secs = 0
        self._tick()
        self._log("Recording... speak clearly into your microphone.")
        self._set_status("Recording...", self.RED)

    def _tick(self):
        if self.recorder.is_recording:
            self._record_secs += 1
            self.rec_lbl.configure(text=f"{self._record_secs}s")
            self._record_timer = self.after(1000, self._tick)

    def _stop_recording(self):
        self.recorder.stop()
        if self._record_timer:
            self.after_cancel(self._record_timer)
        self.rec_btn.configure(text="⏺  Record Voice",
                               bg=self.CARD, fg=self.TEXT,
                               highlightbackground=self.BORDER)
        self.rec_lbl.configure(text="")
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        if self.recorder.save(tmp.name):
            self.speaker_wav_path.set(tmp.name)
            self.sample_lbl.configure(
                text=f"✓  Recorded {self._record_secs}s  →  {tmp.name}",
                fg=self.ACCENT,
            )
            self._log(f"Recording saved ({self._record_secs}s): {tmp.name}")
            self._set_status("Voice sample ready", self.ACCENT)
        else:
            self._log("No audio captured — check your microphone.")
            self._set_status("No audio captured", self.RED)

    def _upload_sample(self):
        path = filedialog.askopenfilename(
            title="Select voice sample",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")],
        )
        if path:
            self.speaker_wav_path.set(path)
            self.sample_lbl.configure(text=f"✓  {os.path.basename(path)}", fg=self.ACCENT)
            self._log(f"Voice sample loaded: {path}")
            self._set_status("Voice sample loaded", self.ACCENT)

    def _synthesize(self):
        if not self.engine.loaded:
            messagebox.showwarning("Not Ready", "Load the model first (Step 01).")
            return
        wav = self.speaker_wav_path.get()
        if not wav or not os.path.exists(wav):
            messagebox.showwarning("No Sample", "Provide a voice sample first (Step 02).")
            return
        text = self.text_input.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("No Text", "Enter text to synthesize.")
            return

        lang_name = self.selected_lang.get()
        lang_code = VoiceCloneEngine.LANGUAGES.get(lang_name, "en")

        self.synth_btn.configure(state="disabled", text="Generating...")
        self._set_status("Synthesizing...", self.YELLOW)
        self._log(f"Synthesizing  [{lang_name} / {lang_code}]  |  {len(text)} chars")

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        self._output_file = tmp.name

        def worker():
            try:
                self.engine.synthesize(text, wav, lang_code, self._output_file)
                self.after(0, self._on_synth_done)
            except Exception as e:
                self.after(0, lambda err=str(e): self._on_error("Synthesis failed", err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_synth_done(self):
        self.synth_btn.configure(state="normal", text="✦  Generate Speech")
        self.play_btn.configure(state="normal")
        self.save_btn.configure(state="normal")
        self._set_status("Speech generated ✓  — playing...", self.ACCENT)
        self._log(f"Output: {self._output_file}  — auto-playing")
        threading.Thread(target=self.engine.play, args=(self._output_file,), daemon=True).start()

    def _play_output(self):
        if self._output_file and os.path.exists(self._output_file):
            self._log("Playing output audio...")
            threading.Thread(target=self.engine.play, args=(self._output_file,), daemon=True).start()

    def _save_output(self):
        if not self._output_file:
            return
        dest = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV audio", "*.wav")],
            title="Save cloned voice output",
        )
        if dest:
            import shutil
            shutil.copy(self._output_file, dest)
            self._log(f"Saved: {dest}")
            messagebox.showinfo("Saved", f"Cloned voice audio saved to:\n{dest}")

    def _on_error(self, title, msg):
        self.synth_btn.configure(state="normal", text="✦  Generate Speech")
        self.load_btn.configure(state="normal", text="⬇  Load / Initialize Model")
        self._set_status(f"Error — {title}", self.RED)
        self._log(f"ERROR  {title}: {msg}")
        messagebox.showerror(title, msg)


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if not TTS_AVAILABLE:
        print("\n" + "="*60)
        print("  Coqui TTS not found. Install dependencies first:")
        print()
        print("    pip install TTS sounddevice soundfile numpy")
        print("="*60 + "\n")

    app = VoiceCloneApp()
    app.mainloop()