"""Setup window for the eye-tracking monitor switcher (stage 2a).

Detects your monitors, shows the webcam, walks you through calibration
(a dot on each monitor), and lets you live-test which monitor it thinks
you're looking at. Optionally switches window focus to the top window on
the monitor you look at (GNOME extension, see focus_backend.py).

Install and run with the helper scripts:
    ./setup.sh     (once: creates .venv, installs packages, downloads the model)
    ./run.sh
"""

import base64
import os
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk
import tkinter.font as tkfont

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

import focus_backend as fb
import gaze_core as gc

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

TICK_MS = 30
INTRO_S, SETTLE_S, COLLECT_S = 2.5, 0.7, 1.0
MIN_SAMPLES = 15            # per monitor, else calibration is rejected
# Setup window theme
BG = "#242423"
CARD = "#333533"
BORDER = "#f5cb5c"
TEXT = "#e8eddf"
MUTED = "#e8eddf"
ACCENT = "#f5cb5c"
ACCENT_HOVER = "#ffd978"
OK, OK_BG = "#15803d", "#dcfce7"
WARN, WARN_BG = "#b45309", "#fef3c7"
HIGHLIGHT = "#ffd978"

def round_rect(canvas, x1, y1, x2, y2, r, **kw):
    """Draw a rounded rectangle as a smoothed polygon."""
    r = max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
           x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
           x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, **kw)


class RoundedPanel(tk.Canvas):
    """A rounded container. Put widgets in `.body`.
    `surface` is the colour behind the panel so the corners blend in."""

    def __init__(self, parent, surface=BG, fill=CARD, outline=BORDER, radius=16, pad=14):
        super().__init__(parent, bg=surface, highlightthickness=0, bd=0)
        self._fill, self._outline, self._radius, self._pad = fill, outline, radius, pad
        self.body = tk.Frame(self, bg=fill)
        self._win = self.create_window(pad, pad, window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._on_body)
        self.bind("<Configure>", self._on_resize)

    def _on_body(self, e):
        p = self._pad
        self.config(width=self.body.winfo_reqwidth() + 2 * p,
                    height=self.body.winfo_reqheight() + 2 * p)

    def _on_resize(self, e):
        p = self._pad
        self.itemconfigure(self._win, width=max(1, e.width - 2 * p),
                           height=max(1, e.height - 2 * p))
        self._draw()

    def _draw(self):
        self.delete("bg")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4 or h < 4:
            return
        round_rect(self, 1, 1, w - 2, h - 2, self._radius,
                   fill=self._fill, outline=self._outline, width=1, tags="bg")
        self.tag_lower("bg")

    def set_colors(self, fill, outline):
        self._fill, self._outline = fill, outline
        self.body.config(bg=fill)
        self._draw()


class RoundedButton(tk.Canvas):
    """A yellow pill button. `surface` is the colour behind it."""

    def __init__(self, parent, text, command, surface=CARD, fill=ACCENT,
                 hover=ACCENT_HOVER, fg=BG, radius=14, padx=14, pady=6, bold=False):
        font = tkfont.nametofont("TkDefaultFont").copy()
        if bold:
            font.configure(weight="bold")
        self._font = font
        bw = font.measure(text) + 2 * padx
        bh = font.metrics("linespace") + 2 * pady
        super().__init__(parent, width=bw, height=bh, bg=surface,
                         highlightthickness=0, bd=0, cursor="hand2")
        self._bw, self._bh = bw, bh      # not _w: tkinter uses that name internally
        self._cmd = command
        self._fill, self._hover = fill, hover
        self._shape = round_rect(self, 0, 0, bw - 1, bh - 1, radius, fill=fill, outline="")
        self.create_text(bw // 2, bh // 2, text=text, fill=fg, font=font)
        self.bind("<Enter>", lambda e: self.itemconfigure(self._shape, fill=self._hover))
        self.bind("<Leave>", lambda e: self.itemconfigure(self._shape, fill=self._fill))
        self.bind("<ButtonRelease-1>", self._on_release)

    def _on_release(self, e):
        if 0 <= e.x < self._bw and 0 <= e.y < self._bh:
            self._cmd()

    def set_surface(self, color):
        self.config(bg=color)

class App:
    def __init__(self, root):
        self.root = root
        root.title("Eye Monitor Switcher - Setup")
        root.resizable(False, False)
        self.setup_style()

        self.monitors = []
        self.model = gc.GazeModel()
        self.clf = gc.StableClassifier(self.model)
        self.cap = None
        self.cal = None               # active calibration state, or None
        self.overlay = None
        self.preview_img = None
        self.rows = []                # (frame, label, status_label, default_bg)
        self.shown_current = "unset"
        self.last_cam_text = None
        self.backend = fb.get_backend()
        self.shown_result = None

        self.last_ts_ms = 0   # MediaPipe video mode needs strictly increasing timestamps
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )

        cfg = gc.load_config()
        self.cam_index = tk.IntVar(value=(cfg or {}).get("camera_index", 0))

        self.build_ui()
        self.rescan()
        self.open_camera()
        self.tick()

    def setup_style(self):
        self.font_family = tkfont.nametofont("TkDefaultFont").actual("family")
        fam = self.font_family
        self.root.configure(bg=BG)
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass

        st.configure("TFrame", background=BG)
        st.configure("Card.TFrame", background=CARD)

        st.configure("Title.TLabel", background=BG, foreground=TEXT, font=(fam, 18, "bold"))
        st.configure("Subtitle.TLabel", background=BG, foreground=MUTED)
        st.configure("Card.TLabel", background=CARD, foreground=TEXT)
        st.configure("Muted.Card.TLabel", foreground=MUTED)
        st.configure("Ok.Card.TLabel", foreground=OK)
        st.configure("Warn.Card.TLabel", foreground=WARN)
        st.configure("CardTitle.TLabel", background=CARD, foreground=TEXT,
                    font=(fam, 12, "bold"))
        st.configure("Badge.TLabel", background=ACCENT, foreground="white",
                    font=(fam, 9, "bold"), padding=(7, 1))
        st.configure("Preview.TLabel", background="#111827", foreground="#9ca3af",
                    anchor="center")

        st.configure("Badge.TLabel", background=ACCENT, foreground=BG,
                    font=(fam, 9, "bold"), padding=(7, 1))
        st.configure("Badge.TLabel", background=ACCENT, foreground=BG,
                    font=(fam, 9, "bold"), padding=(7, 1))
        st.configure("Badge.TLabel", background=ACCENT, foreground=BG,
                    font=(fam, 9, "bold"), padding=(7, 1))
        st.configure("Badge.TLabel", background=ACCENT, foreground=BG,
                    font=(fam, 9, "bold"), padding=(7, 1))

        st.configure("Card.TCheckbutton", background=CARD, foreground=TEXT)
        st.map("Card.TCheckbutton", background=[("active", CARD)])

    def card(self, parent, step, title):
        """A rounded panel with a numbered header. Returns (outer, body)."""
        outer = RoundedPanel(parent, surface=BG, radius=18, pad=14)
        head = ttk.Frame(outer.body, style="Card.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text=str(step), style="Badge.TLabel").pack(side="left")
        ttk.Label(head, text=title, style="CardTitle.TLabel").pack(side="left", padx=(8, 0))
        body = ttk.Frame(outer.body, style="Card.TFrame")
        body.pack(fill="both", expand=True)
        return outer, body

    # ---------------------------------------------------------------- UI --
    def build_ui(self):
        main = ttk.Frame(self.root, padding=18)
        main.grid(row=0, column=0)

        header = ttk.Frame(main)
        header.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        ttk.Label(header, text="Gaze", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Look at a monitor to move your typing focus to it.",
                  style="Subtitle.TLabel").pack(anchor="w")

        # 1. Camera
        cam_card, cf = self.card(main, 1, "Camera")
        cam_card.grid(row=1, column=0, rowspan=2, sticky="nsew", padx=(0, 8), pady=(0, 8))
        top = ttk.Frame(cf, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 8))
        ttk.Label(top, text="Camera index", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(top, from_=0, to=9, width=3, textvariable=self.cam_index).pack(
            side="left", padx=6
        )
        RoundedButton(top, "Open", self.open_camera).pack(side="left")
        self.preview = ttk.Label(cf, text="Starting camera...", style="Preview.TLabel")
        self.preview.pack(fill="x", pady=(0, 8))
        self.cam_status = ttk.Label(cf, text="", style="Muted.Card.TLabel")
        self.cam_status.pack(anchor="w")

        # 2. Monitors
        mon_card, mf = self.card(main, 2, "Monitors")
        mon_card.grid(row=1, column=1, sticky="nsew", padx=(8, 0), pady=(0, 8))
        self.mon_frame = ttk.Frame(mf, style="Card.TFrame")
        self.mon_frame.pack(fill="x")
        self.mon_note = ttk.Label(mf, text="", wraplength=380, style="Warn.Card.TLabel")
        self.mon_note.pack(fill="x", pady=(4, 0))
        bf = ttk.Frame(mf, style="Card.TFrame")
        bf.pack(fill="x", pady=(8, 0))
        RoundedButton(bf, "Rescan", self.rescan).pack(side="left")
        RoundedButton(bf, "Identify", self.identify).pack(side="left", padx=6)

        # 3. Calibrate
        cal_card, kf = self.card(main, 3, "Calibrate")
        cal_card.grid(row=2, column=1, sticky="nsew", padx=(8, 0), pady=(0, 8))
        ttk.Label(
            kf,
            wraplength=380,
            justify="left",
            style="Muted.Card.TLabel",
            text=(
                "Sit in your normal typing position. A dot will appear on each "
                "monitor in turn - look at it until it moves. Takes about "
                "10 seconds per monitor. Redo it if you move your chair or camera."
            ),
        ).pack(fill="x", pady=(0, 10))
        RoundedButton(kf, "Calibrate all monitors",
                      lambda: self.start_calibration(None),
                      bold=True, padx=18, pady=8).pack(anchor="w")

        # 4. Live test
        live_card, lf = self.card(main, 4, "Live test")
        live_card.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.live_label = tk.Label(lf, text="-", bg=CARD, fg=MUTED,
                                   font=(self.font_family, 20, "bold"))
        self.live_label.pack(pady=(4, 10))
        self.switch_var = tk.BooleanVar(value=False)
        self.switch_chk = ttk.Checkbutton(
            lf,
            text="Switch window focus to the monitor I look at",
            style="Card.TCheckbutton",
            variable=self.switch_var,
            command=self.on_switch_toggle,
        )
        self.switch_chk.pack(pady=(0, 4))
        self.focus_status = ttk.Label(lf, text="", wraplength=620, justify="center",
                                      style="Muted.Card.TLabel")
        self.focus_status.pack(pady=(0, 2))
        if self.backend is None:
            self.switch_chk.state(["disabled"])
            self.focus_status.config(text=fb.unsupported_message())

    def rebuild_rows(self):
        for w in self.mon_frame.winfo_children():
            w.destroy()
        self.rows = []
        fam = self.font_family
        for i, m in enumerate(self.monitors):
            panel = RoundedPanel(self.mon_frame, surface=CARD, radius=14, pad=10)
            panel.pack(fill="x", pady=3)
            f = panel.body
            text = tk.Frame(f, bg=CARD)
            text.pack(side="left", fill="x", expand=True)
            name = f"Monitor {i + 1}" + ("  (primary)" if m["primary"] else "")
            title = tk.Label(text, text=name, bg=CARD, fg=TEXT, anchor="w",
                             font=(fam, 11, "bold"))
            title.pack(fill="x")
            sub = tk.Label(text, text=f"{m['w']}x{m['h']} at ({m['x']},{m['y']})",
                           bg=CARD, fg=MUTED, anchor="w")
            sub.pack(fill="x")
            btn = RoundedButton(f, "Recalibrate",
                                lambda i=i: self.start_calibration([i]),
                                padx=12, pady=4)
            btn.pack(side="right", padx=(6, 0))
            st = tk.Label(f, text="", padx=8, pady=2, font=(fam, 9, "bold"))
            st.pack(side="right")
            self.rows.append((panel, [text, title, sub], st, btn))
        self.refresh_rows()

    def refresh_rows(self):
        for i, (panel, parts, st, btn) in enumerate(self.rows):
            cal = self.model.has(i)
            st.config(text="Calibrated" if cal else "Not calibrated",
                      bg=OK_BG if cal else WARN_BG, fg=OK if cal else WARN)
            looking = i == self.clf.current and self.live_active()
            bg = HIGHLIGHT if looking else CARD
            panel.set_colors(fill=bg, outline=ACCENT if looking else BORDER)
            for w in parts:
                w.config(bg=bg)
            btn.set_surface(bg)

    def on_switch_toggle(self):
        if not self.switch_var.get():
            self.focus_status.config(text="Focus switching is off.")
            return
        ok, msg = self.backend.check()
        if not ok:
            self.switch_var.set(False)
        self.focus_status.config(text=msg)

    def live_active(self):
        return self.cal is None and self.model.ready(len(self.monitors))

    # ---------------------------------------------------------- monitors --
    def rescan(self):
        try:
            self.monitors = gc.detect_monitors()
        except Exception as e:  # screeninfo raises if it can't enumerate
            messagebox.showerror("Monitor detection failed", str(e))
            self.monitors = []

        self.model = gc.GazeModel()
        self.clf = gc.StableClassifier(self.model)
        self.shown_current = "unset"
        note = ""

        cfg = gc.load_config()
        sig = gc.monitor_signature(self.monitors)
        if cfg and cfg.get("signature") == sig:
            self.model.from_dict(cfg["model"])
        elif cfg:
            note = "Your monitor layout changed since the last calibration - please recalibrate."

        if len(self.monitors) < 2:
            note = "Only one monitor detected. You need at least two."
        self.mon_note.config(text=note)
        self.rebuild_rows()
        self.update_live_text(None)

    def make_overlay(self, m, bg="black"):
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.geometry(f"{m['w']}x{m['h']}{m['x']:+d}{m['y']:+d}")
        win.configure(bg=bg)
        try:
            win.attributes("-topmost", True)
        except tk.TclError:
            pass
        canvas = tk.Canvas(win, width=m["w"], height=m["h"], bg=bg, highlightthickness=0)
        canvas.pack()
        win.update_idletasks()
        return win, canvas

    def identify(self):
        for i, m in enumerate(self.monitors):
            win, canvas = self.make_overlay(m, bg="#111111")
            canvas.create_text(
                m["w"] // 2,
                m["h"] // 2,
                text=str(i + 1),
                fill="white",
                font=("TkDefaultFont", max(40, m["h"] // 3), "bold"),
            )
            win.after(1800, win.destroy)

    # ------------------------------------------------------------ camera --
    def open_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        idx = int(self.cam_index.get())
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap = cap
        else:
            self.set_cam_text(f"Could not open camera {idx}. Try another index.")

    def set_cam_text(self, text):
        if text != self.last_cam_text:
            style = "Ok.Card.TLabel" if text == "Face detected" else "Warn.Card.TLabel"
            self.cam_status.config(text=text, style=style)
            self.last_cam_text = text

    def show_frame(self, frame):
        h, w = frame.shape[:2]
        tw = self.preview.winfo_width()
        if tw < 100:                      # not laid out yet
            tw = 320
        small = cv2.resize(frame, (tw, int(tw * h / w)))
        ok, buf = cv2.imencode(".png", small)
        if ok:
            self.preview_img = tk.PhotoImage(data=base64.b64encode(buf.tobytes()))
            self.preview.config(image=self.preview_img)

    # ------------------------------------------------------- calibration --
    def start_calibration(self, indices):
        if self.cal:
            return
        if len(self.monitors) < 2:
            messagebox.showwarning("Calibration", "You need at least two monitors.")
            return
        if self.cap is None:
            messagebox.showwarning("Calibration", "Open a working camera first.")
            return
        if indices is None:
            indices = list(range(len(self.monitors)))

        steps = []
        for m in indices:
            steps.append(("intro", m, 0))
            steps += [("point", m, p) for p in range(len(gc.CAL_POINTS))]
        self.cal = {
            "steps": steps,
            "i": -1,
            "t0": 0.0,
            "samples": {m: [] for m in indices},
            "win_mon": None,
            "canvas": None,
        }
        self.clf.reset()
        self.update_live_text(None)
        self.refresh_rows()
        self.cal_advance(time.time())

    def cal_advance(self, now):
        c = self.cal
        c["i"] += 1
        c["t0"] = now
        if c["i"] >= len(c["steps"]):
            self.cal_finish()
            return
        kind, m, p = c["steps"][c["i"]]
        mon = self.monitors[m]

        if c["win_mon"] != m:
            self.close_overlay()
            win, canvas = self.make_overlay(mon)
            win.bind("<Button-1>", lambda e: self.cal_cancel())
            win.bind("<Escape>", lambda e: self.cal_cancel())
            self.overlay = win
            c["canvas"], c["win_mon"] = canvas, m

        canvas = c["canvas"]
        canvas.delete("all")
        if kind == "intro":
            canvas.create_text(
                mon["w"] // 2,
                mon["h"] // 2,
                fill="white",
                justify="center",
                font=("TkDefaultFont", 26),
                text=(
                    f"Calibrating Monitor {m + 1}\n\n"
                    "Look at each dot as it appears.\n"
                    "Keep your head in your normal typing position.\n\n"
                    "(click anywhere to cancel)"
                ),
            )
        else:
            fx, fy = gc.CAL_POINTS[p]
            x, y = int(fx * mon["w"]), int(fy * mon["h"])
            canvas.create_oval(x - 18, y - 18, x + 18, y + 18,
                               fill="#ff3b30", outline="white", width=3)
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="white", outline="")

    def cal_update(self, feat, now):
        c = self.cal
        kind, m, _ = c["steps"][c["i"]]
        el = now - c["t0"]
        if kind == "intro":
            if el >= INTRO_S:
                self.cal_advance(now)
            return
        if SETTLE_S <= el < SETTLE_S + COLLECT_S and feat is not None:
            c["samples"][m].append(feat)
        if el >= SETTLE_S + COLLECT_S:
            self.cal_advance(now)

    def cal_finish(self):
        c = self.cal
        self.close_overlay()
        self.cal = None
        bad = []
        for m, samples in c["samples"].items():
            if len(samples) >= MIN_SAMPLES:
                self.model.set_from_samples(m, samples)
            else:
                bad.append(m + 1)
        gc.save_config(self.model, gc.monitor_signature(self.monitors),
                       int(self.cam_index.get()))
        self.clf.reset()
        self.shown_current = "unset"
        self.refresh_rows()
        if bad:
            messagebox.showwarning(
                "Calibration",
                f"Not enough face data for monitor(s) {bad}. Make sure your face "
                "is visible and well lit, then recalibrate those monitors.",
            )

    def cal_cancel(self):
        self.close_overlay()
        self.cal = None
        self.refresh_rows()

    def close_overlay(self):
        if self.overlay is not None:
            try:
                self.overlay.destroy()
            except tk.TclError:
                pass
            self.overlay = None

    # --------------------------------------------------------- main loop --
    def update_live_text(self, current):
        color = MUTED
        if self.cal:
            text = "Calibrating..."
        elif len(self.monitors) < 2:
            text = "Need at least 2 monitors"
        elif not self.model.ready(len(self.monitors)):
            text = "Calibrate to start live test"
        elif current is None:
            text = "Waiting for face..."
        else:
            text = f"Looking at: Monitor {current + 1}"
            color = ACCENT
        self.live_label.config(text=text, fg=color)

    def tick(self):
        now = time.time()
        feat = None
        if self.cap is not None:
            ok, frame = self.cap.read()
            if ok:
                frame = cv2.flip(frame, 1)   # mirror so it feels natural
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.last_ts_ms = max(self.last_ts_ms + 1, int(time.monotonic() * 1000))
                res = self.landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.last_ts_ms
                )
                if res.face_landmarks:
                    lm = res.face_landmarks[0]
                    feat = gc.extract_features(lm)
                    h, w = frame.shape[:2]
                    for idx in (gc.L_IRIS, gc.R_IRIS):
                        cv2.circle(frame, (int(lm[idx].x * w), int(lm[idx].y * h)),
                                   3, (0, 255, 0), -1)
                    self.set_cam_text("Face detected")
                else:
                    self.set_cam_text("No face detected - face the camera")
                self.show_frame(frame)

        if self.cal:
            self.cal_update(feat, now)
        elif feat is not None and self.model.ready(len(self.monitors)):
            current, _ = self.clf.update(feat, now)
            if current != self.shown_current:
                self.shown_current = current
                self.update_live_text(current)
                self.refresh_rows()
                if self.backend is not None and self.switch_var.get():
                    self.backend.focus_monitor_async(current)

        result = self.backend.last_result if self.backend is not None else None
        if result and result != self.shown_result:
            self.shown_result = result
            self.focus_status.config(text=f"Monitor {result[0] + 1}: {result[1]}")

        self.root.after(TICK_MS, self.tick)

    def on_close(self):
        self.close_overlay()
        if self.cap is not None:
            self.cap.release()
        self.landmarker.close()
        self.root.destroy()


def main():
    if not os.path.exists(MODEL_PATH):
        print("Missing face_landmarker.task - run ./setup.sh to download it.")
        sys.exit(1)
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
