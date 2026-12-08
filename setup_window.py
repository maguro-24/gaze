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

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

import focus_backend as fb
import gaze_core as gc

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

TICK_MS = 30
INTRO_S, SETTLE_S, COLLECT_S = 2.5, 0.7, 1.0
MIN_SAMPLES = 15            # per monitor, else calibration is rejected
HIGHLIGHT = "#c8f7c5"


class App:
    def __init__(self, root):
        self.root = root
        root.title("Eye Monitor Switcher - Setup")
        root.resizable(False, False)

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

    # ---------------------------------------------------------------- UI --
    def build_ui(self):
        pad = dict(padx=10, pady=6)

        mf = ttk.LabelFrame(self.root, text="1. Monitors")
        mf.grid(row=0, column=0, sticky="nsew", **pad)
        self.mon_frame = ttk.Frame(mf)
        self.mon_frame.pack(fill="x", padx=8, pady=6)
        self.mon_note = ttk.Label(mf, text="", wraplength=380, foreground="#b45309")
        self.mon_note.pack(fill="x", padx=8)
        bf = ttk.Frame(mf)
        bf.pack(fill="x", padx=8, pady=8)
        ttk.Button(bf, text="Rescan", command=self.rescan).pack(side="left")
        ttk.Button(bf, text="Identify", command=self.identify).pack(side="left", padx=6)

        kf = ttk.LabelFrame(self.root, text="3. Calibrate")
        kf.grid(row=1, column=0, sticky="nsew", **pad)
        ttk.Label(
            kf,
            wraplength=380,
            justify="left",
            text=(
                "Sit in your normal typing position. A dot will appear on each "
                "monitor in turn - look at it until it moves. Takes about "
                "10 seconds per monitor. Redo it if you move your chair or camera."
            ),
        ).pack(fill="x", padx=8, pady=6)
        ttk.Button(
            kf,
            text="Calibrate all monitors",
            command=lambda: self.start_calibration(None),
        ).pack(padx=8, pady=(0, 8), anchor="w")

        cf = ttk.LabelFrame(self.root, text="2. Camera")
        cf.grid(row=0, column=1, rowspan=2, sticky="nsew", **pad)
        top = ttk.Frame(cf)
        top.pack(fill="x", padx=8, pady=6)
        ttk.Label(top, text="Camera index:").pack(side="left")
        ttk.Spinbox(top, from_=0, to=9, width=3, textvariable=self.cam_index).pack(
            side="left", padx=4
        )
        ttk.Button(top, text="Open", command=self.open_camera).pack(side="left")
        self.preview = ttk.Label(cf)
        self.preview.pack(padx=8, pady=4)
        self.cam_status = ttk.Label(cf, text="")
        self.cam_status.pack(padx=8, pady=(0, 8))

        lf = ttk.LabelFrame(self.root, text="4. Live test")
        lf.grid(row=2, column=0, columnspan=2, sticky="ew", **pad)
        self.live_label = ttk.Label(lf, text="-", font=("TkDefaultFont", 16, "bold"))
        self.live_label.pack(padx=8, pady=8)
        self.switch_var = tk.BooleanVar(value=False)
        self.switch_chk = ttk.Checkbutton(
            lf,
            text="Switch window focus to the monitor I look at",
            variable=self.switch_var,
            command=self.on_switch_toggle,
        )
        self.switch_chk.pack(padx=8, pady=(0, 4))
        self.focus_status = ttk.Label(lf, text="", wraplength=620, justify="center")
        self.focus_status.pack(padx=8, pady=(0, 8))
        if self.backend is None:
            self.switch_chk.state(["disabled"])
            self.focus_status.config(text=fb.unsupported_message())

    def rebuild_rows(self):
        for w in self.mon_frame.winfo_children():
            w.destroy()
        self.rows = []
        for i, m in enumerate(self.monitors):
            f = tk.Frame(self.mon_frame, bd=1, relief="groove")
            f.pack(fill="x", pady=2)
            default_bg = f.cget("bg")
            text = f"Monitor {i + 1}: {m['w']}x{m['h']} at ({m['x']},{m['y']})"
            if m["primary"]:
                text += "  [primary]"
            lbl = tk.Label(f, text=text, anchor="w")
            lbl.pack(side="left", padx=6, pady=4)
            ttk.Button(
                f, text="Recalibrate", command=lambda i=i: self.start_calibration([i])
            ).pack(side="right", padx=4)
            st = tk.Label(f, text="", width=16)
            st.pack(side="right")
            self.rows.append((f, lbl, st, default_bg))
        self.refresh_rows()

    def refresh_rows(self):
        for i, (f, lbl, st, default_bg) in enumerate(self.rows):
            st.config(text="calibrated" if self.model.has(i) else "not calibrated")
            bg = HIGHLIGHT if i == self.clf.current and self.live_active() else default_bg
            for w in (f, lbl, st):
                w.config(bg=bg)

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
            self.cam_status.config(text=text)
            self.last_cam_text = text

    def show_frame(self, frame):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (320, int(320 * h / w)))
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
        self.live_label.config(text=text)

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
