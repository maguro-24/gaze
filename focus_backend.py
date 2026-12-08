"""Focus-switching backends.

Right now: GNOME (Wayland or X11) via the small Shell extension in
gnome-extension/, called over D-Bus with `gdbus` (no extra Python packages).
"""

import ast
import json
import os
import shutil
import subprocess
import threading

BUS_DEST = "org.gnome.Shell"
OBJ_PATH = "/org/eyeswitch/Focus"
IFACE = "org.eyeswitch.Focus"
EXT_UUID = "eyeswitch@local"

FRIENDLY = {
    "ok": "focused its top window",
    "no window": "no open window on that monitor",
}


def _parse(stdout):
    """gdbus prints GVariant text like ('payload',); return the payload."""
    val = ast.literal_eval(stdout.strip())
    return val[0] if isinstance(val, tuple) else val


class GnomeBackend:
    name = "GNOME extension"

    def __init__(self):
        self.last_result = None   # (monitor_index, message), set from a worker thread

    def _call(self, method, *args, timeout=2.0):
        if shutil.which("gdbus") is None:
            raise RuntimeError("gdbus not found (install libglib2.0-bin)")
        cmd = ["gdbus", "call", "--session", "--dest", BUS_DEST,
               "--object-path", OBJ_PATH, "--method", f"{IFACE}.{method}",
               *[str(a) for a in args]]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip() or f"gdbus exit {r.returncode}")
        return _parse(r.stdout)

    def list_monitors(self):
        return json.loads(self._call("ListMonitors"))

    def check(self):
        """Return (ok, message) describing whether the extension is reachable."""
        try:
            n = len(self.list_monitors())
        except Exception as e:
            return False, (
                "The GNOME extension isn't reachable. Log out and back in, then run:\n"
                f"gnome-extensions enable {EXT_UUID}\n({str(e)[:140]})"
            )
        return True, f"Connected - GNOME reports {n} monitor(s)."

    def focus_monitor_async(self, index):
        """Focus the top window on monitor `index` without blocking the UI."""
        def work():
            try:
                res = self._call("FocusMonitor", index)
            except Exception as e:
                res = f"error: {str(e)[:140]}"
            self.last_result = (index, FRIENDLY.get(res, res))

        threading.Thread(target=work, daemon=True).start()


def get_backend():
    """Pick a backend for this desktop, or None if unsupported."""
    if "gnome" in os.environ.get("XDG_CURRENT_DESKTOP", "").lower():
        return GnomeBackend()
    return None


def unsupported_message():
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "") or "unknown"
    return f"Focus switching isn't supported on this desktop yet ({desktop})."
