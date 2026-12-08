#!/usr/bin/env bash
# One-time setup for the Eye Monitor Switcher (Linux).
# Creates a local virtualenv in .venv, installs dependencies, and downloads
# MediaPipe's face-landmark model. Safe to re-run.
#
# Usage:  ./setup.sh
#         PYTHON=python3.12 ./setup.sh     # use a specific Python

set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
MODEL_FILE="face_landmarker.task"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

echo "== Eye Monitor Switcher setup =="

# --- Python -------------------------------------------------------------
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "Error: '$PY' not found. Install Python 3."
    exit 1
fi
echo "Using $("$PY" --version)"

# --- tkinter (system package, can't be pip-installed) -------------------
if ! "$PY" -c 'import tkinter' >/dev/null 2>&1; then
    echo "Python's tkinter is missing (needed for the setup window)."
    if command -v apt-get >/dev/null 2>&1; then
        read -r -p "Install it now with 'sudo apt-get install python3-tk'? [y/N] " ans
        if [[ "$ans" =~ ^[Yy]$ ]]; then
            sudo apt-get install -y python3-tk
        else
            echo "Install it yourself, then re-run ./setup.sh"
            exit 1
        fi
    else
        echo "Install your distro's tkinter package (e.g. python3-tk, tk, or python3-tkinter)"
        echo "and re-run ./setup.sh"
        exit 1
    fi
fi

# --- Virtual environment ------------------------------------------------
if [ ! -d .venv ]; then
    echo "Creating virtual environment in .venv ..."
    if ! "$PY" -m venv .venv; then
        echo "Failed to create a venv. On Debian/Ubuntu try: sudo apt-get install python3-venv"
        rm -rf .venv
        exit 1
    fi
else
    echo "Using existing .venv"
fi

echo "Installing dependencies (mediapipe is large, this can take a minute) ..."
.venv/bin/python -m pip install --quiet --upgrade pip
# mediapipe pulls in OpenCV and numpy; screeninfo detects the monitors
.venv/bin/python -m pip install --quiet --upgrade mediapipe numpy screeninfo

# --- Face-landmark model ------------------------------------------------
# A real model is several MB; anything tiny is an error page, not a model.
model_ok() { [ -f "$MODEL_FILE" ] && [ "$(wc -c < "$MODEL_FILE")" -gt 1000000 ]; }

if model_ok; then
    echo "Model already downloaded."
else
    rm -f "$MODEL_FILE"
    echo "Downloading face-landmark model ..."
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 2 -o "$MODEL_FILE" "$MODEL_URL" || true
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$MODEL_FILE" "$MODEL_URL" || true
    else
        .venv/bin/python -c "import urllib.request,sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
            "$MODEL_URL" "$MODEL_FILE" || true
    fi
    if ! model_ok; then
        rm -f "$MODEL_FILE"
        echo "Model download failed. Download this file manually:"
        echo "    $MODEL_URL"
        echo "and save it as '$MODEL_FILE' in this folder, then re-run ./setup.sh"
        exit 1
    fi
fi

# --- Verify -------------------------------------------------------------
echo "Verifying install ..."
if ! .venv/bin/python - <<'PYEOF'
import cv2, numpy, screeninfo, tkinter
from mediapipe.tasks.python import vision
vision.FaceLandmarker.create_from_model_path("face_landmarker.task").close()
print("  imports and model OK")
PYEOF
then
    echo "Verification failed - see the error above."
    exit 1
fi

# --- Environment hints --------------------------------------------------
if ! ls /dev/video* >/dev/null 2>&1; then
    echo "Note: no /dev/video* camera devices found. Plug in / enable your webcam."
fi

echo "Session type: ${XDG_SESSION_TYPE:-unknown}   Desktop: ${XDG_CURRENT_DESKTOP:-unknown}"

# --- GNOME focus-switching extension ------------------------------------
# On Wayland, apps can't focus other apps' windows, so a tiny GNOME Shell
# extension does it for us (its source is embedded below).
EXT_UUID="eyeswitch@local"
case "${XDG_CURRENT_DESKTOP:-}" in
    *GNOME*|*gnome*)
        EXT_DIR="$HOME/.local/share/gnome-shell/extensions/$EXT_UUID"
        echo "Installing GNOME Shell extension to $EXT_DIR ..."
        mkdir -p "$EXT_DIR"
        cat > "$EXT_DIR/metadata.json" <<'EYESWITCH_META_EOF'
{
  "uuid": "eyeswitch@local",
  "name": "Eye Monitor Switcher",
  "description": "Lets the eye-tracking app focus the top window on a given monitor (D-Bus: org.eyeswitch.Focus).",
  "shell-version": ["45", "46", "47", "48", "49", "50"],
  "version": 1
}
EYESWITCH_META_EOF
        cat > "$EXT_DIR/extension.js" <<'EYESWITCH_JS_EOF'
// Eye Monitor Switcher - GNOME Shell extension.
//
// Exposes two D-Bus methods on the session bus (via org.gnome.Shell):
//   org.eyeswitch.Focus.ListMonitors() -> JSON [{gnomeIndex,x,y,w,h}, ...]
//   org.eyeswitch.Focus.FocusMonitor(i) -> "ok" | "no window" | "error: ..."
// Monitors are numbered left-to-right (then top-to-bottom), 0-based, to match
// the numbering used by the Python app.

import Gio from 'gi://Gio';
import Meta from 'gi://Meta';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';

const IFACE = `
<node>
  <interface name="org.eyeswitch.Focus">
    <method name="ListMonitors">
      <arg type="s" direction="out" name="json"/>
    </method>
    <method name="FocusMonitor">
      <arg type="i" direction="in" name="index"/>
      <arg type="s" direction="out" name="result"/>
    </method>
  </interface>
</node>`;

export default class EyeSwitchExtension extends Extension {
    enable() {
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE, this);
        this._dbus.export(Gio.DBus.session, '/org/eyeswitch/Focus');
    }

    disable() {
        if (this._dbus) {
            this._dbus.unexport();
            this._dbus = null;
        }
    }

    _sortedMonitors() {
        const mons = Main.layoutManager.monitors.map(m => ({
            gnomeIndex: m.index,
            x: m.x,
            y: m.y,
            w: m.width,
            h: m.height,
        }));
        mons.sort((a, b) => a.x - b.x || a.y - b.y);
        return mons;
    }

    ListMonitors() {
        return JSON.stringify(this._sortedMonitors());
    }

    FocusMonitor(index) {
        try {
            const mons = this._sortedMonitors();
            if (index < 0 || index >= mons.length)
                return 'error: no such monitor';
            const target = mons[index].gnomeIndex;

            // Windows on the current workspace, most recently used first.
            const workspace = global.workspace_manager.get_active_workspace();
            const windows = global.display.get_tab_list(Meta.TabList.NORMAL, workspace);
            const win = windows.find(w => w.get_monitor() === target && !w.minimized);
            if (!win)
                return 'no window';

            if (global.display.focus_window !== win)
                Main.activateWindow(win);
            return 'ok';
        } catch (e) {
            return `error: ${e.message}`;
        }
    }
}
EYESWITCH_JS_EOF
        if command -v gnome-shell >/dev/null 2>&1; then
            echo "  $(gnome-shell --version)"
        fi
        gnome-extensions enable "$EXT_UUID" >/dev/null 2>&1 || true
        if gdbus call --session --dest org.gnome.Shell --object-path /org/eyeswitch/Focus \
               --method org.eyeswitch.Focus.ListMonitors >/dev/null 2>&1; then
            echo "  Extension is running."
        else
            echo "  Extension installed but not running yet. On Wayland you must log out"
            echo "  and back in once, then run:  gnome-extensions enable $EXT_UUID"
            echo "  (If you re-ran setup to update it, also log out/in to load the new code.)"
        fi
        ;;
    *)
        echo "Note: focus switching currently supports GNOME only; detection still works."
        ;;
esac

echo
echo "Done. Start the app with:  ./run.sh"
