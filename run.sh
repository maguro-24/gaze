#!/usr/bin/env bash
# Launch the Eye Monitor Switcher setup window.
# Run ./setup.sh once first.

cd "$(dirname "$0")" || exit 1

if [ ! -x .venv/bin/python ]; then
    echo "No virtual environment found. Run ./setup.sh first."
    exit 1
fi

if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
    echo "No graphical display found (DISPLAY is not set). Run this from a desktop session."
    exit 1
fi

exec .venv/bin/python setup_window.py
