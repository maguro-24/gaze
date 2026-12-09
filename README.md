# Gaze

Look at a monitor, and your keyboard focus follows. Gaze uses an ordinary webcam to work out which of your two monitors you're looking at, then focuses the window open on that screen so what you type goes there.

No dedicated eye-tracking hardware required.

<!-- TODO: add a screenshot or short GIF here (e.g. docs/demo.gif) -->

## Features

- Gaze detection between two monitors using a regular webcam
- Automatically focuses the window on the monitor you're looking at
- Guided setup window that detects your monitors and walks you through calibration
- Works on Wayland (focus switching is handled by a small GNOME Shell extension)
- Lightweight, with a config file you can edit by hand

## Requirements

- Linux with a Wayland session
- GNOME Shell <!-- TODO: confirm supported versions, see metadata.json -->
- A webcam
- Python 3 <!-- TODO: minimum version -->
- Two monitors

## Installation

```bash
git clone https://github.com/maguro-24/multimonitorfocustracker.git
cd multimonitorfocustracker
./setup.sh
```

You may need to log out and back in the first time so GNOME Shell picks up the extension.

## Usage

Run:

```bash
./run.sh
```
Then follow the calibration steps for each monitor.

Look at the left or right monitor and the window there gets focus.

## Configuration

Settings are stored in `eyeswitch_config.json`. <!-- TODO: document the keys, e.g. monitor layout, calibration values, sensitivity/dwell time -->

Re-run `setup_window.py` any time you move your monitors or webcam.

## How it works

| File | Role |
| --- | --- |
| `gaze_core.py` | Reads webcam frames, finds facial and iris landmarks, and estimates which monitor you're looking at |
| `face_landmarker.task` | MediaPipe face landmark model used by the gaze code |
| `focus_backend.py` | Takes the gaze result and asks the desktop to focus the right window |
| `extension.js`, `metadata.json` | GNOME Shell extension that does the actual window focusing, since Wayland doesn't let regular apps do it |
| `setup_window.py` | First-run setup and calibration UI |
| `setup.sh`, `run.sh` | Install and launch scripts |

More detail is in [`docs/`](docs/).

## Tips for better accuracy

- Put the webcam centered between or above your monitors
- Use even lighting on your face and avoid strong backlight
- Keep your head in roughly the same position you calibrated in
- Recalibrate after moving the webcam or monitors

## Limitations

- Webcam gaze estimation is coarse; it's built for choosing between two screens, not pinpointing a spot on one
- Wayland restricts focus control, so this depends on the GNOME extension
- Currently supports two monitors

## Troubleshooting

- **Nothing switches focus:** make sure the GNOME extension is enabled <!-- TODO: add the enable command / extension UUID -->
- **Wrong monitor chosen:** rerun `setup_window.py` and recalibrate
- **Webcam not found:** check that no other app is using it

## Contributing

Issues and pull requests are welcome.

## License

<!-- TODO: add license -->

