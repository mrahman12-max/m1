# Timer

A clean, no-dependency-required Windows desktop timer. Countdown and stopwatch
modes, keyboard shortcuts, audible alarm on finish.

## Running from source

```bash
python timer.py
```

Requires Python 3.10+ with tkinter (included in the standard Python.org Windows
installer).

## Building `Timer.exe`

### Option A — automatic (recommended)

Every push to this branch triggers the **Build Windows Executable** GitHub
Actions workflow. When it finishes:

1. Open the workflow run on GitHub.
2. Scroll to **Artifacts**.
3. Download **Timer-Windows** — it contains `Timer.exe`.

### Option B — build locally on Windows

```cmd
build.bat
```

The executable is written to `dist\Timer.exe`. Double-click to run.

## Usage

| Action          | Mouse                  | Keyboard       |
|-----------------|------------------------|----------------|
| Start / Pause   | Start button           | Space          |
| Reset           | Reset button           | R              |
| Apply duration  | Apply button           | Enter in field |

Duration accepts `SS`, `MM:SS`, or `HH:MM:SS`.

## Development

```bash
pip install -r requirements-dev.txt
pytest -v
```

The timer logic lives in `timer_app/core.py` and is fully decoupled from the
GUI — all 36 unit tests run without tkinter.
