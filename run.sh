#!/usr/bin/env bash
# mac / linux. first run makes a venv next to this script and installs everything
# into it, after that it just starts.
#   ./run.sh                    the app
#   ./run.sh --cli video.mp4    the command line editor (./run.sh --cli --help for options)
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "ffmpeg isn't installed."
    if [ "$(uname)" = "Darwin" ]; then echo "  brew install ffmpeg"; else echo "  sudo apt install ffmpeg   (or your distro's equivalent)"; fi
    exit 1
fi

PY="${PYTHON:-python3}"
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "needs python 3.10 or newer (set PYTHON=/path/to/python3.x to pick one)"
    exit 1
fi

# a venv made without ensurepip (ubuntu minus python3-venv) has no pip, start it over
if [ -x .venv/bin/python ] && ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    rm -rf .venv
fi
if [ ! -x .venv/bin/python ] || [ requirements.txt -nt .venv/.installed ]; then
    echo "setting up (first run downloads a few hundred MB)..."
    if [ ! -x .venv/bin/python ]; then
        if ! "$PY" -m venv .venv >/dev/null 2>&1; then
            rm -rf .venv
            if command -v virtualenv >/dev/null 2>&1; then
                virtualenv -p "$PY" .venv >/dev/null
            else
                ver=$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
                echo "python can't make a venv here. on debian/ubuntu: sudo apt install python${ver}-venv"
                exit 1
            fi
        fi
    fi
    .venv/bin/python -m pip install --upgrade pip >/dev/null
    if [ "$(uname)" = "Linux" ]; then
        # the default linux torch wheel drags in 2+ GB of cuda nobody here needs
        .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    fi
    .venv/bin/python -m pip install -r requirements.txt
    touch .venv/.installed
fi

if [ "${1:-}" = "--cli" ]; then
    shift
    exec .venv/bin/python editor.py "$@"
fi
if [ "$(uname)" = "Linux" ] && ! ldconfig -p 2>/dev/null | grep -q libportaudio; then
    echo "note: calibration needs PortAudio for the mic (sudo apt install libportaudio2)"
fi
exec .venv/bin/python gui.py "$@"
