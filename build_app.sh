#!/usr/bin/env bash
# Build a double-click app that friends can run without Python.
#
# Run with: ./build_app.sh
# The zip to share ends up in dist/.

set -euo pipefail
cd "$(dirname "$0")"

NAME="Arm Load Simulator"

VENV=.venv-build

# Build in its own environment with the exact versions from requirements.txt,
# so the app never picks up whatever happens to be in .venv.
# Those versions need Python 3.12.
if [ ! -x "$VENV/bin/python" ]; then
    command -v python3.12 >/dev/null || { echo "Install Python 3.12 first."; exit 1; }
    echo "Making a build environment with Python 3.12..."
    python3.12 -m venv "$VENV"
fi

echo "Installing packages..."
"$VENV"/bin/python -m pip install --quiet --upgrade pip
"$VENV"/bin/python -m pip install --quiet -r requirements.txt pyinstaller

echo "Building the app (takes a few minutes)..."
"$VENV"/bin/pyinstaller --noconfirm --clean --log-level WARN "$NAME.spec"

# Name the zip after the system and chip, because the app only runs on the same kind.
case "$(uname -s)" in
    Darwin) OS=mac ;;
    Linux)  OS=linux ;;
    *)      OS=$(uname -s) ;;
esac
ZIP="dist/ArmLoadSimulator-$OS-$(uname -m).zip"
rm -f "$ZIP"

if [ "$OS" = mac ]; then
    # ditto keeps the symlinks inside the .app, which plain zip breaks.
    ditto -c -k --keepParent "dist/$NAME.app" "$ZIP"
else
    (cd dist && zip -qr "../$ZIP" "$NAME")
fi

echo
echo "Done. Share this file: $ZIP ($(du -h "$ZIP" | cut -f1))"
