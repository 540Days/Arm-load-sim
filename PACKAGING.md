# Packaging the app

How to turn this folder into an app that friends can double-click without installing Python.

## Build it

```
./build_app.sh        # macOS or Linux
build_app.bat         # Windows
```

You need Python 3.12. The first build takes about 3 minutes, and later ones are quicker. The zip to share appears in `dist/`, named after the system and chip, for example `ArmLoadSimulator-mac-arm64.zip` (about 180 MB, or 730 MB unzipped).

Last tested: 2026-12-23 on macOS with an Apple chip. The app opened from the bundle with no errors. `build_app.bat` hasn't been run on Windows yet.

## What the script does

1. Makes its own environment in `.venv-build` with Python 3.12, the first time only.
2. Installs the exact versions from `requirements.txt`, plus PyInstaller.
3. Builds the app from `Arm Load Simulator.spec`.
4. Zips it. On macOS it uses `ditto`, because Finder's compress and plain `zip` break the links inside the `.app`.

## Files

| File | What it is |
|---|---|
| `build_app.sh` | Build script for macOS and Linux |
| `build_app.bat` | Build script for Windows |
| `Arm Load Simulator.spec` | PyInstaller settings: what goes into the app |
| `.venv-build/` | Build environment, not in git |
| `build/`, `dist/` | Build output, not in git |

## Why it's set up this way

- **A separate build environment.** The versions in `requirements.txt` need Python 3.12, but `.venv` may hold an older Python with different versions. Building in `.venv-build` means the app always contains the tested versions.
- **The icons and the sample arm are copied in.** `gui/theme.py` finds the icons next to its own file. That still works inside the app, but only because the spec copies `gui/icons` and `assets` in.
- **`collect_all` for pyvista, pyvistaqt and vtkmodules.** These load parts of themselves while running, so PyInstaller can't see them all. Without this the app crashes on start.
- **A folder app, not a single file.** A single-file build would unpack 700 MB every time it starts, which is very slow.
- **pytest and tkinter are left out.** The app doesn't use them.

## Sending it to friends

- **macOS:** send the zip. The first time, they right-click the app and choose **Open**, because it isn't signed. If macOS says the app is damaged, they run `xattr -cr "Arm Load Simulator.app"` in Terminal.
- **Windows:** send the zip. They unzip it and run `Arm Load Simulator.exe` inside the folder. If a blue SmartScreen box appears, they click **More info**, then **Run anyway**.

The first start is slow, because macOS checks the files and Matplotlib builds its font cache. Later starts are quicker.

## Limits

- **One build per system and chip.** A Mac build runs only on Macs with the same kind of chip (Apple or Intel). The Windows version has to be built on Windows, and the Linux version on Linux.
- **Not signed.** That's why friends see the warnings above.
- **Default icon.** The app has no icon of its own yet.

## If something goes wrong

- **The app closes straight away.** Run it from Terminal to see the error:
  `"dist/Arm Load Simulator.app/Contents/MacOS/Arm Load Simulator"`
  If it says `No module named ...`, add that name to `hiddenimports` in the spec and build again.
- **Icons are missing.** Check that the `datas` line in the spec still lists `gui/icons`.
- **You added a new folder of files the app reads.** Add it to `datas` in the spec.
- **You changed `requirements.txt`.** Just build again. The script installs the new versions.
- **These build warnings are harmless:** `Library user32 / ole32 / shell32 / libGL / libEGL not found` (Windows- and Linux-only), `trame_pyvista` (an optional web view), `conda-meta does not exist` (when Python 3.12 comes from Miniforge), and a `SyntaxWarning` from `vtkmodules/web/testing.py`.

## Possible next steps

- **Build every version from one place.** A GitHub Actions workflow can build Mac, Windows and Linux apps on every push. It's about 30 lines and needs the repo on GitHub.
- **Remove the warnings.** Signing needs an Apple Developer account ($99 a year) on macOS and a code-signing certificate on Windows.
- **Add an icon.** Make an `.icns` file for macOS and an `.ico` for Windows, and set `icon=` in the spec's `EXE` and `BUNDLE` sections.
- **Proper installers** (`.dmg` or `.msi`) instead of zips: look at BeeWare Briefcase.
