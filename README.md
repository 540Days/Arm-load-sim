# Arm Load Simulator

Checks whether a VEX V5 robot arm can hold a load. It reads the arm's own STL
model, then answers two separate questions at every angle from level to upright:

- **Motor:** can it hold the arm, does it slow down, or does it stall?
- **Metal:** does it stay below the point where it bends for good?

## Install

You need Python 3.12 on macOS 14 or newer, 64-bit Windows, or a recent Linux such as Ubuntu 24.04. Everything else is free and installs with one command. It downloads about 300 MB and takes about 1 GB of disk space.

macOS and Linux:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tested on macOS 27 with an Apple chip. The same packages exist for Windows and Linux, but the app hasn't been run there.

## Run

```
python app.py
```

The first start after installing is slow, because macOS checks the new files. After that the window opens in a few seconds.

## Use

1. **Motor.** Pick 11 W with a 100, 200 or 600 rpm cartridge, or the 5.5 W motor.
2. **Import arm.** Choose an STL. The app shows the size, the units it assumed and the metal's thickness, so check those first. The longest side is taken as the arm's length.
3. **Mechanical Reference Points.** Choose the plane the arm swings in, then set the pivot and the payload. You can also drag the orange sphere. At least one of the two must be on the metal, within 1 mm, or Run refuses. The payload starts on the metal at the tip.
4. **Inputs + run.** Choose the material and the load, then press Run.
5. **Results tab.** Read the two verdicts, then move the slider to follow one angle through the chart and the table.
6. **Report.** Save the same results as a Markdown file.

In the 3D view, right-drag orbits, middle-drag pans and the wheel zooms. From the keyboard, the arrow keys turn the view and plus and minus zoom.

After a run, a new motor updates the results at once, and so does letting go of the payload. Any other change marks them out of date until you press Run.

## What the results mean

| Result | Meaning |
|---|---|
| Pass | The motor is at or below VEX's slow-down point and the metal is below its yield point |
| Warning | The motor still holds, but it is past its slow-down point and turns slower |
| Stall | The arm needs as much torque as the motor's limit, or more |
| Limit | The exact angle where the motor reaches its limit |
| Fail | The metal passes its yield point and bends for good |

A row can show Stall and Fail together.

## How it works

- **Torque:** each weight times its level distance from the pivot line. The whole arm's weight counts, at its centre of mass.
- **Metal thickness and strength:** measured by slicing the model every 0.5 mm, holes included. Every slice is checked with the bending at that slice.
- **Yield strength:** 193 MPa for VEX's alloy is a typical figure. The guaranteed minimum is 159 MPa, which makes every safety factor 18% lower.
- **Beam model:** PyNite works out the bending and the sag, once for the level arm and once for the upright arm. Every angle in between is an exact mix of those two.
- **Pivot or payload off the metal:** whatever joins it to the arm counts as stiff and weightless.
- **Motor:** VEX prints 2.1 N·m for the 100 rpm cartridge and 0.5 N·m for the 5.5 W motor. The other two torques, and the points where motors slow down, are read off VEX's graphs. The cartridge's ratio is already inside these figures, so it's never applied again.
- **Down:** one function, `arm_to_room` in `simulation/geometry.py`, decides which way is down for the sums, the 3D view and the report.

## Limits

- It is a simple beam model, not a full 3D stress analysis, and it hasn't been checked against a real arm.
- Twisting, bolts, buckling, sudden knocks and motors overheating aren't included.
- One motor drives one straight arm. There are no joints.
- The model must be in millimetres or metres. One drawn in inches or centimetres is read at the wrong size, so the app points out any arm shorter than 100 mm or longer than 2 m.
- The model should be one solid. If it has gaps, flipped faces or parts that only touch, the app says so and estimates the metal from the arm's width and depth, with a 1.0 mm wall. Separate parts side by side count as firmly joined. A break along the length stops the import.

## Files

| File | Holds |
|---|---|
| `app.py` | Start-up |
| `simulation/geometry.py` | STL import, measuring the metal, swing planes |
| `simulation/engine.py` | Loads, beam model, results and their rules |
| `simulation/motor_specs.py` | Motors and cartridges |
| `simulation/materials.py` | Metals |
| `gui/main_window.py` | Left panel, tabs, and what each control does |
| `gui/viewport.py`, `gui/view_cube.py` | 3D view and the cube in its corner |
| `gui/results_table.py`, `gui/torque_chart.py` | Results tab |
| `gui/theme.py`, `gui/icons/` | Colours and icons |
| `visualisation/force_display.py` | Force arrow and its label |
| `reports/report_generator.py` | Saved report |
| `tests/` | Tests |
| `build_app.sh`, `build_app.bat`, `Arm Load Simulator.spec` | Building the shareable app (see [PACKAGING.md](PACKAGING.md)) |
| `original/` | The code as it was, unchanged |

## Change it

- **Add a motor or cartridge:** one line in `MOTORS`, in `simulation/motor_specs.py`. The menus fill themselves from it.
- **Add a metal:** one entry in `MATERIALS`, in `simulation/materials.py`.
- **Extra gears between the motor and the arm:** `GEAR_RATIO` in `simulation/engine.py`. 3.0 means three times the torque at a third of the speed.
- **Compare every metal on one arm:** `python -m simulation assets/c_channel_arm.stl`

## Test

```
python -m pytest
```

This opens the real window for about a minute. Without a screen, use `python -m pytest -m "not window"`.

## Share it as an app

Friends without Python can use a ready-made app. Build it with one command:

```
./build_app.sh        # macOS or Linux
build_app.bat         # Windows
```

It needs Python 3.12, makes its own build environment in `.venv-build`, and takes a few minutes. The zip to share appears in `dist/`. The first time, friends right-click the app and choose **Open**, because it isn't signed. A Mac build runs only on Macs with the same kind of chip, and the Windows version has to be built on Windows.

More detail, including what to do when a build fails, is in [PACKAGING.md](PACKAGING.md).
