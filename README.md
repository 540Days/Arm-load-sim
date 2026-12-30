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

The window is laid out like a small CAD program: functions along the top, the model tree on the left, the 3D view in the middle, the selected part's properties on the right, and results, the torque chart, the cross-section and a log along the bottom. The panels can be resized by dragging their edges. The strip under the top bar shows the four steps, **01 Import → 02 Configure → 03 Simulate → 04 Results**, how far each has got, and a hint about what to do next. Click a step to go to it.

1. **Import.** File › Import STL. Check the size, units and metal thickness under Assembly or Arm member. The longest side is taken as the arm's length.
2. **Configure.** Select a part in the model tree, in the top bar, or by clicking it in the 3D view, and edit it on the right:
   - **Shoulder pivot:** position, and the plane the arm swings in. **Drive motor:** 11 W with a 100, 200 or 600 rpm cartridge, or the 5.5 W motor.
   - **Payload:** mass and position. You can also drag the orange sphere. At least one of the pivot and the payload must be on the metal, within 1 mm, or Run refuses. Each one's panel says whether it is on the arm. The payload starts on the metal at the tip.
   - **Material:** the arm's material and its properties.
   Values the app estimated or read off a graph say so beside them.
3. **Simulate.** Press Run.
4. **Results.** Read the summary and the two verdicts, then move the arm-angle slider to follow one angle through the chart, the table, the heatmap and the cross-section. Hover over a column heading for what it means. File › Export report saves the same results as Markdown.

Only the arm, the pivot and the payload are drawn, so only they can be picked in the 3D view. The motor and the material are settings of the model, shown in grey in the tree. Hovering over a part lights it up and says what it is.

In the 3D view, right-drag orbits, middle-drag pans and the wheel zooms; on a trackpad, two fingers pan and a pinch zooms. In the panels, two fingers on a trackpad scroll the other way round from the system setting: fingers up moves the content down. **Grid and axes** under the view shows or hides the floor grid and the axis arrows. From the keyboard, the arrow keys turn the view and plus and minus zoom.

After a run, a new motor updates the results at once, and so does letting go of the payload. Any other change marks them out of date until you press Run: the status bar says so, and the heatmap and cross-section are hidden. A run that fails keeps the last good results, marked out of date, and writes the error to the Log tab.

The stress heatmap, and the cross-section, colour the arm from blue (low stress) through green and yellow to red (high stress), in MPa. Stress is shown by its size, so tension and compression look the same. For safety factors the scale turns round: red is a low factor.

## Several members

**Add member** puts another instance of the imported STL beside the far end of the last member, joined to it by a held revolute joint (an elbow, then a wrist). The STL is read once and every member shares it; each member has its own position, rotation, material and visibility (the tick beside it in the model tree). **Add joint** adds a fixed joint between the first and last member. Select a member or joint to edit it on the right, or remove it there. Every position is in the first member's axes, the same ones the pivot and payload use, and the whole assembly swings about the shoulder pivot together.

- **Fixed** joints let nothing move. **Revolute** joints turn about their axis; tick **Held** when a motor or brake stops them, and the results give the torque it must supply. Choose the joint's **Motor** to check that torque against it; with no rating the torque is reported as not checked, never as held. A free revolute joint with nothing else holding it lets the arm fold, so Run refuses it.
- **Adjust angle…** on a held joint's page turns the members beyond it: the slider and number only preview the angle, and **Save angle** keeps it. Cancelling, leaving the joint or pressing Run keeps the saved angle. During a run the joint is locked at its saved angle, so loads can't turn it.
- The payload's position is in the axes of the member that carries it (**Carried by**), so it moves with that member.
- **Assembly** in the tree lists the checks before a run: disconnected members, joints that join nothing, bad material values, a missing or extra ground support, an assembly that can fold, and bad loads. Errors stop Run; warnings, such as a joint off the metal, say what the solver will assume.
- With more than one member, Run solves the whole assembly: each member is a beam like the single arm, and each joint is a real connection in the beam model. The results give each member's stress and safety factor, each joint's torque and force, each motor's verdict, the payload's sag and a balance check. The stress heatmap colours every member from its own result on one shared scale. The torque chart, cross-section and report still cover one-member runs only.

## What the results mean

| Result | Meaning |
|---|---|
| OK | Within the modelled limits: the motor is at or below VEX's slow-down point and the stress is below the yield strength |
| SLOW | The motor still holds, but it is past its slow-down point and turns slower |
| STALL | The required torque reaches or exceeds the motor's stall torque |
| LIMIT | The exact angle where the required torque reaches the stall torque |
| FAIL | The calculated stress reaches or exceeds the material's yield strength |

A row can show STALL and FAIL together.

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
- In an assembly the joints are ideal (no play, friction or bolt slip) and only the shoulder may hold it to the ground. A joint or payload off the metal is joined to it by a stiff, weightless link.
- The model must be in millimetres or metres. One drawn in inches or centimetres is read at the wrong size, so the app points out any arm shorter than 100 mm or longer than 2 m.
- The model should be one solid. If it has gaps, flipped faces or parts that only touch, the app says so and estimates the metal from the arm's width and depth, with a 1.0 mm wall. Separate parts side by side count as firmly joined. A break along the length stops the import.

## Files

| File | Holds |
|---|---|
| `app.py` | Start-up |
| `simulation/geometry.py` | STL import, measuring the metal, swing planes |
| `simulation/engine.py` | Loads, beam model, results and their rules |
| `simulation/assembly.py` | Members, joints and loads of an assembly |
| `simulation/validation.py` | Checks on an assembly before a run |
| `simulation/assembly_solver.py` | Beam model of a whole assembly |
| `simulation/motor_specs.py` | Motors and cartridges |
| `simulation/materials.py` | Metals |
| `gui/main_window.py` | The workspace: panels, properties, and what each control does |
| `gui/workspace.py` | Top bar, workflow steps and model tree |
| `gui/viewport.py`, `gui/view_cube.py` | 3D view and the cube in its corner |
| `gui/results_table.py`, `gui/torque_chart.py` | Results table, summary and torque chart |
| `gui/assembly_results.py` | Results of an assembly run |
| `gui/theme.py`, `gui/icons/` | Colours and icons |
| `visualisation/force_display.py` | Force arrow and its label |
| `visualisation/stress_heatmap.py`, `visualisation/section_view.py` | Stress heatmap and cross-section, and their shared colour scale |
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
