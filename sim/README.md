# Cat flap simulator

A test rig, not training data. Simulated cats walk up to the flap, a simulated DFRobot ESP32-S3 AI Camera (OV3660, 160 degree
lens, infrared lamp) films them, and the shipped models judge the pictures through the firmware's own C++ code.

**The question:** does the board spot prey, or clear a clean cat, before the cat is at the flap?
**Not the question:** how accurate it is on real cats. Only real pictures can tell that; see the results in the main README.

| File | What |
|---|---|
| `physics.py` | MuJoCo skeleton: joints, masses, foot contact, motors; limp prey hanging from the jaws |
| `cat.py` | skin, fur (each hair a damped spring), face, eyes, coats; 24 cats |
| `prey.py` | mouse, vole, shrew, rats, birds, frog, lizard; harmless toy, leaf, twig, collar tag |
| `scene.py` | surroundings, lamp, lens, exposure and sensor noise |
| `director.py` | how each cat approaches, filming, the board's timing, counting, clips |

## Run

```bash
pip install mujoco bpy opencv-python-headless scipy scikit-image
export TFLM_DIR=/path/to/esp-tflite-micro PREY_HOST=/path/to/build-host SIM_CACHE=/tmp/simcache
python sim/director.py film   --out /tmp/film --shard 0/3      # also 1/3 and 2/3, in parallel
python sim/director.py report --out /tmp/film
python sim/director.py clips  --out /tmp/film --only v06p,v06c
python sim/director.py swap   --out /tmp/swap                 # same cats in other coats; then swap-report
```

`PREY_HOST` is the host build from the main README. Each cat is filmed twice in the same place with the same walk and the same
camera luck: with prey (`p`) and without (`c`).

## Timing

The film runs at 5 pictures a second. The board sees only the ones it would have time for, and every possible moment for the
first picture is played. All speeds are **estimates**. `report` still uses the first, slower guess for the "estimated board"; the table below uses fixed steps. *At the flap* means the nose is within 35 cm; *going in* is the end of the pause
in front of the flap, or the nose at the flap for a cat that never stops.

## Real physics and approximation

* Real: legs carry the weight through foot contact, joints have limits and motors, prey swings on joints, hairs lag and droop.
* Approximate: a small balance force steadies the cat; no contact between prey and the cat's chest; hairs do not touch each
  other; no flap door. Lamp strength, exposure and fur reflectance in infrared are fitted to pictures or guessed, not measured
  on this board.

## Result

21 cats, each filmed once with prey and once without, at night or dusk, with the reworked mouths and the models shipped now.
Counts are averages over the possible moments of the first picture. A board speed of 0.4 to 0.7 s is an estimate, not a measurement.

| One picture every | Prey, right at flap / going in | Clean, right at flap / going in | Clean, wrongly "prey" |
|---|---|---|---|
| 0.4 s | 17.5 / 20.0 | 16.5 / 15.5 | 1.0 |
| 0.6 s | 13.3 / 18.0 | 9.7 / 12.7 | 1.0 |
| 0.8 s | 10.0 / 15.0 | 7.5 / 11.5 | 0.5 |
| 1.4 s | 5.9 / 10.3 | 1.1 / 6.0 | 0.1 |

* **Time is the limit.** At 0.8 s, 12.2 of the 14 prey carriers that pause are caught going in, but only 2.8 of the 7 that never
  stop (0.4 s: 14 and 6). Nearly all the rest is "undecided", not wrong.
* **The check network keeps clutter out.** Judged "mouths" that were not on the cat fell from 34 to 6 of about 750.
* **Prey is easier here than in real life.** 86% of judged prey pictures are flagged, against 74% of all real held-out ones. Clean
  mouths score a median -1.7, real ones -2.2.
* **Coat matters about as much as body shape, and both little next to prey** (earlier test, before the mouths were reworked).
* The rework: the lamp cast a one-sided shadow below a muzzle that stuck out too far, so clean cats looked like prey carriers.

Daylight visits are left out: those cats are too dark, faces look unlike real ones, and the results cannot be trusted.
