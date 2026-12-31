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
first picture is played. All speeds are **estimates**: 0.4 s to find a sure head, 0.8 s when it has to look again, 0.4 s per look
at the mouth (two looks with the mirror image). *At the flap* means the nose is within 35 cm; *going in* is the end of the pause
in front of the flap, or the nose at the flap for a cat that never stops.

## Real physics and approximation

* Real: legs carry the weight through foot contact, joints have limits and motors, prey swings on joints, hairs lag and droop.
* Approximate: a small balance force steadies the cat; no contact between prey and the cat's chest; hairs do not touch each
  other; no flap door. Lamp strength, exposure and fur reflectance in infrared are fitted to pictures or guessed, not measured
  on this board.

## Result

> These figures come from **before** two changes: the simulated mouths were reworked (the lamp cast a one-sided shadow below a
> muzzle that stuck out too far), and the firmware got faster. The night and dusk visits are being filmed again. In a test on 32
> clean night pictures, wrong "prey" calls fell from 31% to 9%. The speed estimates above and below are the old, slower ones.

24 cats, each once with prey and once without. Counts are averages over the possible moments of the first picture.

| Picture speed | Prey, right at flap / going in | Clean, right at flap / going in | Clean, wrongly "prey" |
|---|---|---|---|
| every picture (5 a second, upper limit) | 20.0 / 21.0 | 7.0 / 6.0 | 15.0 |
| one in 0.8 s | 11.5 / 15.5 | 3.8 / 3.8 | 8.8 |
| one in 1.2 s | 8.3 / 12.8 | 1.8 / 3.0 | 4.8 |
| one in 1.6 s | 4.9 / 10.0 | 1.0 / 2.0 | 4.2 |
| **estimated board** | **6.8 / 11.2** | **1.0 / 2.5** | **4.8** |
| estimated board, no mirror image | 8.2 / 12.8 | 2.0 / 2.8 | 6.0 |

* **Time is the limit.** The estimated board gets about one readable mouth before the flap and needs two for "prey", three for
  "clear". Of the 7 cats that never stop, it had 0.5 right at the flap; of the 17 that do, 6.2. Most of the rest is "undecided",
  not wrong. Filming a burst first and judging it later was worse.
* **The clean column says little about real cats.** Simulated clean cats score a median -0.5 at the mouth, real held-out ones
  -2.2 (higher = more like prey), mostly because of that shadow. With mouth scores drawn from real pictures and only the timing
  taken from the film, the estimated board has 7.0 to 7.6 prey and 1.1 clean visits right at the flap, and wrongly calls about 1
  clean cat "prey". This check was added after the clean result was seen.
* **Bushes and pots pass as cats.** 8 of 12 scenes without a cat gave at least one false cat. In daylight 56 of 236 judged
  "mouths" were not on the cat, mostly a bush, and that can add up to "clear" for a cat with prey.
* **Coat matters about as much as body shape, and both little next to prey.** In the coat test all 119 judged prey pictures were
  flagged. It is one scene, one exposure and one mouse; two of its five coats came out nearly the same.

Daylight cats are too dark, faces close to the lamp burn out, and only 6 of the 24 cats are filmed by day or at dusk.
