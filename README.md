# preyDetector

Detects a cat at a cat flap, and whether it is carrying something in its mouth. Runs
entirely on an **ESP32-S3** with a camera. No cloud, no Wi-Fi needed.

```
camera 1600x1200 or 1024x768 grey
   │
   ├─ stage 1  "where is the cat's head?"     192x144, int8, 369 KB
   │      └─ look again, zoomed, at up to 3 likely places in the full-resolution frame
   ├─ stage 2  "something in the mouth?"      128x128 crop below the head and its mirror image, int8, 955 KB
   └─ decision over several frames ──> NO_CAT / CAT_UNDECIDED / CAT_CLEAR / CAT_WITH_PREY ──> lock pin
```

* Why it is built this way, and which visual cues matter: [docs/visual-cues.md](docs/visual-cues.md)
* How the models were trained and how to add your own images: [training/README.md](training/README.md)

## Results

**Tested on a PC and in Espressif's ESP32-S3 emulator, not yet on a physical board.**

Pictures kept out of training, scored with the int8 models, the firmware's own code and its default
settings at 1600x1200. Head-on cats only, because that is how a cat enters a flap. A *visit* is one clip, or one
photo where there is no clip; its pictures are averaged, much like the firmware does.

| Pictures | Is it a cat? | Prey pictures flagged | Prey visits flagged | Clean pictures passed | Clean pictures wrongly flagged |
|---|---|---|---|---|---|
| **CatCam: a home and cats never trained on** | 60 of 66 | 17 of 26 (65%) | 12 of 16 (75%) | 37 of 40 (92%) | 0 |
| Garden Camera1, night | 22 of 23 | 22 of 23 | 5 of 5 | none | none |
| Garden Camera2, night | 94 of 122 | 65 of 94 (69%) | 5 of 5 | 18 of 28 (64%) | 5 |
| Trail cameras at 11 unseen places | 38 of 48 (79%) | none | none | 35 of 48 (73%) | 3 |
| 25 varied photos | 25 of 25 | 12 of 13 | 12 of 13 | 12 of 12 | 0 |
| **Together** | **239 of 284 (84%)** | **116 of 156 (74%)** | **34 of 39 (87%)** | **102 of 128 (80%)** | **8 of 128 (6%)** |

* **The target of 85% in every group is not met.** The row that says most about *your* cat is CatCam: about two in
  three prey pictures, three in four prey visits. With 16 visits, the true figure could be anywhere from about 50% to 90%.
* The garden rows are other visits to a garden (and probably the same cats) that is also in the training data, so they flatter the model.
* Clean cats neither passed nor flagged could not be judged: head not found, or too small.
* Side-on cats: 108 of 130 seen, prey flagged in 27 of 50 pictures, 2 of 80 clean pictures wrongly flagged.
* Without any cat in view, 5 of 150 pictures gave a false cat (3%).
* The test pictures were also looked at while comparing versions. Models and thresholds were chosen on separate pictures.
* A few supplied labels were corrected where neighbouring frames of the same clip plainly show prey.
* The frame-by-frame decision logic was not run on real video.
* In the emulator, 8 of 8 pictures gave the same decision as on the PC; the largest mouth score difference was 0.02.
* The live camera, the PIR input and Espressif's S3 vector kernels are untested: the emulator has none of them.
* Speed is **not measured on a board**. From Espressif's published figures for similar networks I expect very roughly
  0.3 to 0.7 s per picture. The self-test below prints the real figure (for unrelated pictures, so without the
  head-following shortcut).
  What keeps it quick: the networks use both cores and read their weights from PSRAM, a head that was just found is
  looked for near its last place first, and the mirrored second look is skipped when the first is clear-cut.
  The log says `networks run on both cores` at start-up; if it says one core, something is wrong with the build.

What limits the mouth question is the **variety of cats and homes seen carrying prey**. Training longer, and a second
model that also had to locate the prey, did no better.

## Hardware

* ESP32-S3 with **8 MB PSRAM and 8 MB flash** (N8R8 or N16R8) and an OV2640/OV3660/OV5640 camera.
  Default: **DFRobot ESP32-S3 AI Camera** (DFR1154: OV3660, infra-red LEDs on GPIO 47).
  Other ready pin maps: ESP32-S3-EYE, Freenove ESP32-S3-WROOM CAM, Seeed XIAO ESP32S3 Sense. Others:
  edit `firmware/main/camera_pins.h`.
* At night: 850 or 940 nm IR LEDs **and a camera without an IR-cut filter** ("NoIR" / "night
  vision" version). A normal camera cannot see IR light.
* Mount the camera facing the approaching cat, so that the area **below the chin** is visible. Slightly
  below head height, looking level or up, works best.
* The mouth is judged once the head is about 28 px wide or more. The DFRobot lens is very wide (160 degrees), so expect
  that from roughly 2 m inwards at 1600x1200, and 1.5 m at 1024x768 (calculated, not measured).
* PIR sensor (optional): connect its output to a free GPIO and set that GPIO in menuconfig. The board then looks, and
  lights the infra-red LEDs, only for 20 s after each trigger.

## Build and flash

Needs [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/) 5.1 or newer (built with 5.4.1).

```bash
cd firmware
idf.py set-target esp32s3
idf.py menuconfig      # "Prey detector": board, lock pin, sensitivity
idf.py flash monitor
```

Log format (the numbers are only an illustration):

```
I (5120) prey: body 0.71 head 0.83 prey_logit 1.94 mean 1.61 | 330+380 ms
W (5120) prey: >>> CAT_WITH_PREY
```

### Settings worth knowing (`idf.py menuconfig` → Prey detector)

| Setting | Default | Meaning |
|---|---|---|
| Lock output GPIO | none | Drives a relay or servo driver |
| Keep locked until clear | off | Off: a missed mouse gets in, but the cat is never wrongly shut out. On: stricter |
| Prey threshold | -20 (logit -0.2) | Lower is more sensitive. Tune on your own log output |
| Camera resolution | 1600x1200 on DFRobot, else 1024x768 | Lower it if pictures are broken or slow |
| PIR GPIO | none | Only look after motion |
| Hold seconds | 60 | How long a prey verdict sticks |

**Only ever lock the way in.** Wire it so the cat can always leave, and so that a crashed or
unpowered board leaves the flap usable.

## Self-tests

PC tests of the decision logic and image code:

```bash
git clone --depth 1 https://github.com/espressif/esp-tflite-micro
cmake -S host -B build-host -DTFLM_DIR=$PWD/esp-tflite-micro && cmake --build build-host -j && ./build-host/core_test
```

On the board without a camera: enable "Self-test" in menuconfig, then flash up to 6 pictures
with `host/make_frames.py` (instructions inside). It prints scores and real timings per picture.
