# preyDetector

Detects a cat at a cat flap, and whether it is carrying something in its mouth. Runs
entirely on an **ESP32-S3** with a camera. No cloud, no Wi-Fi needed.

```
camera 1600x1200 or 1024x768 grey
   │
   ├─ stage 1  "where is the cat's head?"     192x144, int8, 369 KB
   │      └─ look again, zoomed, at up to 3 likely places in the full-resolution frame
   ├─ stage 2  "something in the mouth?"      128x128 crop below the head, int8, 955 KB
   └─ decision over several frames ──> NO_CAT / CAT_UNDECIDED / CAT_CLEAR / CAT_WITH_PREY ──> lock pin
```

* Why it is built this way, and which visual cues matter: [docs/visual-cues.md](docs/visual-cues.md)
* How the models were trained and how to add your own images: [training/README.md](training/README.md)

## Results

**Tested on a PC and in Espressif's ESP32-S3 emulator, not yet on a physical board.**

Two questions, asked of single pictures that were kept out of training, using the int8 models, the
firmware's own code and its default settings. Head-on (both eyes visible) and within range:

| Pictures | Is it a cat? | Prey: flagged | Clean: passed | Clean: wrongly flagged |
|---|---|---|---|---|
| 25 varied photos | 25 of 25 | 13 of 13 | 11 of 12 | 1 |
| Flap camera "Camera1" (mostly night) | 7 of 7 | 5 of 6 | 1 of 1 | 0 |
| Flap camera "CatCam" (daylight prey pictures, never trained on) | 7 of 9 | 5 of 7 | 1 of 2 | 0 |
| Trail cameras at 11 unseen places, day and night | 42 of 48 | no prey pictures | 39 of 48 | 3 |
| **Together** | **81 of 89 (91%)** | **23 of 26 (88%)** | **52 of 63 (83%)** | **4 of 63 (6%)** |

The clean cats that were neither passed nor flagged could not be judged (head not found or too small).

* **The prey test is small.** One picture moves a flap camera's score by 14 to 17 points. Similar
  versions with the same mouth model scored between 22 and 25 of 26.
* Not in the table: two pictures of a cat too far away (neither seen), and side-on cats. Side-on: 26 of
  32 seen, prey flagged in 2 of 4 (both birds carried by a side-on cat were missed), 0 of 28 wrongly flagged.
* Without any cat in view, 6 of 152 pictures gave a false cat (4%).
* The test sets were also looked at while comparing versions. Thresholds were chosen on separate pictures.
* Three Camera1 pictures (two of them the too-far ones) were labelled as clean in the supplied data, but neighbouring frames of
  the same clips show prey. They count as prey here.
* The firmware combines several frames per visit, which was not tested on real video.
* In the emulator, 8 of 8 pictures gave the same decision as on the PC. One mouth score differed by 0.74.
* The live camera, the PIR input and Espressif's S3 vector kernels are untested: the emulator has none of them.
* Speed is **not measured**. My estimate is 0.4 s to find a head (up to 0.8 s when unsure) plus 0.4 s to judge the
  mouth, so roughly one frame per second. The self-test below prints the real figure.

What limits the mouth question now is **real pictures of cats carrying prey**: only 25 were available for
training, the rest are composites. A much larger model trained on the same data did no better.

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
| Prey threshold | -50 (logit -0.5) | Lower is more sensitive. Tune on your own log output |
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
