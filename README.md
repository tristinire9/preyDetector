# preyDetector

Detects a cat at a cat flap, and whether it is carrying something in its mouth. Runs
entirely on an **ESP32-S3** with a camera. No cloud, no Wi-Fi needed.

```
camera 640x480 grey
   │
   ├─ stage 1  "where is the cat's head?"     192x144, int8, 369 KB
   │      └─ possible but small head? look again, zoomed, in the full-resolution frame
   ├─ stage 2  "something in the mouth?"      128x128 crop below the head, int8, 955 KB
   └─ decision over several frames ──> NO_CAT / CAT_UNDECIDED / CAT_CLEAR / CAT_WITH_PREY ──> lock pin
```

* Why it is built this way, and which visual cues matter: [docs/visual-cues.md](docs/visual-cues.md)
* How the models were trained and how to add your own images: [training/README.md](training/README.md)

## Results

**Tested on a PC and in Espressif's ESP32-S3 emulator, not yet on a physical board.** The test
sets are small, so read these as a first indication and not as a guarantee.

Single pictures, through the int8 models and the firmware's own code at the default threshold:

| Pictures not used for training | With prey: flagged | Clean: passed | Mouth not judged |
|---|---|---|---|
| 29 varied cats (photos) | **15 of 15** | 10 of 14 | 2 clean |
| Flap camera "Camera1" | 4 of 7 | 1 of 4 | 3 clean |
| Flap camera "CatCam" (camera never trained on) | 3 of 7 | 1 of 2 | 4 prey, 1 clean |

* "Not judged" means that the head was not found, or was too small. On a real visit the cat walks closer,
  and the next frames get another chance.
* So the varied photos work well, and **night-time flap pictures are clearly weaker: 7 of 14 prey
  pictures flagged**. The images from *your* camera are what will improve this most.
* The Camera1 test clips are separate from its training clips, but show the same cats and garden.
* These sets were also looked at while comparing model versions. The threshold was chosen on
  separate validation pictures: 10 of 11 real prey caught, 8% of 1,640 clean cats flagged.
* About 4% of validation photos without any cat produced a false cat head.
* The emulator ran the complete firmware on 10 frames and gave the same answers as the PC (largest
  score difference 0.04). It ran Espressif's plain C kernels; their S3 vector kernels, which the
  normal build uses, contain instructions that the emulator lacks.
* The live camera path is untested: the emulator has no camera, so the frames came from flash.
* Speed is **not measured**. My estimate is 0.2 to 0.4 s to find the head plus 0.4 s to judge the mouth,
  so roughly one or two frames per second. The self-test below prints the real figure.

## Hardware

* ESP32-S3 with **8 MB PSRAM and 8 MB flash** (N8R8 or N16R8) and an OV2640/OV3660/OV5640 camera.
  Ready pin maps: ESP32-S3-EYE, Freenove ESP32-S3-WROOM CAM, Seeed XIAO ESP32S3 Sense. Others:
  edit `firmware/main/camera_pins.h`.
* At night: 850 or 940 nm IR LEDs **and a camera without an IR-cut filter** ("NoIR" / "night
  vision" version). A normal camera cannot see IR light.
* Mount the camera so that the cat walks towards it with its face at least 40 px wide
  (about 1/16 of the picture) for a second or more, and so that the area **below the chin** is visible.
  Slightly below head height, looking level or up, works best.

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
| Hold seconds | 60 | How long a prey verdict sticks |

**Only ever lock the way in.** Wire it so the cat can always leave, and so that a crashed or
unpowered board leaves the flap usable.

## Self-tests

PC tests of the decision logic and image code:

```bash
git clone --depth 1 https://github.com/espressif/esp-tflite-micro
cmake -S host -B build-host -DTFLM_DIR=$PWD/esp-tflite-micro && cmake --build build-host -j && ./build-host/core_test
```

On the board without a camera: enable "Self-test" in menuconfig, then flash up to 10 pictures
with `host/make_frames.py` (instructions inside). It prints scores and real timings per picture.
