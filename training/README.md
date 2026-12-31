# Training

```
photos ──> train_detector.py ──> detector.tflite   (stage 1: where is the cat / its head)
the same crops + places that fooled stage 1 ──> train_check.py ──> check.tflite   (is it really a cat's head?)
mouth crops + prey cut-outs ──> train_prey.py ──> prey.tflite   (stage 2: something in the mouth?)
manifest.json ──> evaluate.py   (full frames through the firmware's own C++ code)
```

Python 3.12: `pip install tensorflow-cpu==2.19.0 "numpy<2.2" opencv-python-headless`.
Build the host library first (see `host/CMakeLists.txt`) and set
`PREY_LIB=/path/to/build-host/libprey.so`; preprocessing is shared with the board that way.

## Where the shipped models' data came from

| Source | Used for | Licence |
|---|---|---|
| Open Images V7: cat photos with human-drawn boxes, 6,000 cat-free scenes, prey instance masks | both stages | images CC BY 2.0, annotations CC BY 4.0 |
| Oxford-IIIT Pet: human-drawn cat/dog head boxes | teacher that labelled the other heads; stage 1 | CC BY-SA 4.0 |
| iNaturalist Open Data: outdoor domestic cats | both stages | mixed, **many CC BY-NC** |
| [Wellington Camera Traps](https://lila.science/datasets/wellingtoncameratraps) and NZ Trail Cameras (LILA BC): 2,049 cat faces, many under infra-red, and 2,844 cat-free scenes | stage 1; also tried for stage 2 | check each set's page on lila.science |
| [Cat with prey detection](https://universe.roboflow.com/tristins-workspace/cat-with-prey-detection-f6f5c), [cat prey](https://universe.roboflow.com/tristins-workspace/cat-prey-b5tm2-1y5bd) and [cat with prey](https://universe.roboflow.com/tristins-workspace/cat-with-prey-te94g) (Roboflow exports): garden night cameras and mixed photos | both stages; whole visits held out for tuning and testing. The CatCam pictures are test only | CC BY 4.0 |
| Open Images V7 again: 6,153 photos of plants, rocks, bags, shoes, ornaments, people and animals without a cat (70% training, 10% tuning, 20% testing) | stage 1 and check | as above |
| CatEye export (yours) | both stages; part held out for testing | yours |

No images are stored in this repository. Because of the non-commercial licences above, treat
the shipped weights as fine for personal use, but retrain without iNaturalist NC photos before
selling anything.

The scripts that downloaded and hand-sorted these photos are not included: they depend on
one-off manual picks. The input formats are described at the top of `train_detector.py` and
`train_prey.py`.

## What was tried against false cats

Tuning pictures: share of clutter photos with a false head by day / lamp-lit, and cats seen in 250 varied photos.

| Tried | Clutter | Cats |
|---|---|---|
| Stage 1 before | 9% / 14% | 237 |
| Retrained with clutter, backlit cats and a lamp look | 10% / 7% | 229 |
| Small extra output on the mouth network | removed about half only when it also dropped 2% of cats | |
| Separate check network on the stage 1 before | 2% / 2% | 234 |
| **Retrained stage 1 set more sensitive (0.2) + check (-1), shipped** | 4% / 3% | 241 |

`check_threshold` in `pipeline.h` moves the balance: 0 gives 2% / 2% and 235 cats.

## What was tried for the mouth question

The shipped `prey.tflite` was fine-tuned in rounds on photos, composites and the garden night cameras, always drawing
whole visits equally often, and garden pictures equally often with and without prey, so that the place says nothing.
It has the plain network, without the prey map that `train_prey.py` now builds.

| Tried | Result on the tuning pictures |
|---|---|
| Judging the crop and its mirror image, then averaging | clearly better, shipped |
| Skipping the mirror image when the first look gives > 1.5 or < -2.5 | no verdict changed on 520 tuning and 347 test pictures; saves 34% and 48% of second looks; shipped |
| Looking near the last head first (up to 2 pictures) | simulated walks: no head lost, 2.2 -> 1.6 detector runs per found head; the few verdict changes were close calls, both ways; shipped |
| Also predicting *where* the prey is (now in `train_prey.py`), transplanting real prey onto other cats, replacing the background | no better than the shipped model, not used |
| Averaging the weights of several versions | no better, not used |
| Training longer | levelled off |
| 498 more prey cut-outs, barely lit and backlit cats, corrected labels (4 "prey" photos were a rope, paper, a bag and a mask); one version also with straws, twigs and leaves as "not prey"; the average of both with the shipped one | tuning: prey 79 -> 84 of 102 at equal false alarms, pasted straw or leaf called prey 42% -> 36%. **Final test: no gain** (head-on prey pictures 116 -> 120 of 156, but clean ones wrongly flagged 9 -> 13 of 128, clean visits 3 -> 6 of 91). Not shipped |

## Adding your own camera's images (the most valuable thing you can do)

1. Collect frames from the installed camera, prey and no prey, from **every cat that uses the
   flap in both states**. If one cat only ever appears with prey, the network can cheat.
2. For stage 2, cut each frame to a 256x256 crop covering 2.6 head-widths, centred 0.3
   head-widths below the head centre, named `flap<visit>-<n>__x0_y0_x1_y1.jpg` (head box in crop
   pixels), into `clean/` or `prey/`. Visits are drawn equally often; `--p_flap` sets the share of `flap` pictures.
3. Keep whole visits (video clips) together when you split train and test. Neighbouring frames
   in both halves make the score look better than it is.

### Anything carried counts

Straw, twigs, leaves, cloth or toys in the mouth are meant to be flagged like prey: nobody wants them indoors. The shipped
network was not trained for that. It flags 39% of straws, twigs and leaves pasted onto 300 upright cats (tuning pictures).

`train_prey.py --p_carried` trains for it. First try, also without the 12,490 clean photos of cats lying down or held, and with fewer
turned heads: better on the tuning pictures (at 5% false alarms: garden prey 76% -> 83%, other cats 75% -> 86%, straw 34% -> 47%), but
**not in the final test** (head-on, threshold 0.25): prey pictures 116 -> 120 of 156, prey visits 36 -> 33 of 39 (CatCam 13 -> 10 of 16),
clean pictures wrongly flagged 9 -> 13 of 128. Not shipped. Most CatCam misses are plainly visible mice on a cat whose head is partly turned.
The test pictures have now been used for several comparisons, so small differences there mean little.
