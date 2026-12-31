# Training

```
photos ──> train_detector.py ──> detector.tflite   (stage 1: where is the cat / its head)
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
| CatEye export (yours) | both stages; part held out for testing | yours |

No images are stored in this repository. Because of the non-commercial licences above, treat
the shipped weights as fine for personal use, but retrain without iNaturalist NC photos before
selling anything.

The scripts that downloaded and hand-sorted these photos are not included: they depend on
one-off manual picks. The input formats are described at the top of `train_detector.py` and
`train_prey.py`.

## What was tried for the mouth question

The shipped `prey.tflite` was not trained on the trail-camera cats. Two later versions that were (plus re-lit
night photos and side-on prey), and a blend of them, caught fewer real prey pictures in validation, so they were not used. A linear
classifier on CLIP ViT-B/32 features did no better either. More real prey pictures are what is missing.

## Adding your own camera's images (the most valuable thing you can do)

1. Collect frames from the installed camera, prey and no prey, from **every cat that uses the
   flap in both states**. If one cat only ever appears with prey, the network can cheat.
2. For stage 2, cut each frame to a 256x256 crop covering 2.6 head-widths, centred 0.3
   head-widths below the head centre, named `flap<id>__x0_y0_x1_y1.jpg` (head box in crop
   pixels), into `clean/` or `prey/`. Files starting with `flap` are oversampled.
3. Keep whole visits (video clips) together when you split train and test. Neighbouring frames
   in both halves make the score look better than it is.
