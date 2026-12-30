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
| CatEye export (yours) | both stages; part held out for testing | yours |

No images are stored in this repository. Because of the non-commercial licences above, treat
the shipped weights as fine for personal use, but retrain without iNaturalist NC photos before
selling anything.

The scripts that downloaded and hand-sorted these photos are not included: they depend on
one-off manual picks. The input formats are described at the top of `train_detector.py` and
`train_prey.py`.

## Adding your own camera's images (the most valuable thing you can do)

1. Collect frames from the installed camera, prey and no prey, from **every cat that uses the
   flap in both states**. If one cat only ever appears with prey, the network can cheat.
2. For stage 2, cut each frame to a 256x256 crop covering 2.6 head-widths, centred 0.3
   head-widths below the head centre, named `flap<id>__x0_y0_x1_y1.jpg` (head box in crop
   pixels), into `clean/` or `prey/`. Files starting with `flap` are oversampled.
3. Keep whole visits (video clips) together when you split train and test. Neighbouring frames
   in both halves make the score look better than it is.
