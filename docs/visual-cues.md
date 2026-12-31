# What makes "cat with prey" visible

Notes from the reference photos and from real flap-camera frames, and how each cue
shaped the design.

| Cue | What it looks like | Survives IR / greyscale? | How the design uses it |
|---|---|---|---|
| **Broken chin outline** | A clean cat has a smooth, rounded, roughly symmetric muzzle and chin. Prey breaks that outline below or beside it. | Yes, strongest cue | Crop is centred *below* the head centre so the area under the chin is always included |
| **Hidden mouth line** | The inverted-Y of nose, lip line and chin is covered | Yes, if the head is about 40+ px | Crop is cut from the full-resolution frame, not from the small detector image |
| **Dangling thin parts** | Tail, legs, wing tips: thin lines hanging from the mouth, not radiating like whiskers | Yes | 128 px crop keeps them visible; composites add tails |
| **Sideways bulk** | Birds and lizards stick out wider than the cheeks | Yes | Crop is 1.8 head-widths wide |
| **Texture break** | Feather, scale or short fur against the cat's coat | Partly | Learned |
| **Tone break** | Dark or light patch at the mouth | **Unreliable**: in the same garden, prey is brighter than the cat at night and darker by day | Prey tone is randomised in training so it cannot become the rule |
| **Colour** (blood, brown mouse, blue bird) | Obvious in photos | **No** | Discarded: both networks see greyscale only |
| **Posture** (head low or held high) | Frequent | Yes, but also in clean cats | Not relied on |

## What fools it

The biggest source of false alarms in development was the **collar tag or bell**, which hangs
exactly where prey does; training therefore adds artificial collars to both classes. Also: a
white chin or bib on a dark cat, an open mouth (yawn, meow), a paw or a
leaf in front of the chin, a shadow under the head from an overhead lamp.

## Why flap cameras differ from photos

* Monochrome, lit from beside the lens: flat faces, glowing eyes, burnt-out white fur.
* Low and wide-angle: the cat is small until the last second, then it fills the frame.
* Motion blur and noise at night.
* Same background every time, and usually the same one or two cats. In the supplied export
  the tabby carries nearly all the prey at one camera and the black-and-white cat is nearly
  always clean there. A network trained only on that would learn *tabby = prey*.

The last point is why training uses thousands of different cats, and pastes the same prey
cut-outs both at the mouth (positive) and elsewhere in the picture (negative).
