"""Check stage: is the thing the finder found really a cat's head?  Same 128x128 crop as the prey stage, int8.

Cats:     ROOT/clean/*.jpg, ROOT/prey/*.jpg, ROOT/cut/*.png as for train_prey.py (prey must not make a cat look less like one),
          plus --more_cats crops.npy
Not cats: crops.npy [N,256,256] u8, framed the same way around places where the finder fired without a cat.
"""
import argparse, glob, os, time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import train_prey as T
from common import export_int8, load_mobilenet, stretch


def build(weights, alpha=.25):
    import tensorflow as tf
    L = tf.keras.layers
    b = load_mobilenet(alpha, (128, 128), weights)
    x = L.Dropout(.2)(L.GlobalAveragePooling2D()(b.output))
    return tf.keras.Model(b.input, L.Dense(1, name="cat")(x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("neg"); ap.add_argument("out"); ap.add_argument("--more_cats"); ap.add_argument("--weights", default=".")
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--per_epoch", type=int, default=32000); ap.add_argument("--alpha", type=float, default=.25)
    a = ap.parse_args()
    import tensorflow as tf
    rd = lambda n: set(open(f"{a.root}/{n}").read().split("\n"))
    held = rd("val_clean.txt") | rd("val_prey.txt"); ls = lambda d: [f for f in sorted(glob.glob(f"{a.root}/{d}/*.jpg")) if os.path.basename(f) not in held]
    C, P = ls("clean"), ls("prey"); cuts = [cv2.imread(f, -1) for f in sorted(glob.glob(a.root + "/cut/*.png"))]
    N = np.load(a.neg, mmap_mode="r"); B = np.load(a.more_cats, mmap_mode="r") if a.more_cats else []
    print("cats", len(C), "with prey", len(P), "more", len(B), "not cats", len(N), flush=True)
    grey3 = lambda g: np.repeat(g[..., None], 3, 2)

    def one(seed):
        r = np.random.default_rng(seed); u = r.random()
        if u < .5: return T.view(grey3(N[r.integers(len(N))]), None, r), 0.
        if u < .58 and len(B): return T.view(grey3(B[r.integers(len(B))]), None, r), 1.
        if u < .64: f = P[r.integers(len(P))]; return T.view(cv2.imread(f), T.head_of(f), r), 1.
        f = C[r.integers(len(C))]; im, h = cv2.imread(f), T.head_of(f)
        if u < .8: return T.view(T.synth(im, h, cuts, r, True), None, r), 1.
        return T.view(im, h, r), 1.
    m = build(a.weights, a.alpha); print("params", m.count_params()); bs, steps = 64, a.per_epoch // 64; rng = np.random.default_rng(0); pool = ThreadPoolExecutor(3)
    lr = tf.keras.optimizers.schedules.CosineDecay(1e-4, int(a.epochs * steps * .95), warmup_target=1.5e-3, warmup_steps=int(a.epochs * steps * .05), alpha=.01)
    opt = tf.keras.optimizers.AdamW(lr, weight_decay=1e-4); ema = [tf.Variable(w) for w in m.weights]

    @tf.function
    def step(x, y):
        with tf.GradientTape() as t:
            p = m(tf.cast(x[..., None], tf.float32) / 127.5 - 1, training=True)[:, 0]
            l = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(y * .96 + .02, p))
        opt.apply_gradients(zip(t.gradient(l, m.trainable_variables), m.trainable_variables))
        k = tf.minimum(.998, (1. + tf.cast(opt.iterations, tf.float32)) / (10. + tf.cast(opt.iterations, tf.float32)))
        for v, w in zip(ema, m.weights): v.assign(k * v + (1 - k) * tf.cast(w, v.dtype))
        return l
    t0 = time.time(); nxt = None
    load = lambda s: (lambda r: (np.stack([x for x, _ in r]), np.array([y for _, y in r], np.float32)))([one(q) for q in s])
    for ep in range(a.epochs):
        L, jobs = [], []; seeds = rng.integers(0, 2 ** 31, (steps, bs))
        for i in range(steps):
            while len(jobs) < 6 and i + len(jobs) < steps: jobs.append(pool.submit(load, seeds[i + len(jobs)]))
            L.append(float(step(*jobs.pop(0).result())))
        print(ep, "loss %.3f" % np.mean(L[-200:]), f"{time.time() - t0:.0f}s", flush=True)
        bak = m.get_weights(); m.set_weights([v.numpy() for v in ema]); m.save(a.out + ".keras"); m.set_weights(bak)
    m.set_weights([v.numpy() for v in ema])
    export_int8(m, [one(int(s))[0] for s in rng.integers(0, 2 ** 31, 300)], a.out + ".tflite")
