"""Stage 2: "is there something in this cat's mouth?" 128x128 grey mouth crop -> logit, int8.

Crops are 256x256 BGR covering 2.6 head-widths, centred like the firmware's MouthRegion
(the network sees the middle 1.8 head-widths, so training can jitter). The head box in crop
pixels is encoded in the file name: <id>__x0_y0_x1_y1.jpg

Folders under --root: clean/ (cats, nothing in mouth), prey/ (real prey), and cut/ (RGBA prey
cut-outs). List files val_clean.txt / val_prey.txt name crops held out of training;
facing.json optionally maps file names to -1 / 1 (cat clearly turned left / right);
hard.txt optionally lists clean crops an earlier model mistook for prey.
"""
import argparse, glob, json, os, time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import export_int8, flap_look, load_mobilenet, night, stretch, to_gray

N = 128


def head_of(path):
    return np.array([int(v) for v in os.path.basename(path).rsplit("__", 1)[1][:-4].split("_")], np.float32)


def shade(rgb, a, rng, near=None):
    """Vary the cut-out's tone independently of the cat: under IR prey may be lighter or darker,
    or (near = local fur tone) almost camouflaged."""
    f = rgb.astype(np.float32)
    g = f.mean(2, keepdims=True) if rng.random() < .5 else f
    m = g[a > .5].mean() if (a > .5).any() else 128
    tone = near + rng.normal(0, 18) if near is not None and rng.random() < .35 else rng.normal(95, 55)
    return np.clip((g - m) * rng.uniform(.5, 1.2) + np.clip(tone, 12, 235), 0, 255) * np.ones(3, np.float32)


def paste(img, cut, cx, cy, size, ang, rng, top_fade=0., clip_above=None):
    """Alpha-blend a cut-out with its long side = size px, centred on (cx, cy)."""
    h, w = cut.shape[:2]
    k = size / max(h, w)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k)
    if rng.random() < .5:
        cut = cut[:, ::-1]
    M[0, 1] += rng.uniform(-.25, .25) * k
    M[:, 2] += [cx - w / 2, cy - h / 2]
    H, W = img.shape[:2]
    a = cut[..., 3].astype(np.float32) / 255
    a = cv2.warpAffine(cv2.GaussianBlur(a, (0, 0), rng.uniform(.5, 1.5) / max(k, .3)), M, (W, H))
    q = img[max(0, int(cy - size / 3)):max(1, int(cy + size / 3)), max(0, int(cx - size / 3)):max(1, int(cx + size / 3))]
    c = cv2.warpAffine(shade(cut[..., :3], cut[..., 3] / 255., rng, q.mean() if q.size else None), M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    if clip_above is not None:       # the muzzle and upper lip stay in front of the prey
        yy = np.arange(H, dtype=np.float32)[:, None]
        a = a * np.clip((yy - clip_above) / max(1., top_fade), 0, 1)
    if rng.random() < .5:            # contact shadow
        sh = cv2.GaussianBlur(a, (0, 0), size * .06) * rng.uniform(.1, .5)
        img = img * (1 - sh[..., None])
    a = a[..., None]
    return img * (1 - a) + c * a


def synth(img, hb, cuts, rng, at_mouth, side=0):
    """Prey at the mouth (positive) or the same cut-out elsewhere (hard negative).
    side = -1 / 1: the cat faces left / right, so its muzzle is off-centre."""
    x0, y0, x1, y1 = hb
    s, cx = max(x1 - x0, y1 - y0), (x0 + x1) / 2
    img = img.astype(np.float32)
    cut = cuts[rng.integers(len(cuts))]
    if at_mouth:
        mx, my = cx + rng.normal(0, .05) * s, y1 - rng.uniform(.06, .17) * (y1 - y0)
        size = s * np.exp(rng.uniform(np.log(.28), np.log(1.15)))
        ang = rng.uniform(0, 360)
        off = rng.uniform(.0, .42) * size            # held near its middle or by one end
        phi = rng.normal(np.pi / 2, .75)             # hangs down, sometimes sticks out sideways
        top = my - .03 * s
        if side:
            mx, my = cx + side * rng.uniform(.05, .4) * s, y1 - rng.uniform(.08, .36) * (y1 - y0)
            top = my - rng.uniform(.03, .25) * s
        img = paste(img, cut, mx + off * np.cos(phi), my + max(.04 * s, off * np.sin(phi)), size, ang, rng, .05 * s, top)
        if rng.random() < .3:                        # tail or leg dangling
            p = [np.array([mx + rng.normal(0, .1) * s, my + .1 * s])]
            v = np.array([rng.normal(0, .06), rng.uniform(.05, .12)]) * s
            for _ in range(5):
                p.append(p[-1] + v); v = v + rng.normal(0, .02, 2) * s
            img = np.ascontiguousarray(img)
            cv2.polylines(img, [np.int32(p)], False, [float(rng.uniform(10, 230))] * 3, max(1, int(s * rng.uniform(.012, .035))), cv2.LINE_AA)
    else:
        for _ in range(20):                          # beside, above or on the ground
            px, py = rng.uniform(0, 256, 2)
            size = s * rng.uniform(.3, .9)
            if px < x0 - .3 * size or px > x1 + .3 * size or py < y0 - .3 * size or py > y1 + .75 * size:
                break
        else:
            return img
        img = paste(img, cut, px, py, size, rng.uniform(0, 360), rng)
    return img


def collar(img, hb, rng):
    """Collar with a bell or tag, added to clean cats AND prey cats so it says nothing."""
    x0, y0, x1, y1 = hb
    s, cx = max(x1 - x0, y1 - y0), (x0 + x1) / 2
    img = np.ascontiguousarray(img, dtype=np.float32)
    y = y1 + rng.uniform(.0, .22) * s
    t = float(rng.uniform(5, 250))
    if rng.random() < .7:
        cv2.ellipse(img, (int(cx), int(y - .1 * s)), (int(rng.uniform(.28, .42) * s), int(rng.uniform(.08, .16) * s)), 0, 10, 170, [t] * 3, max(1, int(rng.uniform(.03, .07) * s)), cv2.LINE_AA)
    r, c = rng.uniform(.03, .08) * s, (int(cx + rng.normal(0, .06) * s), int(y + .07 * s))
    t2 = float(rng.uniform(5, 250))
    cv2.ellipse(img, c, (max(1, int(r)), max(1, int(r * rng.uniform(.8, 1.7)))), 0, 0, 360, [t2] * 3, -1, cv2.LINE_AA)
    cv2.circle(img, (c[0] - int(r / 3), c[1] - int(r / 3)), max(1, int(r / 3)), [min(255., t2 + 70)] * 3, -1, cv2.LINE_AA)
    return img


def view(img, hb, rng, train=True, look=.7):
    """256 crop -> the 128 px network input, exactly framed as MouthRegion when train=False."""
    k = 128 / (256 * 1.8 / 2.6)
    if train:
        k *= np.exp(rng.normal(0, .15))
        a, f = np.deg2rad(rng.normal(0, 8)), -1 if rng.random() < .5 else 1
        R = k * np.array([[f * np.cos(a), -np.sin(a)], [f * np.sin(a), np.cos(a)]])
        c = 64 + rng.normal(0, 7, 2)
    else:
        R, c = k * np.eye(2), np.array([64., 64.])
    M = np.c_[R, c - R @ [128, 128]]
    g = to_gray(np.clip(img, 0, 255).astype(np.uint8), rng if train else None)
    if train and rng.random() < .5:                 # distant cat: few real pixels
        q = rng.uniform(.18, .6)
        g = cv2.resize(cv2.resize(g, None, fx=q, fy=q, interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)
    if train and rng.random() < .35:                # video codecs and denoisers smear fine texture
        u = rng.random()
        if u < .35: g = cv2.medianBlur(g, int(rng.choice([5, 7])))
        elif u < .65: g = cv2.bilateralFilter(g, 7, rng.uniform(25, 70), 4)
        else: g = cv2.imdecode(cv2.imencode(".jpg", g, [1, int(rng.integers(8, 45))])[1], 0)
        if rng.random() < .4: g = cv2.addWeighted(g, 2.2, cv2.GaussianBlur(g, (0, 0), 2), -1.2, 0)   # in-camera sharpening
    o = cv2.warpAffine(cv2.GaussianBlur(g, (0, 0), .5), M, (N, N), borderValue=0)
    if train:
        d = flap_look(o, rng, look)
        if ((d > 8) & (d < 247)).mean() > .5 or rng.random() < .1:    # drop unreadable results
            o = d
    return stretch(o)


def build(alpha, weights):
    import tensorflow as tf
    b = load_mobilenet(alpha, (N, N), weights)
    x = tf.keras.layers.GlobalAveragePooling2D()(b.get_layer("conv_pw_13_relu").output)
    x = tf.keras.layers.Dropout(.3)(x)
    return tf.keras.Model(b.input, tf.keras.layers.Dense(1, name="logit")(x))


def auc(p, n):
    p, n = np.asarray(p), np.asarray(n)
    return float(((p[:, None] > n[None]).mean() + .5 * (p[:, None] == n[None]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=.5); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per_epoch", type=int, default=8000); ap.add_argument("--weights", default=".")
    ap.add_argument("--p_synth", type=float, default=.6, help="share of positives that are composites")
    ap.add_argument("--p_ir", type=float, default=.22, help="share of cats taken from real IR/trail-camera crops (ir*.jpg)")
    ap.add_argument("--p_night", type=float, default=.25, help="share of daylight photos re-lit as IR")
    ap.add_argument("--init", help="continue from these .keras weights")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import tensorflow as tf
    rng = np.random.default_rng(a.seed); tf.random.set_seed(a.seed); pool = ThreadPoolExecutor(2)
    rd = lambda n: set(open(f"{a.root}/{n}").read().split("\n")) if os.path.exists(f"{a.root}/{n}") else set()
    load = lambda d: {os.path.basename(f): f for f in sorted(glob.glob(f"{a.root}/{d}/*.jpg"))}
    C, P, vc, vp, bad = load("clean"), load("prey"), rd("val_clean.txt"), rd("val_prey.txt"), rd("ignore.txt")
    C = {k: v for k, v in C.items() if k not in bad and k not in P}
    cuts = [c for c in (cv2.imread(f, -1) for f in sorted(glob.glob(f"{a.root}/cut/*.png"))) if c is not None]
    cuts_tr, cuts_va = [c for i, c in enumerate(cuts) if i % 8], cuts[::8]
    rdimg = lambda f: (cv2.imread(f), head_of(f))
    tc, tp = [k for k in C if k not in vc], [k for k in P if k not in vp]
    cam = [k for k in tc if k.startswith("flap")]; camp = [k for k in tp if k.startswith("flap")]
    hard = [k for k in rd("hard.txt") if k in C and k not in vc]   # clean cats an earlier model got wrong
    print(f"hard {len(hard)} clean {len(tc)} (+{len(vc)} val)  prey {len(tp)} (+{len(vp)} val)  flap {len(cam)}/{len(camp)}  cut-outs {len(cuts)}", flush=True)

    irc = [k for k in tc if k.startswith("ir")]; print("ir clean", len(irc), "ir prey", sum(k.startswith("ir") for k in tp))

    facing = json.load(open(f"{a.root}/facing.json")) if os.path.exists(f"{a.root}/facing.json") else {}
    turned = [k for k in tc if k in facing]; print("turned heads", len(turned))

    def pick(r):
        if turned and r.random() < .18: return turned[r.integers(len(turned))]
        u = r.random()
        return irc[r.integers(len(irc))] if irc and u < a.p_ir else cam[r.integers(len(cam))] if cam and u > .94 else tc[r.integers(len(tc))]

    def item(seed):
        r = np.random.default_rng(seed); k, look = "", .7
        if r.random() < .5:                                       # positive
            if r.random() < a.p_synth or not tp:
                k = pick(r)
                im, hb = rdimg(C[k]); im = synth(im, hb, cuts_tr, r, True, facing.get(k, 0) if r.random() < .7 else 0)
            else:
                k = camp[r.integers(len(camp))] if camp and r.random() < .2 else tp[r.integers(len(tp))]
                im, hb = rdimg(P[k])
            y = 1.
        else:
            k = pick(r)
            im, hb = rdimg(C[k])
            if hard and r.random() < .2: k = hard[r.integers(len(hard))]; im, hb = rdimg(C[k])
            if r.random() < .35: im = synth(im, hb, cuts_tr, r, False)
            y = 0.
        if r.random() < .12: im = collar(im, hb, r)
        if not k.startswith(("ir", "flap")) and r.random() < a.p_night: im = night(im, hb, r); look = .3
        v = view(im, hb, r, look=look)
        if r.random() < .15:                                      # cutout: no single cue suffices
            x, yy, q = *r.integers(0, 100, 2), int(r.integers(10, 32)); v = v.copy(); v[yy:yy + q, x:x + q] = r.integers(0, 256)
        return v, y

    m = build(a.alpha, a.weights)
    if a.init: m.set_weights(tf.keras.models.load_model(a.init, compile=False).get_weights())
    print("params", m.count_params())
    bs, steps = 32, a.per_epoch // 32
    opt = tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(5e-5, int(a.epochs * steps * .95), warmup_target=7e-4, warmup_steps=int(a.epochs * steps * .05), alpha=.01), weight_decay=1e-3)
    ema = [tf.Variable(w) for w in m.weights]

    @tf.function
    def step(x, y):
        with tf.GradientTape() as t:
            p = m(tf.cast(x[..., None], tf.float32) / 127.5 - 1, training=True)[:, 0]
            l = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(y * .92 + .04, p))
        opt.apply_gradients(zip(t.gradient(l, m.trainable_variables), m.trainable_variables))
        k = tf.minimum(.998, (1. + tf.cast(opt.iterations, tf.float32)) / (10. + tf.cast(opt.iterations, tf.float32)))
        for v, w in zip(ema, m.weights): v.assign(k * v + (1 - k) * tf.cast(w, v.dtype))
        return l

    ev = {}
    r1 = np.random.default_rng(5)
    ev["val real prey"] = [view(*rdimg(P[k]), r1, False) for k in sorted(vp) if k in P]
    vcl = [k for k in sorted(vc) if k in C][:1500]
    ev["val clean"] = [view(*rdimg(C[k]), r1, False) for k in vcl]
    ev["val synth prey"] = [view(synth(*rdimg(C[k]), cuts_va, r1, True), None, r1, False) for k in vcl[:400]]
    ev["val synth decoy"] = [view(synth(*rdimg(C[k]), cuts_va, r1, False), None, r1, False) for k in vcl[:400]]

    vir = [k for k in sorted(vc) if k in C and k.startswith("ir")]
    if vir:
        ev["val ir clean"] = [view(*rdimg(C[k]), r1, False) for k in vir]
        ev["val ir synth prey"] = [view(synth(*rdimg(C[k]), cuts_va, r1, True), None, r1, False) for k in vir]

    def report(f, tag):
        S = {k: f(np.stack(v)) for k, v in ev.items() if v}
        n = S["val clean"]; t95 = np.quantile(n, .95)
        print(f"  [{tag}] AUC real {auc(S['val real prey'], n):.3f} synth-vs-decoy {auc(S['val synth prey'], S['val synth decoy']):.3f} | logit>0: " +
              " ".join(f"{k[4:]} {np.mean(v > 0):.3f}" for k, v in S.items()) + f" | real recall @5% FA {np.mean(S['val real prey'] > t95):.3f}", flush=True)

    fl = lambda x: np.concatenate([m(x[i:i + 128, ..., None].astype(np.float32) / 127.5 - 1, training=False).numpy()[:, 0] for i in range(0, len(x), 128)])
    t0 = time.time()
    for ep in range(a.epochs):
        L = []
        for _ in range(steps):
            b = list(pool.map(item, rng.integers(0, 2 ** 62, bs)))
            L.append(step(tf.constant(np.stack([q[0] for q in b])), tf.constant([q[1] for q in b], tf.float32)))
        print(ep, "loss %.3f" % np.mean([float(l) for l in L]), f"{time.time() - t0:.0f}s", flush=True)
        if ep % 3 == 2 or ep == a.epochs - 1:
            bak = m.get_weights(); m.set_weights([v.numpy() for v in ema]); report(fl, "float"); m.save(a.out + ".keras")
            if ep < a.epochs - 1: m.set_weights(bak)
    rep = [item(s)[0] for s in rng.integers(0, 2 ** 62, 300)]
    b = export_int8(m, rep, a.out + ".tflite")
    it = tf.lite.Interpreter(model_content=b, num_threads=4); it.allocate_tensors(); I, O = it.get_input_details()[0], it.get_output_details()[0]

    def q(x):
        r = []
        for v in x:
            it.set_tensor(I["index"], (v.astype(np.int16) - 128).astype(np.int8)[None, ..., None]); it.invoke()
            r.append((float(it.get_tensor(O["index"])[0, 0]) - O["quantization"][1]) * O["quantization"][0])
        return np.array(r)
    report(q, "int8")


if __name__ == "__main__":
    main()
