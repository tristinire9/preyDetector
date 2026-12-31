"""Stage 2: "is there something in this cat's mouth?" 128x128 grey mouth crop -> logit, int8.

Crops are 256x256 BGR covering 2.6 head-widths, centred like the firmware's MouthRegion
(the network sees the middle 1.8 head-widths, so training can jitter). The head box in crop
pixels is encoded in the file name: <id>__x0_y0_x1_y1.jpg

Folders under --root: clean/ (cats, nothing in mouth), prey/ (real prey), and cut/ (RGBA prey
cut-outs). List files val_clean.txt / val_prey.txt name crops held out of training;
facing.json optionally maps file names to -1 / 1 (cat clearly turned left / right);
prey_boxes.json optionally gives the prey box (crop pixels) of real prey crops; those are then also
transplanted onto other cats. ignore.txt lists clean crops to leave out: cats lying down, for a start, because
the camera always faces a cat on its feet. hard.txt optionally lists clean crops an earlier model mistook for prey.
Name crops of one visit (or one cat) <visit>-<n>__...: visits are then drawn equally often, however
many frames they have. Names starting with "flap" are from a fixed camera: they make up the same
share (--p_flap) of prey and clean examples, so the place and the cat give nothing away.

Straw, twigs and leaves: safecut/ (RGBA cut-outs of thin things) and tex/ (photo patches of grass, wood and
leaves, from which straws, twigs and leaves are cut). With --p_carried they count as "something in the mouth",
like everything else that is carried, and the same things beside the cat or in front of its body as nothing.
The opposite, "only prey counts": --p_safe, with safe/ (real cats holding something harmless, val_safe.txt held out).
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


def paste(img, cut, cx, cy, size, ang, rng, top_fade=0., clip_above=None, mask=None):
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
    if mask is not None: np.maximum(mask, a, out=mask)
    if rng.random() < .5:            # contact shadow
        sh = cv2.GaussianBlur(a, (0, 0), size * .06) * rng.uniform(.1, .5)
        img = img * (1 - sh[..., None])
    a = a[..., None]
    return img * (1 - a) + c * a


def harmless(img, hb, cuts, tex, rng):
    """Straw, twig, leaf or another thin harmless thing held in the mouth."""
    x0, y0, x1, y1 = hb; s, cx = max(x1 - x0, y1 - y0), (x0 + x1) / 2
    mx, my = cx + rng.normal(0, .06) * s, y1 - rng.uniform(.05, .18) * (y1 - y0)
    if len(cuts) and rng.random() < .35:
        size = s * rng.uniform(.4, 1.3); a = rng.uniform(0, 2 * np.pi); off = rng.uniform(0, .4) * size
        return paste(img.astype(np.float32), cuts[rng.integers(len(cuts))], mx + off * np.cos(a), my + max(0, off * np.sin(a)), size, rng.uniform(0, 360), rng, .05 * s, my - .04 * s)
    m = np.zeros(img.shape[:2], np.float32); sh = 8
    if rng.random() < .7:                                         # one to three straws or a twig, straight or bent
        for _ in range(int(rng.choice([1, 1, 1, 2, 3]))):
            w = max(1, int(round(s * rng.uniform(.008, .045)))); p = np.array([mx, my]) + rng.normal(0, .03, 2) * s
            for d in ((1, -1) if rng.random() < .5 else (rng.choice([-1, 1]),)):     # held in the middle or by one end
                a = rng.normal(0, .5) if rng.random() < .5 else rng.uniform(.1, np.pi - .1); v = np.array([d * np.cos(a), abs(np.sin(a))]) * s * rng.uniform(.05, .16); q = [p]
                for _ in range(7): q.append(q[-1] + v); v = v + rng.normal(0, .012, 2) * s + [0, .004 * s]
                cv2.polylines(m, [np.int32(np.array(q) * 2 ** sh)], False, 1., w, cv2.LINE_AA, sh)
    else:                                                         # leaf: pointed oval on a stalk
        L, W, a = s * rng.uniform(.25, .7), rng.uniform(.25, .6), rng.uniform(.0, np.pi); t = np.linspace(0, 1, 20)
        e = W * np.sin(np.pi * t ** rng.uniform(.7, 1.2)) / 2 * (1 + rng.uniform(0, .25) * np.sin(rng.integers(8, 20) * t)); u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        q = np.concatenate([t[:, None] * u + e[:, None] * n, (t[:, None] * u - e[:, None] * n)[::-1]]) * L + [mx, my]
        cv2.fillPoly(m, [np.int32(q * 2 ** sh)], 1., cv2.LINE_AA, sh)
    f = cv2.resize(tex[rng.integers(len(tex))], img.shape[1::-1]).astype(np.float32); f = f - f[m > .5].mean() if (m > .5).any() else f
    f = np.clip(f * rng.uniform(.3, 1.) + rng.uniform(25, 245), 0, 255)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(.4, 1.)) * np.clip((np.arange(img.shape[0], dtype=np.float32)[:, None] - my + .05 * s) / (.04 * s), 0, 1)
    return img * (1 - m[..., None]) + f * m[..., None]


def nearby(img, hb, cuts, tex, rng):
    """The same straws and leaves, but not in the mouth: beside the cat, across its body or above its head."""
    x0, y0, x1, y1 = hb; s = max(x1 - x0, y1 - y0); u = rng.random()
    dx, dy = (rng.choice([-1, 1]) * rng.uniform(.75, 1.3), rng.uniform(-.6, .8)) if u < .6 else (rng.uniform(-.6, .6), rng.uniform(.65, 1.)) if u < .85 else (rng.uniform(-.6, .6), rng.uniform(-1.3, -.9))
    return harmless(img, np.array([x0 + dx * s, y0 + dy * s, x1 + dx * s, y1 + dy * s]), cuts, tex, rng)


def dim(g, rng):
    """Barely lit: a few grey levels, noise and compression blocks, as in a cat at the edge of the lamp's reach."""
    f = g.astype(np.float32); f = f * rng.uniform(12, 70) / max(np.percentile(f, 98), 1.) + rng.uniform(0, 8)
    f = np.clip(f + rng.normal(0, rng.uniform(.5, 3.), f.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", f, [1, int(rng.integers(50, 95))])[1], 0) if rng.random() < .7 else f


def synth(img, hb, cuts, rng, at_mouth, side=0, mask=None):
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
        img = paste(img, cut, mx + off * np.cos(phi), my + max(.04 * s, off * np.sin(phi)), size, ang, rng, .05 * s, top, mask)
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


def swap(img, hb, donor, dhb, box, rng, flip, mask=None):
    """Transplant a donor's real mouth area (box, grown to take in the muzzle) onto this cat. Done with
    prey donors and with clean ones, so that traces of the blending say nothing."""
    d = donor[:, ::-1].copy() if flip else donor
    if flip:
        dhb, box = [255 - dhb[2], dhb[1], 255 - dhb[0], dhb[3]], [255 - box[2], box[1], 255 - box[0], box[3]]
    sd, st = max(dhb[2] - dhb[0], dhb[3] - dhb[1]), max(hb[2] - hb[0], hb[3] - hb[1])
    k = st / sd * np.exp(rng.normal(0, .1)); cx, cy = (dhb[0] + dhb[2]) / 2, (dhb[1] + dhb[3]) / 2
    tx, ty = (hb[0] + hb[2]) / 2 + rng.normal(0, .04) * st, (hb[1] + hb[3]) / 2 + rng.normal(0, .04) * st
    a = np.deg2rad(rng.normal(0, 7)); R = k * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    M = np.c_[R, np.array([tx, ty]) - R @ [cx, cy]]
    x0, x1 = min(box[0], cx - .16 * sd) - .04 * sd, max(box[2], cx + .16 * sd) + .04 * sd
    y0, y1 = min(box[1], cy + .22 * sd) - .02 * sd, max(box[3], cy + .5 * sd) + .04 * sd
    if mask is not None:
        q = np.array([[box[0], box[1], 1], [box[2], box[1], 1], [box[2], box[3], 1], [box[0], box[3], 1]]) @ M.T
        cv2.fillPoly(mask, [np.int32(q)], 1.)
    m = np.zeros(img.shape[:2], np.float32)
    c = M @ [(x0 + x1) / 2, (y0 + y1) / 2, 1]
    cv2.ellipse(m, ((float(c[0]), float(c[1])), (float((x1 - x0) * k * 1.12), float((y1 - y0) * k * 1.12)), float(np.rad2deg(a))), 1., -1)
    m[:3] = m[-3:] = 0; m[:, :3] = m[:, -3:] = 0
    g = cv2.cvtColor(np.clip(d, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    g = cv2.warpAffine(g, M, img.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    t = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    if m.sum() < 60: return img
    if rng.random() < .5:                            # gradient-domain blend: takes on this cat's lighting
        ys, xs = np.where(m > 0); ctr = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
        o = cv2.seamlessClone(cv2.merge([g] * 3), cv2.merge([t] * 3), (m * 255).astype(np.uint8), ctr, cv2.NORMAL_CLONE)
        return o.astype(np.float32)
    ring = cv2.dilate(m, np.ones((9, 9))) - cv2.erode(m, np.ones((5, 5))) > .5
    f = g.astype(np.float32); f = np.clip(f + (t[ring].mean() - f[ring].mean()) * rng.uniform(.5, 1), 0, 255)
    a = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3))), (0, 0), rng.uniform(1.5, 5))
    return cv2.merge([t * (1 - a) + f * a] * 3)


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


def new_background(img, hb, other, rng, mask=None):
    """Keep the head, the mouth area and any prey; replace everything else. The place must not matter."""
    x0, y0, x1, y1 = hb
    s, cx = max(x1 - x0, y1 - y0), (x0 + x1) / 2
    m = np.zeros(img.shape[:2], np.float32)
    cv2.ellipse(m, ((float(cx), float(y0 + .62 * s)), (float(s * rng.uniform(1.1, 1.5)), float(s * rng.uniform(1.35, 1.8))), 0.), 1., -1)
    if mask is not None and mask.any(): m = np.maximum(m, cv2.dilate((mask > .3).astype(np.float32), np.ones((9, 9))))
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(1.5, 6))[..., None]
    u = rng.random()
    if u < .6: b = other[:, ::-1] if rng.random() < .5 else other
    elif u < .8: b = np.full_like(img, rng.uniform(0, 255))
    else: b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), rng.uniform(6, 20))
    return img.astype(np.float32) * m + b.astype(np.float32) * (1 - m)


def view(img, hb, rng, train=True, look=.7, mask=None, p_dim=0.):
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
    if train and rng.random() < .4:                 # distant cat: few real pixels
        q = rng.uniform(.27, .65)
        g = cv2.resize(cv2.resize(g, None, fx=q, fy=q, interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_LINEAR)
    if train and rng.random() < .2:                 # video codecs and denoisers smear fine texture
        u = rng.random()
        if u < .35: g = cv2.medianBlur(g, int(rng.choice([5, 7])))
        elif u < .65: g = cv2.bilateralFilter(g, 7, rng.uniform(25, 70), 4)
        else: g = cv2.imdecode(cv2.imencode(".jpg", g, [1, int(rng.integers(8, 45))])[1], 0)
        if rng.random() < .4: g = cv2.addWeighted(g, 2.2, cv2.GaussianBlur(g, (0, 0), 2), -1.2, 0)   # in-camera sharpening
    o = cv2.warpAffine(cv2.GaussianBlur(g, (0, 0), .5), M, (N, N), borderValue=0)
    if train:
        for _ in range(3):                              # drop unreadable results: the label must stay visible
            d = flap_look(o, rng, look); c = d[40:112, 28:100]
            if ((c > 8) & (c < 247)).mean() > .6 and np.corrcoef(cv2.blur(c, (3, 3)).ravel(), cv2.blur(o[40:112, 28:100], (3, 3)).ravel())[0, 1] > .75:
                o = d; break
        if rng.random() < p_dim: o = dim(o, rng)
    if mask is not None: return stretch(o), cv2.warpAffine(mask, M, (N, N))
    return stretch(o)


def build(alpha, weights, use_map=True):
    """Outputs: logit (what the board uses) and an 8x8 map of where the prey is. The map feeds the
    logit, and is trained on prey boxes, so the verdict rests on the prey and not on its surroundings."""
    import tensorflow as tf
    L = tf.keras.layers
    b = load_mobilenet(alpha, (N, N), weights)
    c16, c32 = b.get_layer("conv_pw_11_relu").output, b.get_layer("conv_pw_13_relu").output
    cbr = lambda x, n: L.ReLU(6.)(L.BatchNormalization()(L.Conv2D(n, 1, use_bias=False)(x)))
    up = L.Lambda(lambda t: tf.compat.v1.image.resize_nearest_neighbor(t, [8, 8]), output_shape=(8, 8, 64))(cbr(c32, 64))
    x = L.Add()([up, cbr(c16, 64)])
    x = L.ReLU(6.)(L.BatchNormalization()(L.DepthwiseConv2D(3, padding="same", use_bias=False)(x)))
    where = L.Conv2D(1, 1, name="where", bias_initializer=tf.keras.initializers.Constant(-2.))(x)
    g = L.Dropout(.3)(L.GlobalAveragePooling2D()(c32))
    z = L.Concatenate()([g, L.Flatten()(L.ReLU(6.)(where))]) if use_map else g
    return tf.keras.Model(b.input, [L.Dense(1, name="logit")(z), where])


def start_from(m, path):
    """Load .keras weights; an earlier model without the map gives its shared layers."""
    import tensorflow as tf
    try: return m.load_weights(path)
    except ValueError: o = tf.keras.models.load_model(path, compile=False)
    for l in o.layers:
        if l.name.startswith("conv") and l.weights: m.get_layer(l.name).set_weights(l.get_weights())
    (k, c), (k0, c0) = m.get_layer("logit").get_weights(), o.get_layer("logit").get_weights()
    k = np.full_like(k, .02); k[:len(k0)] = k0; m.get_layer("logit").set_weights([k, c0])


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
    ap.add_argument("--p_flap", type=float, default=.25, help="share of flap*.jpg crops, the same for prey and clean")
    ap.add_argument("--p_bg", type=float, default=.35, help="share of examples with everything but head and mouth replaced")
    ap.add_argument("--look", type=float, default=.45, help="strength of the simulated camera damage")
    ap.add_argument("--p_swap", type=float, default=.35, help="share of examples with a transplanted real mouth")
    ap.add_argument("--no_map", action="store_true", help="plain network, as shipped")
    ap.add_argument("--p_safe", type=float, default=0., help="share of clean examples holding something harmless")
    ap.add_argument("--p_carried", type=float, default=0., help="share of composite positives with straw, twig or leaf instead of prey")
    ap.add_argument("--p_turned", type=float, default=.18, help="share of cats turned sideways (facing.json)")
    ap.add_argument("--p_dim", type=float, default=0., help="share of barely lit examples")
    ap.add_argument("--backlit", help=".npy [N,256,256] of clean cats against a bright background, framed like the crops")
    ap.add_argument("--init", help="continue from these .keras weights")
    ap.add_argument("--preview", help="write a picture of sample transplants and stop")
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
    def visits(L):
        g = {}
        for k in L: g.setdefault(k.split("__")[0].split("-")[0], []).append(k)
        return list(g.values())
    cam = visits(k for k in tc if k.startswith("flap")); camp = visits(k for k in tp if k.startswith("flap"))
    other = visits(k for k in tp if not k.startswith("flap")); tc = [k for k in tc if not k.startswith("flap")]
    hard = [k for k in rd("hard.txt") if k in C and k not in vc]   # clean cats an earlier model got wrong
    print(f"hard {len(hard)} clean {len(tc)} (+{len(vc)} val)  prey {len(tp)} (+{len(vp)} val)  visits: flap clean {len(cam)} prey {len(camp)}, other prey {len(other)}  cut-outs {len(cuts)}", flush=True)

    vs = rd("val_safe.txt"); S = load("safe"); sf = [k for k in S if k not in vs]
    scut = [cv2.imread(f, -1) for f in sorted(glob.glob(f"{a.root}/safecut/*.png"))]; tex = [cv2.imread(f) for f in sorted(glob.glob(f"{a.root}/tex/*.jpg"))]
    sc_tr, tx_tr = [c for i, c in enumerate(scut) if i % 8], [c for i, c in enumerate(tex) if i % 8]
    BL = np.load(a.backlit, mmap_mode="r") if a.backlit else []; blh = np.float32([79, 49, 177, 147])     # head box of every such crop
    print("harmless: real", len(sf), "cut-outs", len(sc_tr), "textures", len(tx_tr), "backlit", len(BL), flush=True)

    irc = [k for k in tc if k.startswith("ir")]; print("ir clean", len(irc), "ir prey", sum(k.startswith("ir") for k in tp))

    facing = json.load(open(f"{a.root}/facing.json")) if os.path.exists(f"{a.root}/facing.json") else {}
    turned = [k for k in tc if k in facing]; print("turned heads", len(turned))

    def draw(V, r):
        v = V[r.integers(len(V))]; return v[r.integers(len(v))]

    def pick(r):
        if turned and r.random() < a.p_turned: return turned[r.integers(len(turned))]
        u = r.random()
        return irc[r.integers(len(irc))] if irc and u < a.p_ir else tc[r.integers(len(tc))]

    pbox = json.load(open(f"{a.root}/prey_boxes.json")) if os.path.exists(f"{a.root}/prey_boxes.json") else {}
    donors = visits(k for k in tp if k in pbox); dflap = [v for v in donors if v[0].startswith("flap")]; dother = [v for v in donors if not v[0].startswith("flap")]
    print("mouth donors", len(dflap), "+", len(dother), "visits or cats", flush=True)

    def transplant(r, prey, mask=None):
        k = pick(r); im, hb = rdimg(C[k])
        d = draw(dother if r.random() < .5 else dflap, r); box = pbox[d]; dh = head_of(d)
        off = ((box[0] + box[2]) - (dh[0] + dh[2])) / 2 / max(dh[2] - dh[0], dh[3] - dh[1])
        side = facing.get(k, 0); flip = r.random() < .5 if not side else (off > 0) != (side > 0)
        if prey: don = cv2.imread(P[d])
        else:                                                      # same geometry, clean mouth
            q = pick(r); don, h2 = rdimg(C[q]); s = max(h2[2] - h2[0], h2[3] - h2[1]) / max(dh[2] - dh[0], dh[3] - dh[1])
            c1, c2 = np.array([dh[0] + dh[2], dh[1] + dh[3]]) / 2, np.array([h2[0] + h2[2], h2[1] + h2[3]]) / 2
            box = np.r_[(np.array(box[:2]) - c1) * s + c2, (np.array(box[2:]) - c1) * s + c2]; dh = h2
        return k, swap(im, hb, don, dh, box, r, flip, mask), hb

    def item(seed):
        r = np.random.default_rng(seed); k, look = "", a.look
        mask, known = np.zeros((256, 256), np.float32), 1.       # where the prey is, if we know
        flap = cam and camp and r.random() < a.p_flap; bl = len(BL) and r.random() < .1
        if bl:                                                    # dark cat, bright doorway; prey is just as dark
            y = float(r.random() < .5); hb = blh; im = np.repeat(BL[r.integers(len(BL))][..., None], 3, 2).astype(np.float32)
            if y:
                o = synth(im, hb, cuts_tr, r, True, 0, mask); q = mask[..., None]; c = im[100:150, 100:156].mean()
                im = np.clip(o + q * ((c + r.normal(0, 12)) - (o * q).sum((0, 1)) / max(q.sum(), 1.)), 0, 255)
        elif dflap and dother and r.random() < a.p_swap:
            y = float(r.random() < .5); k, im, hb = transplant(r, y > 0, mask if y else None)
        elif r.random() < .5:                                       # positive
            if (r.random() < (.35 if flap else a.p_synth)) or not tp:
                k = draw(cam, r) if flap else pick(r)
                im, hb = rdimg(C[k])
                if r.random() < a.p_carried and k not in facing: im = harmless(im, hb, sc_tr, tx_tr, r); known = 0.
                else: im = synth(im, hb, cuts_tr, r, True, facing.get(k, 0) if r.random() < .7 else 0, mask)
            else:
                k = draw(camp if flap else other, r)
                im, hb = rdimg(P[k]); known = float(k in pbox)
                if known: q = np.int32(pbox[k]); cv2.rectangle(mask, (int(q[0]), int(q[1])), (int(q[2]), int(q[3])), 1., -1)
            y = 1.
        else:
            k = draw(cam, r) if flap else pick(r)
            if hard and not flap and r.random() < .2: k = hard[r.integers(len(hard))]
            im, hb = rdimg(C[k])
            if r.random() < .35: im = synth(im, hb, cuts_tr, r, False)
            y = 0.
            if a.p_carried and r.random() < .15: im = nearby(im, hb, sc_tr, tx_tr, r)
            if r.random() < a.p_safe:
                if sf and r.random() < .15: k = sf[r.integers(len(sf))]; im, hb = rdimg(S[k])
                else: im = harmless(im, hb, sc_tr, tx_tr, r)
        if y and r.random() < .15 * a.p_safe: im = harmless(im, hb, sc_tr, tx_tr, r)      # grass caught along with the prey
        if known and not bl and r.random() < a.p_bg:
            im = new_background(im, hb, cv2.imread(C[tc[r.integers(len(tc))]]), r, mask)
        if r.random() < .12: im = collar(im, hb, r)
        if not bl and not k.startswith(("ir", "flap")) and r.random() < a.p_night: im = night(im, hb, r); look = min(.3, a.look)
        v, mask = view(im, hb, r, look=look, mask=mask, p_dim=a.p_dim)
        if r.random() < .15:                                      # cutout: no single cue suffices
            x, yy, q = *r.integers(0, 100, 2), int(r.integers(10, 32)); v = v.copy(); v[yy:yy + q, x:x + q] = r.integers(0, 256)
        w = cv2.resize(mask, (8, 8), interpolation=cv2.INTER_AREA)
        return v, y, np.clip(w * 2, 0, 1), known

    if a.preview:                                                 # contact sheet of training examples, prey map in the corner
        o = []
        for i in range(140):
            v, y, w, kn = item(i); v[:32, :32] = cv2.resize((w * 255).astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST) if kn else 128
            cv2.putText(v, "PREY" if y else "clean", (2, 124), 0, .4, 255, 1); o.append(v)
        cv2.imwrite(a.preview, np.vstack([np.hstack(o[j:j + 14]) for j in range(0, 140, 14)])); return
    m = build(a.alpha, a.weights, not a.no_map); wmap = 0. if a.no_map else .6
    if a.init: start_from(m, a.init)
    print("params", m.count_params())
    bs, steps = 32, a.per_epoch // 32
    opt = tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(5e-5, int(a.epochs * steps * .95), warmup_target=7e-4, warmup_steps=int(a.epochs * steps * .05), alpha=.01), weight_decay=1e-3)
    ema = [tf.Variable(w) for w in m.weights]

    @tf.function
    def step(x, y, w, kn):
        with tf.GradientTape() as t:
            p, q = m(tf.cast(x[..., None], tf.float32) / 127.5 - 1, training=True)
            l = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(y * .92 + .04, p[:, 0]))
            e = tf.nn.sigmoid_cross_entropy_with_logits(w, q[..., 0]) * (1. + 3. * w)
            l += wmap * tf.reduce_sum(e * kn[:, None, None]) / (64. * tf.reduce_sum(kn) + 1.)
        opt.apply_gradients(zip(t.gradient(l, m.trainable_variables), m.trainable_variables))
        k = tf.minimum(.998, (1. + tf.cast(opt.iterations, tf.float32)) / (10. + tf.cast(opt.iterations, tf.float32)))
        for v, w in zip(ema, m.weights): v.assign(k * v + (1 - k) * tf.cast(w, v.dtype))
        return l

    ev = {}
    r1 = np.random.default_rng(5)
    ev["val real prey"] = [view(*rdimg(P[k]), r1, False) for k in sorted(vp) if k in P and not k.startswith("flap")]
    for n, L, D in (("prey", vp, P), ("clean", vc, C)):
        ev["val flap " + n] = [view(*rdimg(D[k]), r1, False) for k in sorted(L) if k in D and k.startswith("flap")]
    vcl = [k for k in sorted(vc) if k in C and not k.startswith("flap")][:1500]
    ev["val clean"] = [view(*rdimg(C[k]), r1, False) for k in vcl]
    ev["val synth prey"] = [view(synth(*rdimg(C[k]), cuts_va, r1, True), None, r1, False) for k in vcl[:400]]
    ev["val synth decoy"] = [view(synth(*rdimg(C[k]), cuts_va, r1, False), None, r1, False) for k in vcl[:400]]

    if tex: ev["val harmless"] = [view(harmless(*rdimg(C[k]), scut[::8], tex[::8], r1), None, r1, False) for k in vcl[:400]]
    if vs: ev["val real harmless"] = [view(*rdimg(S[k]), r1, False) for k in sorted(vs) if k in S]
    dk = lambda x: [stretch(dim(v, r1)) for v in x]
    ev["val dim clean"], ev["val dim prey"] = dk(ev["val clean"][:400]), dk(ev["val flap prey"] + ev["val real prey"])

    vir = [k for k in sorted(vc) if k in C and k.startswith("ir")]
    if vir:
        ev["val ir clean"] = [view(*rdimg(C[k]), r1, False) for k in vir]
        ev["val ir synth prey"] = [view(synth(*rdimg(C[k]), cuts_va, r1, True), None, r1, False) for k in vir]

    def report(f, tag):
        S = {k: f(np.stack(v)) for k, v in ev.items() if v}
        n = S["val clean"]; t95 = np.quantile(n, .95)
        print(f"  [{tag}] AUC real {auc(S['val real prey'], n):.3f} synth-vs-decoy {auc(S['val synth prey'], S['val synth decoy']):.3f} | logit>0: " +
              " ".join(f"{k[4:]} {np.mean(v > 0):.3f}" for k, v in S.items()) + f" | real recall @5% FA {np.mean(S['val real prey'] > t95):.3f}", flush=True)

    fl = lambda x: np.concatenate([m(x[i:i + 128, ..., None].astype(np.float32) / 127.5 - 1, training=False)[0].numpy()[:, 0] for i in range(0, len(x), 128)])
    t0 = time.time()
    for ep in range(a.epochs):
        L = []
        for _ in range(steps):
            b = list(pool.map(item, rng.integers(0, 2 ** 62, bs)))
            L.append(step(tf.constant(np.stack([q[0] for q in b])), tf.constant([q[1] for q in b], tf.float32), tf.constant(np.stack([q[2] for q in b]), tf.float32), tf.constant([q[3] for q in b], tf.float32)))
        print(ep, "loss %.3f" % np.mean([float(l) for l in L]), f"{time.time() - t0:.0f}s", flush=True)
        if ep % 3 == 2 or ep == a.epochs - 1:
            bak = m.get_weights(); m.set_weights([v.numpy() for v in ema]); report(fl, "float"); m.save(a.out + ".keras")
            if ep < a.epochs - 1: m.set_weights(bak)
    rep = [item(s)[0] for s in rng.integers(0, 2 ** 62, 300)]
    b = export_int8(tf.keras.Model(m.input, m.outputs[0]), rep, a.out + ".tflite")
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
