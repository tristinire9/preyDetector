"""Stage 1: tiny centre-point detector (cat body, cat head), 192x144 grey, int8.

data.npz (you build this from your own labelled photos): img [N,320,320] u8, wh [N,2], body/head: object arrays of
[k,4] pixel boxes, or None where that class is unlabelled (its loss is then masked).
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import flap_look, lamp, load_mobilenet, export_int8, night

W, H, S = 192, 144, 8
GW, GH = W // S, H // S


def build(weights_dir):
    import tensorflow as tf
    L = tf.keras.layers
    b = load_mobilenet(.25, (H, W), weights_dir)
    c8, c16, c32 = [b.get_layer(n).output for n in ("conv_pw_5_relu", "conv_pw_11_relu", "conv_pw_13_relu")]

    def up(x):  # plain UpSampling2D is lowered to TILE, which TFLite-Micro lacks for int8
        size = [x.shape[1] * 2, x.shape[2] * 2]
        return L.Lambda(lambda t: tf.compat.v1.image.resize_nearest_neighbor(t, size), output_shape=(*size, x.shape[3]))(x)

    def cbr(x, n, k=1, dw=False):
        x = (L.DepthwiseConv2D(k, padding="same", use_bias=False) if dw else L.Conv2D(n, k, padding="same", use_bias=False))(x)
        return L.ReLU(6.)(L.BatchNormalization()(x))
    g = up(cbr(cbr(c32, 0, 3, True), 64))
    g = L.ZeroPadding2D(((0, c16.shape[1] - g.shape[1]), (0, c16.shape[2] - g.shape[2])))(g)  # 9 rows -> 4 -> 8 -> 9
    x = L.Add()([g, cbr(c16, 64)])
    x = cbr(cbr(x, 0, 3, True), 64)
    x = L.Add()([up(x), cbr(c8, 64)])
    x = cbr(cbr(x, 0, 3, True), 64)
    x = cbr(cbr(x, 0, 3, True), 64)
    hm = L.Conv2D(2, 1, name="hm", bias_initializer=tf.keras.initializers.Constant(-4.))(x)
    bx = L.Conv2D(8, 1, name="box")(x)
    return tf.keras.Model(b.input, [hm, bx])


def targets(body, head):
    hm, bx, m = np.zeros((GH, GW, 2), np.float32), np.zeros((GH, GW, 8), np.float32), np.zeros((GH, GW, 2), np.float32)
    known = np.array([body is not None, head is not None], np.float32)
    for c, bs in enumerate((body, head)):
        for x0, y0, x1, y1 in (bs if bs is not None else []):
            w, h, cx, cy = (x1 - x0) / S, (y1 - y0) / S, (x0 + x1) / 2 / S, (y0 + y1) / 2 / S
            ix, iy = int(min(GW - 1, max(0, cx))), int(min(GH - 1, max(0, cy)))
            s = max(.45, min(w, h) * .16)
            yy, xx = np.ogrid[:GH, :GW]
            g = np.exp(-(((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * s * s)))
            hm[..., c] = np.maximum(hm[..., c], g)
            r = g > .6
            v = np.stack([np.broadcast_to(cx - (xx + .5), r.shape), np.broadcast_to(cy - (yy + .5), r.shape),
                          np.full(r.shape, np.log(max(w, .3))), np.full(r.shape, np.log(max(h, .3)))], -1)
            bx[r, c * 4:c * 4 + 4] = v[r]
            m[r, c] = 1
    return hm, bx, m, known


class Parts:
    """Several picture arrays behind one index, without copying them together (they may be memory-mapped)."""
    def __init__(s, *a): s.a = list(a)

    def __getitem__(s, i):
        for x in s.a:
            if i < len(x): return x[i]
            i -= len(x)
        raise IndexError


class Data:
    def __init__(s, path, p_lamp=0.):
        s.p_lamp = p_lamp
        z = np.load(path, allow_pickle=True)      # pictures too big for memory: put them next to it as <name>_img.npy
        big = path[:-4] + "_img.npy"
        s.img, s.wh, s.body, s.head, s.group = Parts(np.load(big, mmap_mode="r") if os.path.exists(big) else z["img"]), z["wh"], z["body"], z["head"], z["group"]

    def sample(s, i, rng, train=True):
        w, h = s.wh[i]
        im = s.img[i][:h, :w]
        body, head = s.body[i], s.head[i]
        if train:
            hs = head if head is not None and len(head) else None
            if hs is not None and s.group[i] == 0 and rng.random() < .2:      # daylight photo -> IR-lit
                im = night(im[..., None].repeat(3, 2), hs[rng.integers(len(hs))], rng)[..., 0]
            elif head is not None and not len(head) and body is not None and not len(body) and rng.random() < s.p_lamp:
                im = lamp(im, rng)
            if hs is not None:      # choose zoom by target head size: far cat .. face in lens
                b = hs[rng.integers(len(hs))]
                k = np.exp(rng.uniform(np.log(6), np.log(95))) / max(b[2] - b[0], b[3] - b[1], 1)
                k = np.clip(k, .3 * W / w, 5)
                fx, fy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            else:
                k = max(W / w, H / h) * np.exp(rng.uniform(-.7, .6)); fx, fy = rng.uniform(0, w), rng.uniform(0, h)
            tx, ty = rng.uniform(.12, .88) * W, rng.uniform(.15, .85) * H
            a, fl = np.deg2rad(rng.normal(0, 6)), 1 if rng.random() < .5 else -1
            R = k * np.array([[fl * np.cos(a), -np.sin(a)], [fl * np.sin(a), np.cos(a)]])
            # pull the image over the canvas when it is big enough to cover it
            M = np.c_[R, np.array([tx, ty]) - R @ [fx, fy]]
            for ax, (n, full) in enumerate(((w * k, W), (h * k, H))):
                c = M @ [w / 2, h / 2, 1]
                if n >= full:
                    M[ax, 2] += np.clip(c[ax], full - n / 2, n / 2) - c[ax]
        else:
            k = min(W / w, H / h)
            M = np.array([[k, 0, (W - w * k) / 2], [0, k, (H - h * k) / 2]])
        bg = int(rng.integers(0, 60)) if train else 0
        k = abs(np.linalg.det(M[:, :2])) ** .5
        src = cv2.GaussianBlur(im, (0, 0), .4 / k) if k < .7 else im
        out = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101 if train and rng.random() < .3 and body is not None and not len(body) else cv2.BORDER_CONSTANT, borderValue=bg)
        if train:
            out = flap_look(out, rng)

        def tf(bs, minvis):
            if bs is None:
                return None
            r = []
            for b in bs:
                p = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]]) @ M.T
                q = np.r_[p.min(0), p.max(0)]
                c = np.r_[np.clip(q[:2], 0, [W, H]), np.clip(q[2:], 0, [W, H])]
                if (c[2] - c[0]) * (c[3] - c[1]) > minvis * (q[2] - q[0]) * (q[3] - q[1]) and max(c[2] - c[0], c[3] - c[1]) >= 5:
                    r.append(c)
            return r
        return out, *targets(tf(body, .25), tf(head, .5))


def batches(d, idx, bs, rng, pool, train=True):
    for i in range(0, len(idx) - bs + 1, bs):
        seeds = rng.integers(0, 2 ** 31, bs)
        r = list(pool.map(lambda t: d.sample(t[0], np.random.default_rng(t[1]), train), zip(idx[i:i + bs], seeds)))
        yield [np.stack(c) for c in zip(*r)]


def decode(hm, bx, c):
    g = hm[..., c].ravel(); j = int(g.argmax()); y, x = divmod(j, GW)
    dx, dy, lw, lh = bx[y, x, c * 4:c * 4 + 4]
    w, h, cx, cy = np.exp(lw), np.exp(lh), x + .5 + dx, y + .5 + dy
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]) * S, 1 / (1 + np.exp(-g[j]))


def iou(a, b):
    i = np.prod(np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None))
    return i / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - i + 1e-6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--per_epoch", type=int, default=12000); ap.add_argument("--weights", default=".")
    ap.add_argument("--init", help="continue from these .keras weights")
    ap.add_argument("--p_lamp", type=float, default=0., help="share of cat-free pictures lit by an infrared lamp")
    ap.add_argument("--hard", type=float, default=.125, help="share of each epoch from group 6 (cat-free windows)")
    ap.add_argument("--extra", help="more cat-free 320x320 windows (.npy), added to group 6")
    ap.add_argument("--extra_cats", help="more training cats (.npz: img [N,320,320], body [N,4], head [N,4])")
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    import tensorflow as tf
    d = Data(a.data, a.p_lamp); rng = np.random.default_rng(0); pool = ThreadPoolExecutor(2)
    def more(x, body, head, group):
        ob = lambda v: np.array([None, *v], object)[1:]
        d.img.a.append(x); d.wh = np.concatenate([d.wh, np.full((len(x), 2), 320)]); d.group = np.concatenate([d.group, np.full(len(x), group)])
        d.body, d.head = np.concatenate([d.body, ob(body)]), np.concatenate([d.head, ob(head)])
    if a.extra: x = np.load(a.extra, mmap_mode="r"); none = [np.zeros((0, 4), np.float32)] * len(x); more(x, none, none, 6)
    if a.extra_cats: z = np.load(a.extra_cats); more(z["img"], [b[None] for b in z["body"]], [b[None] for b in z["head"]], 0)
    tr, va = np.where(d.group == 0)[0], np.where(d.group == 1)[0]
    # group: 0 train, 1 validation, 2 flap-camera train, 3 held out, 4 real IR train, 5 IR validation,
    # 6 cat-free windows that fooled an earlier model
    cam, ir, va_ir, hard = (np.where(d.group == g)[0] for g in (2, 4, 5, 6))    # flap and IR frames are oversampled
    print("train", len(tr), "flap", len(cam), "ir", len(ir), "val", len(va), len(va_ir), flush=True)
    m = build(a.weights)
    if a.init: m.load_weights(a.init)
    print("params", m.count_params())
    steps, bs = a.per_epoch // 32, 32
    lr = tf.keras.optimizers.schedules.CosineDecay(1e-4, int(a.epochs * steps * .95), warmup_target=a.lr, warmup_steps=int(a.epochs * steps * .05), alpha=.01)
    opt = tf.keras.optimizers.AdamW(lr, weight_decay=1e-4)
    ema = [tf.Variable(w) for w in m.weights]

    @tf.function(jit_compile=False)
    def step(x, hm, bx, mk, kn):
        with tf.GradientTape() as t:
            ph, pb = m(tf.cast(x[..., None], tf.float32) / 127.5 - 1, training=True)
            p = tf.sigmoid(ph); pos = tf.cast(hm > .999, tf.float32); kn = kn[:, None, None]
            ce = tf.nn.sigmoid_cross_entropy_with_logits(pos, ph)
            fl = kn * tf.where(pos > 0, (1 - p) ** 2, (1 - hm) ** 4 * p ** 2) * ce
            lh = tf.reduce_sum(fl) / (tf.reduce_sum(pos) + 1.)
            e = tf.reshape(pb - bx, [-1, GH, GW, 2, 4]); e = tf.where(tf.abs(e) < .2, 2.5 * e * e, tf.abs(e) - .1)
            lb = tf.reduce_sum(e * mk[..., None] * hm[..., None]) / (tf.reduce_sum(mk * hm) + 1.)
            l = lh + .5 * lb
        opt.apply_gradients(zip(t.gradient(l, m.trainable_variables), m.trainable_variables))
        k = tf.minimum(.998, (1. + tf.cast(opt.iterations, tf.float32)) / (10. + tf.cast(opt.iterations, tf.float32)))
        for v, w in zip(ema, m.weights):
            v.assign(k * v + (1 - k) * tf.cast(w, v.dtype))
        return lh, lb

    def validate(f):
        for v in (va, va_ir):
            if len(v): val_set(f, v)

    def val_set(f, va):
        ok = {0: [], 1: []}; neg = {0: [], 1: []}
        for x, hm, bx, mk, kn in batches(d, va, min(32, len(va)), np.random.default_rng(1), pool, False):
            ph, pb = f(x)
            for i in range(len(x)):
                for c in (0, 1):
                    if not kn[i, c]: continue
                    b, s = decode(ph[i], pb[i], c); pk = np.argwhere(hm[i, ..., c] > .999)
                    if len(pk):
                        best = max(iou(b, decode(np.where(np.arange(GH * GW).reshape(GH, GW, 1) == y * GW + xx, 9., -9.).repeat(2, 2), bx[i], c)[0]) for y, xx in pk)
                        ok[c].append((s, best))
                    else: neg[c].append(s)
        for c, n, th in ((0, "body", .4), (1, "head", .35)):
            o, g = np.array(ok[c]), np.array(neg[c])
            print(f"  {n}: found(IoU>.5) {np.mean((o[:,0]>th)&(o[:,1]>.5)):.3f} fired {np.mean(o[:,0]>th):.3f} meanIoU {o[o[:,0]>th,1].mean():.3f} false-alarm {np.mean(g>th) if len(g) else -1:.3f} (n={len(o)}/{len(g)})", flush=True)

    t0 = time.time()
    for ep in range(a.epochs):
        nir, nh = a.per_epoch // 4 if len(ir) else 0, int(a.per_epoch * a.hard) if len(hard) else 0
        idx = rng.choice(tr, a.per_epoch - len(cam) * 8 - nir - nh, replace=len(tr) < a.per_epoch)
        idx = rng.permutation(np.r_[idx, np.repeat(cam, 8), rng.choice(ir, nir) if nir else [], rng.choice(hard, nh) if nh else []]).astype(int)
        L = [step(*map(tf.constant, b)) for b in batches(d, idx, bs, rng, pool)]
        print(ep, "hm %.3f box %.3f" % tuple(np.mean([[float(q) for q in l] for l in L[-150:]], 0)), f"{time.time()-t0:.0f}s", flush=True)
        if ep % 4 == 3 or ep == a.epochs - 1:
            bak = m.get_weights(); m.set_weights([v.numpy() for v in ema])
            validate(lambda x: [t.numpy() for t in m(x[..., None].astype(np.float32) / 127.5 - 1, training=False)])
            m.save(a.out + ".keras")
            if ep < a.epochs - 1: m.set_weights(bak)
    rep = [d.sample(i, np.random.default_rng(int(i)), True)[0] for i in rng.permutation(np.r_[rng.choice(tr, 200), cam[:60], rng.choice(ir, 70) if len(ir) else []]).astype(int)]
    b = export_int8(m, rep, a.out + ".tflite")
    it = tf.lite.Interpreter(model_content=b, num_threads=4); it.allocate_tensors()
    I = it.get_input_details()[0]; O = sorted(it.get_output_details(), key=lambda o: o["shape"][-1])

    def q(x):
        R = [[], []]
        for v in x:
            it.set_tensor(I["index"], (v.astype(np.int16) - 128).astype(np.int8)[None, ..., None]); it.invoke()
            for k in (0, 1):
                s, z = O[k]["quantization"]; R[k].append((it.get_tensor(O[k]["index"])[0].astype(np.float32) - z) * s)
        return R
    print("int8:"); validate(q)
