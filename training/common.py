"""Shared pieces: firmware image ops via ctypes, flap-camera augmentation, export."""
import ctypes
import os

import cv2
import numpy as np

cv2.setNumThreads(1)
_L = None


def lib():
    global _L
    if _L is None:
        _L = ctypes.CDLL(os.environ["PREY_LIB"])  # host build of the firmware code
    return _L


_F = ctypes.c_float


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def resample(g, x0, y0, x1, y1, dw, dh):
    g = np.ascontiguousarray(g)
    out = np.empty((dh, dw), np.uint8)
    lib().prey_resample(_p(g), g.shape[1], g.shape[0], _F(x0), _F(y0), _F(x1), _F(y1), _p(out), dw, dh)
    return out


def stretch(g):
    g = np.ascontiguousarray(g).copy()
    lib().prey_stretch(_p(g), g.size)
    return g


def mouth_region(box, w, h):
    """box normalised (x0,y0,x1,y1) -> source-pixel square, same code as firmware."""
    b, o = np.asarray(box, np.float32), np.zeros(4, np.float32)
    lib().prey_mouth_region(_p(b), w, h, _p(o))
    return o


def to_gray(bgr, rng=None):
    """Greyscale; with rng, random channel weights imitate unknown spectral response
    (IR-lit fur looks different from its daylight luminance)."""
    if bgr.ndim == 2:
        return bgr
    w = np.array([0.114, 0.587, 0.299]) if rng is None or rng.random() < .3 else rng.dirichlet([1, 1, 1.5])
    return np.clip(bgr @ w, 0, 255).astype(np.uint8)


def flap_look(g, rng, strength=1.0):
    """Photometric augmentation towards a cheap IR-lit flap camera."""
    h, w = g.shape
    f = g.astype(np.float32) / 255
    if rng.random() < .8:
        f = f ** np.exp(rng.normal(0, .45 * strength))
    if rng.random() < .5 * strength:  # illuminator hot-spot, dark surroundings
        cx, cy, r = rng.uniform(.2, .8) * w, rng.uniform(.3, 1.) * h, rng.uniform(.4, 1.1) * max(w, h)
        yy, xx = np.ogrid[:h, :w]
        f = f * (rng.uniform(.05, .5) + rng.uniform(.7, 1.6) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)))
    f = f * rng.uniform(.55, 1.35) + rng.uniform(-.12, .12)
    if rng.random() < .25 * strength:  # motion blur
        k = int(rng.integers(3, 3 + max(2, w // 24)))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1), (k, k))
        f = cv2.filter2D(f, -1, ker / max(ker.sum(), 1e-3))
    elif rng.random() < .3:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(.3, 1.3))
    if rng.random() < .6:
        f = f + rng.normal(0, rng.uniform(.005, .06) * strength, f.shape).astype(np.float32)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def night(img, hb, rng):
    """Turn a daylight photo into an IR-lit one: lamp falloff, blown-out fur, eye shine."""
    g = to_gray(np.clip(img, 0, 255).astype(np.uint8), rng).astype(np.float32) / 255
    x0, y0, x1, y1 = hb; s = max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    yy, xx = np.ogrid[:g.shape[0], :g.shape[1]]
    d = np.sqrt((xx - cx - rng.normal(0, .25) * s) ** 2 + (yy - cy - rng.uniform(-.1, .5) * s) ** 2) / s
    g = g * (rng.uniform(.03, .3) + rng.uniform(.8, 2.2) * np.exp(-(d / rng.uniform(.5, 1.1)) ** 2))
    if rng.random() < .5:
        r = max(1, int(rng.uniform(.025, .06) * s)); v = rng.uniform(.6, 1.3)
        for sx in (-.2, .2):
            e = np.zeros_like(g); cv2.circle(e, (int(cx + (sx + rng.normal(0, .02)) * s), int(cy + rng.uniform(.0, .06) * s)), r, 1., -1, cv2.LINE_AA)
            g = np.maximum(g, v * cv2.GaussianBlur(e, (0, 0), max(.5, r * .4)))
    return np.repeat((np.clip(g, 0, 1) * 255)[..., None], 3, 2)


def lamp(g, rng):
    """Infrared-lamp look for a picture without a cat: bright near the camera, dark distance."""
    h, w = g.shape; yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((xx / w - rng.uniform(.3, .7)) ** 2 * 1.8 + (yy / h - rng.uniform(.4, 1.)) ** 2)
    f = g.astype(np.float32) / 255 * (rng.uniform(.02, .2) + rng.uniform(.8, 2.) * np.exp(-(d / rng.uniform(.3, .8)) ** 2))
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def backlit(cat, mask, bg, x, y, rng):
    """Dark cat in front of a bright scene. cat, bg: grey; mask: 0..1, 1 on the cat; x, y: where its corner goes."""
    h, w = cat.shape; f = bg.astype(np.float32) / 255; f = np.clip(f * rng.uniform(1.1, 2.2) + rng.uniform(0, .25), 0, 1)
    c = cat.astype(np.float32) / 255; c = (c - c[mask > .5].mean()) * rng.uniform(.25, .8) + rng.uniform(.06, .32)
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), .8); f[y:y + h, x:x + w] = f[y:y + h, x:x + w] * (1 - m) + np.clip(c, 0, 1) * m
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def load_mobilenet(alpha, shape, weights_dir):
    """MobileNetV1 with ImageNet weights, first convolution collapsed to one grey channel."""
    import tensorflow as tf
    a = {.25: "2_5", .5: "5_0", .75: "7_5", 1.: "1_0"}[alpha]
    wf = tf.keras.utils.get_file(f"mobilenet_{a}_128_tf_no_top.h5",
        f"https://storage.googleapis.com/tensorflow/keras-applications/mobilenet/mobilenet_{a}_128_tf_no_top.h5",
        cache_dir=weights_dir)
    src = tf.keras.applications.MobileNet(input_shape=(128, 128, 3), alpha=alpha, include_top=False, weights=wf)
    dst = tf.keras.applications.MobileNet(input_shape=(*shape, 1), alpha=alpha, include_top=False, weights=None)
    for s, d in zip(src.layers, dst.layers):
        w = s.get_weights()
        if s.name == "conv1":
            w[0] = w[0].sum(2, keepdims=True)
        if w:
            d.set_weights(w)
    return dst


def export_int8(model, rep, path):
    """Full-integer TFLite. Input is int8 = grey - 128 (scale 1/127.5) by construction."""
    import tensorflow as tf
    fn = tf.function(lambda x: model(x, training=False)).get_concrete_function(
        tf.TensorSpec([1, *model.input_shape[1:]], tf.float32))
    c = tf.lite.TFLiteConverter.from_concrete_functions([fn], model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    lo_hi = [np.zeros((1, *model.input_shape[1:]), np.float32), np.full((1, *model.input_shape[1:]), 255, np.float32)]

    def gen():
        for x in lo_hi:
            yield [x / 127.5 - 1]
        for x in rep:
            yield [x[None, ..., None].astype(np.float32) / 127.5 - 1]
    c.representative_dataset = gen
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = c.inference_output_type = tf.int8
    b = c.convert()
    it = tf.lite.Interpreter(model_content=b)
    s, z = it.get_input_details()[0]["quantization"]
    assert abs(s - 1 / 127.5) < 1e-4 and z in (-1, 0), (s, z)
    open(path, "wb").write(b)
    print(path, len(b) // 1024, "KB; ops", sorted({d["op_name"] for d in it._get_ops_details()}), "input q", s, z)
    return b
