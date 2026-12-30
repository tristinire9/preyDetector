"""End-to-end check: full frames at board resolution through the firmware's own C++ code
(host build) and the int8 models.

manifest.json: [{"file":..., "set":..., "prey": 0|1|null (no cat), "head":[x0,y0,x1,y1]|null}]
"""
import argparse, collections, ctypes, json

import cv2
import numpy as np

from common import _F, _p, lib


def vga(path):
    im = cv2.imread(path)
    h, w = im.shape[:2]
    k = min(640 / w, 480 / h)
    r = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)          # luma, as the sensor's greyscale mode
    o = np.zeros((480, 640), np.uint8)
    y, x = (480 - g.shape[0]) // 2, (640 - g.shape[1]) // 2
    o[y:y + g.shape[0], x:x + g.shape[1]] = g
    return o, k, x, y


class Pipe:
    def __init__(s, det, cls, head_thr=-1, body_thr=-1, min_head=-1, cand=-1, scratch_kb=0, persistent_kb=0):
        # keep 16-byte aligned copies alive: TFLM reads the model in place
        s.m = []
        for p in (det, cls):
            b = open(p, "rb").read(); a = np.zeros(len(b) + 16, np.uint8); o = -a.ctypes.data % 16
            a[o:o + len(b)] = np.frombuffer(b, np.uint8); s.m.append(a[o:o + len(b)])
        assert lib().prey_init(_p(s.m[0]), _p(s.m[1]), _F(head_thr), _F(body_thr), _F(min_head), _F(cand), scratch_kb, persistent_kb), "init failed"

    def __call__(s, g):
        o = np.zeros(13, np.float32)
        assert lib().prey_run(_p(g), g.shape[1], g.shape[0], _p(o))
        return dict(body=o[:4], body_s=o[4], head=o[5:9], head_s=o[9], has=bool(o[10]), logit=float(o[11]), zoom=bool(o[12]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("det"); ap.add_argument("cls")
    ap.add_argument("--thr", type=float, default=-.5); ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    P = Pipe(a.det, a.cls, scratch_kb=240, persistent_kb=192)      # same limits as firmware/main/main.cc
    S = collections.defaultdict(list)
    for m in json.load(open(a.manifest)):
        g, k, ox, oy = vga(m["file"]); r = P(g)
        iou = None
        if m.get("head"):
            t = np.array(m["head"]) * k + [ox, oy, ox, oy]; p = r["head"] * [640, 480, 640, 480]
            i = np.prod(np.clip(np.minimum(t[2:], p[2:]) - np.maximum(t[:2], p[:2]), 0, None))
            iou = i / (np.prod(t[2:] - t[:2]) + np.prod(p[2:] - p[:2]) - i)
        S[m["set"]].append((m, r, iou))
        if a.verbose:
            print(m["set"], m["file"][-46:], "prey", m["prey"], "| body %.2f head %.2f" % (r["body_s"], r["head_s"]),
                  "logit %.2f" % r["logit"] if r["has"] else "-", "iou %.2f" % iou if iou is not None else "")
    for n, v in S.items():
        cat = [x for x in v if x[0]["prey"] is not None]; no = [x for x in v if x[0]["prey"] is None]
        s = f"{n:18s}"
        if cat:
            hd = [x for x in cat if x[1]["head_s"] >= .45]
            s += f" cats {len(cat)}: seen {sum(x[1]['head_s'] >= .45 or x[1]['body_s'] >= .4 for x in cat)}, head {len(hd)}"
            for y, t in ((1, "prey"), (0, "clean")):
                c = [x for x in cat if x[0]["prey"] == y]; j = [x for x in c if x[1]["has"]]
                ok = sum((x[1]["logit"] > a.thr) == bool(y) for x in j)
                if c: s += f" | {t}: judged {len(j)}/{len(c)}, correct {ok}/{len(j)}"
        if no:
            s += f" | empty {len(no)}: false cat {sum(x[1]['head_s'] >= .45 or x[1]['body_s'] >= .4 for x in no)}"
        print(s)


if __name__ == "__main__":
    main()
