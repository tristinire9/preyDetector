"""End-to-end check: full frames at board resolution through the firmware's own C++ code
(host build) and the int8 models.

manifest.json: [{"file":..., "set":..., "prey": 0|1|null (no cat), "head":[x0,y0,x1,y1]|null,
                 "view": "head-on"|"side-on" (optional)}]
"""
import argparse, collections, ctypes, json

import cv2
import numpy as np

from common import _F, _p, lib


def frame(path, fw=1024, fh=768):
    im = cv2.imread(path)
    h, w = im.shape[:2]
    k = min(fw / w, fh / h)
    r = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)          # luma, as the sensor's greyscale mode
    o = np.zeros((fh, fw), np.uint8)
    y, x = (fh - g.shape[0]) // 2, (fw - g.shape[1]) // 2
    o[y:y + g.shape[0], x:x + g.shape[1]] = g
    return o, k, x, y


class Pipe:
    def __init__(s, det, cls, check=None, head_thr=-1, body_thr=-1, min_head=-1, cand=-1, scratch_kb=0, persistent_kb=0):
        # keep 16-byte aligned copies alive: TFLM reads the model in place
        s.m = []; s.thr = (head_thr if head_thr >= 0 else .2, body_thr if body_thr >= 0 else .5)      # defaults: pipeline.h
        for p in (det, cls, check):
            if not p: s.m.append(None); continue
            b = open(p, "rb").read(); a = np.zeros(len(b) + 16, np.uint8); o = -a.ctypes.data % 16
            a[o:o + len(b)] = np.frombuffer(b, np.uint8); s.m.append(a[o:o + len(b)])
        assert lib().prey_init(_p(s.m[0]), _p(s.m[2]) if check else None, _p(s.m[1]), _F(head_thr), _F(body_thr), _F(min_head), _F(cand), scratch_kb, persistent_kb), "init failed"

    def __call__(s, g):
        o = np.zeros(18, np.float32)
        assert lib().prey_run(_p(g), g.shape[1], g.shape[0], _p(o))
        return dict(body=o[:4], body_s=o[4], head=o[5:9], head_s=o[9], has=bool(o[10]), logit=float(o[11]), zoom=bool(o[12]), runs=(int(o[13]), int(o[14]), int(o[16])), check=float(o[15]), cat=bool(o[4] >= s.thr[1] or o[17]))


def main():
    """Two questions per picture: is it a cat?  is there something in its mouth?
    A clean cat whose mouth could not be judged does NOT count as passed."""
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("det"); ap.add_argument("cls"); ap.add_argument("--check")
    ap.add_argument("--thr", type=float, default=-.2); ap.add_argument("--head", type=float, default=-1)
    ap.add_argument("--body", type=float, default=-1); ap.add_argument("--min_head", type=float, default=-1)
    ap.add_argument("--size", default="1600x1200"); ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(); fw, fh = map(int, a.size.split("x"))
    P = Pipe(a.det, a.cls, a.check, a.head, a.body, a.min_head, scratch_kb=240, persistent_kb=288)      # same limits as firmware/main/main.cc
    S = collections.defaultdict(list)
    for m in json.load(open(a.manifest)):
        g, k, ox, oy = frame(m["file"], fw, fh); r = P(g); iou = None
        if m.get("head"):
            t = np.array(m["head"]) * k + [ox, oy, ox, oy]; p = r["head"] * [fw, fh, fw, fh]
            i = np.prod(np.clip(np.minimum(t[2:], p[2:]) - np.maximum(t[:2], p[:2]), 0, None))
            iou = i / (np.prod(t[2:] - t[:2]) + np.prod(p[2:] - p[:2]) - i)
        S[m["set"], m.get("view") or ""].append((m["prey"], r, iou))
        if a.verbose:
            print(m["set"], m["file"][-46:], "prey", m["prey"], "| body %.2f head %.2f" % (r["body_s"], r["head_s"]),
                  "logit %.2f" % r["logit"] if r["has"] else "-", "iou %.2f" % iou if iou is not None else "")
    pc = lambda n, d: f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"
    for (n, view), v in sorted(S.items()):
        n = f"{n} {view}".strip()
        cat, no = [x for x in v if x[0] is not None], [x for x in v if x[0] is None]
        prey, clean = [x for x in cat if x[0] == 1], [x for x in cat if x[0] == 0]
        print(f"{n:34s} cat seen {pc(sum(x[1]['cat'] for x in cat), len(cat))} | prey flagged {pc(sum(x[1]['has'] and x[1]['logit'] > a.thr for x in prey), len(prey))}"
              f" | clean passed {pc(sum(x[1]['has'] and x[1]['logit'] <= a.thr for x in clean), len(clean))}, wrongly flagged {sum(x[1]['has'] and x[1]['logit'] > a.thr for x in clean)}"
              f" | empty: false cat {sum(x[1]['cat'] for x in no)}/{len(no)}")


if __name__ == "__main__":
    main()
