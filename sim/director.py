"""Director: decides how each cat comes to the flap, films it, plays the film to the shipped model at the
speed the board can manage, and counts how often the right decision comes before the cat is at the flap.

  director.py film  --out DIR [--only N,N] [--shard i/n]    simulate and render every visit at 5 pictures/s; shipped models on each
  director.py report --out DIR                              firmware Decision class on the pictures the board would grab
  director.py clips --out DIR [--only N,N]                  mp4 with head box, mouth score and decision
  director.py swap / swap-report --out DIR                  same walk, only coat or body shape changed: which one moves the scores?

This tests timing and robustness. It says nothing certain about accuracy on real cats.
Needs PREY_HOST=<host build dir with libtflm.a> (see host/CMakeLists.txt) and TFLM_DIR .
Every picture is judged at three exposures: "real", spread like the real garden night pictures, and 1 stop brighter
and 1.5 stops darker, because the exposure of the real board is not known.
"""
import argparse, collections, ctypes, glob, json, os, subprocess, sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); CORE = ROOT + "/firmware/components/prey_core"
FPS = 5; STEP = 1 / FPS                                             # film grid; every timing below is a multiple of it
START = 3.                                                          # metres: where the motion sensor fires

# ------------------------------------------------------------------ how cats come to the flap
STYLES = ("brisk", "wary", "look around", "from the side", "pause at flap", "hesitate", "straight through")


def plan_for(style, rng):
    """-> plan dict as in INTERFACE: waypoints, speed, stops, look, through. Distances are to the flap."""
    u = rng.uniform; y0 = u(-.12, .12); way = [(-START, y0), (-1.2, y0 * .4), (0., 0.)]; stops, look, through = [], [], False
    if style == "brisk": v = u(1., 1.4); speed = [(3., v)]; through = True                  # never stops
    elif style == "wary": v = u(.4, .6); speed = [(3., v)]; stops = [(u(.9, 1.6), u(.6, 1.4)), (.28, u(1., 2.))]
    elif style == "look around":
        v = u(.6, .9); d = u(.8, 1.7); s = u(1.2, 2.2); speed = [(3., v)]; stops = [(d, s), (.30, u(.6, 1.4))]
        t = (START - d) / v; k = rng.choice([-1, 1]); look = [(t, t + s * .45, k * u(.6, 1.), 0.), (t + s * .5, t + s * .9, -k * u(.4, .9), u(-.2, .2))]
    elif style == "from the side":
        v = u(.6, 1.1); k = rng.choice([-1, 1]); a = np.deg2rad(u(20, 38)); d = u(.8, 1.1)
        way = [(-d - (START - d) * np.cos(a), k * (START - d) * np.sin(a)), (-d, 0.), (0., 0.)]; speed = [(3., v)]; stops = [(.30, u(.5, 1.4))]
    elif style == "pause at flap": v = u(.6, 1.); speed = [(3., v)]; stops = [(.26, u(2.2, 3.5))]
    elif style == "hesitate": v = u(.6, 1.); speed = [(3., v), (1.4, v * .5), (.6, v * .6)]; stops = [(u(1., 1.4), u(.6, 1.2)), (u(.5, .7), u(.8, 1.8)), (.28, u(.5, 1.))]
    else: v = u(.6, 1.); speed = [(3., v)]; through = True
    r = lambda q: [tuple(round(float(x), 3) for x in p) for p in q]
    return dict(waypoints=r(way), speed=r(speed), stops=r(stops), look=r(look), through=through)


# ------------------------------------------------------------------ the firmware, on this PC
SHIM = r'''
#include <cstdlib>
#include "decision.h"
#include "pipeline.h"
extern "C" {
void* sim_pipe(const uint8_t* det, const uint8_t* chk, const uint8_t* cls, int mirror) {
  const size_t ss = 240 * 1024, ps = 288 * 1024;       // as in firmware/main/main.cc
  prey::PipelineConfig c; c.mirror = mirror; auto* p = new prey::Pipeline();
  return p->Init(det, chk, cls, (uint8_t*)aligned_alloc(16, ss), ss, (uint8_t*)aligned_alloc(16, ps), ps, c) ? p : nullptr;
}
int sim_run(void* p, const uint8_t* img, int w, int h, float* o) {
  prey::FrameResult r; if (!((prey::Pipeline*)p)->Run({img, w, h, w}, &r)) return 0;
  const prey::Box* b[2] = {&r.body, &r.head};
  for (int i = 0; i < 2; ++i) { *o++ = b[i]->x0; *o++ = b[i]->y0; *o++ = b[i]->x1; *o++ = b[i]->y1; *o++ = b[i]->score; }
  *o++ = r.has_body; *o++ = r.has_head; *o++ = r.has_logit; *o++ = r.prey_logit; *o = r.zoomed; return 1;
}
void sim_mouth(const float* b, int w, int h, float* o) { prey::MouthRegion({b[0], b[1], b[2], b[3], 1.f}, w, h, o, o + 1, o + 2, o + 3); }
void* sim_decision() { return new prey::Decision(prey::DecisionConfig{}); }
int sim_update(void* d, unsigned ms, int cat, int has, float logit, float* mean) {
  auto* q = (prey::Decision*)d; const int v = (int)q->Update(ms, cat, has, logit); *mean = q->mean_logit(); return v; }
void sim_free(void* d) { delete (prey::Decision*)d; }
}'''
VERDICT = ("no cat", "undecided", "clear", "prey")
_L = None


def lib(out):
    global _L
    if _L is None:
        so = f"{out}/simlib.so"; src = [f"{CORE}/src/{f}.cc" for f in ("image_ops", "decision", "pipeline")]
        if not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(f) for f in src + glob.glob(CORE + "/include/*.h")):
            T = os.environ["TFLM_DIR"]; open(out + "/simlib.cc", "w").write(SHIM); inc = [f"-I{T}"] + [f"-I{T}/third_party/{x}" for x in ("flatbuffers/include", "gemmlowp", "kissfft", "ruy")]
            tmp = f"{so}.{os.getpid()}"
            subprocess.run(["g++", "-std=c++17", "-O2", "-w", "-fPIC", "-shared", "-fno-rtti", "-DTF_LITE_STATIC_MEMORY", f"-I{CORE}/include", *inc, out + "/simlib.cc", *src, "-o", tmp, "-Wl,--gc-sections", os.environ["PREY_HOST"] + "/libtflm.a"], check=True); os.replace(tmp, so)
        _L = ctypes.CDLL(so); _L.sim_pipe.restype = _L.sim_decision.restype = ctypes.c_void_p
    return _L


ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)


class Model:
    def __init__(s, out, mirror=True):
        s.L = lib(out); s.keep = []
        for n in ("detector", "check", "prey"):
            b = np.fromfile(f"{CORE}/models/{n}.tflite", np.uint8); a = np.zeros(len(b) + 16, np.uint8); o = -a.ctypes.data % 16; a[o:o + len(b)] = b; s.keep.append(a[o:o + len(b)])
        s.p = s.L.sim_pipe(ptr(s.keep[0]), ptr(s.keep[1]), ptr(s.keep[2]), int(mirror)); assert s.p

    def __call__(s, g):
        g = np.ascontiguousarray(g); o = np.zeros(15, np.float32); assert s.L.sim_run(ctypes.c_void_p(s.p), ptr(g), g.shape[1], g.shape[0], ptr(o))
        return dict(head=[round(float(v), 4) for v in o[5:9]], head_s=round(float(o[9]), 3), body_s=round(float(o[4]), 3), cat=bool(o[10] or o[11]), has=bool(o[12]), logit=round(float(o[13]), 3), zoom=bool(o[14]))

    def crop(s, g, head):
        o = np.zeros(4, np.float32); s.L.sim_mouth(ptr(np.array(head, np.float32)), g.shape[1], g.shape[0], ptr(o)); a, b, c, d = o
        return cv2.warpAffine(g, np.float32([[128 / (c - a), 0, -a * 128 / (c - a)], [0, 128 / (d - b), -b * 128 / (d - b)]]), (128, 128), flags=cv2.INTER_AREA)


# ------------------------------------------------------------------ what the board gets to see
def play(L, frames, when, cost):
    """frames[k] = model result at k * STEP. when: 'loop' (grab, judge, grab...) or ('burst', n, gap).
    cost(result) = seconds the board needs for that picture (an estimate). Yields one row per start phase."""
    N = len(frames); mean = ctypes.c_float()
    for ph in range(max(1, round(cost(None) * FPS))):
        d = ctypes.c_void_p(L.sim_decision()); log, t = [], ph

        def judge(k, done):
            r = frames[k]; v = L.sim_update(d, int(done * STEP * 1000), int(r["cat"]), int(r["has"]), ctypes.c_float(r["logit"]), ctypes.byref(mean)); log.append((k, done, v, mean.value))
        while t < N:
            c = max(1, round(cost(frames[t]) * FPS)); judge(t, t + c)
            if when != "loop" and frames[t]["has"]:                 # first readable mouth: n more are filmed while it is judged, then judged
                q = [t + (i + 1) * round(when[2] * FPS) for i in range(when[1])]; q = [k for k in q if k < N]; done = max([t + c] + q[-1:])
                for k in q: done += max(1, round(cost(frames[k]) * FPS)); judge(k, done)
                t = done
            else: t += c
        L.sim_free(d); yield log


def fixed(p): return lambda r: p


def adaptive(looks):
    """My estimate for the board: .4 s to find a sure head, .8 s when it has to look again, .4 s per look at the mouth."""
    return lambda r: .8 if r is None else (.4 if r["has"] and not r["zoom"] else .8) + (.4 * looks if r["has"] else 0)


# name -> (which model results, mode, cost)
TIMINGS = {"every picture (upper limit)": ("m", "loop", fixed(STEP)), "0.8 s": ("m", "loop", fixed(.8)), "1.2 s": ("m", "loop", fixed(1.2)), "1.6 s": ("m", "loop", fixed(1.6)),
           "estimated board": ("m", "loop", adaptive(2)), "estimated board, no mirror": ("s", "loop", adaptive(1)), "no mirror 0.8 s": ("s", "loop", fixed(.8)), "no mirror 1.2 s": ("s", "loop", fixed(1.2)),
           "burst of 3 then judge": ("m", ("burst", 3, .2), adaptive(2)), "burst of 6 then judge": ("m", ("burst", 6, .2), adaptive(2))}


# ------------------------------------------------------------------ shot list
def visits(seed=7):
    """Every cat comes twice in the same place, in the same manner: with prey and without. Then a few cats with something
    harmless at the mouth, then empty scenes. Three visits in four are at night."""
    from cat import CATS
    from prey import KINDS, random_prey
    from scene import EMPTY, SCENES
    cats = list(CATS.items()) if isinstance(CATS, dict) else [(c.get("name", f"cat{i:02d}"), c) for i, c in enumerate(CATS)]
    rng = np.random.default_rng(seed); night = [k for k, v in SCENES.items() if v["light"] == "ir"]; day = [k for k in SCENES if k not in night]; fake = [k for k, v in KINDS.items() if not v["prey"]]
    rng.shuffle(night); rng.shuffle(day); out = []
    for i, (name, c) in enumerate(cats):
        sc = day[(i // 4) % len(day)] if i % 4 == 3 else night[(i - i // 4) % len(night)]; pl = plan_for(STYLES[i % len(STYLES)], rng); sd = int(rng.integers(1 << 30))
        p = random_prey(rng)                                        # natural mix: mostly mice and voles, often half hidden
        base = dict(cat=name, group=c.get("group", "mixed"), scene=sc, light=SCENES[sc]["light"], style=STYLES[i % len(STYLES)], plan=pl, seed=sd)
        out += [base | dict(id=f"v{i:02d}p", truth="prey", item=p), base | dict(id=f"v{i:02d}c", truth="clean", item=None)]
        if fake and i < 2 * len(fake): out.append(base | dict(id=f"v{i:02d}h", truth="harmless", item=random_prey(rng, fake[i % len(fake)], prey=False)))
    for i, k in enumerate(("rat", "big_rat", "small_bird", "large_bird", "frog", "lizard", "shrew")):       # coverage of rare prey, reported apart
        b = next(v for v in out if v["id"] == f"v{(3 * i + 1) % len(cats):02d}c"); out.append(b | dict(id=f"x{i:02d}", truth="forced", item=random_prey(rng, k)))
    return out + [dict(id=f"e{i:02d}", truth="empty", scene=s, light=v["light"], cat=None, item=None) for i, (s, v) in enumerate(EMPTY.items())], dict(cats)


EXPOSURES = dict(real=0., darker=-1.5, brighter=1.)                           # stops, on top of scene.vary()


def film(v, cats, out, scale=1., spp=10, limit=None):
    """One visit -> DIR/<id>/NNN_<exposure>.jpg at 5 pictures/s, and truth.json with the model's scores."""
    import bpy, scene, physics
    d = f"{out}/{v['id']}"; os.makedirs(d, exist_ok=True); rng = np.random.default_rng(sum(map(ord, v["id"])))
    if os.path.exists(d + "/truth.json"): return
    M = dict(m=Model(out), s=Model(out, False)); luck = scene.vary(np.random.default_rng(v.get("seed", 1) + 5), v["light"]); bright = v["light"] in ("day", "sun")      # the same for the pair with and without prey

    if bright: luck["ev"] = 0.; spp = min(spp, 3)              # daylight: exposure hardly misses; fewer samples look the same and take a third of the time

    def shoot(L, s, k, f=None):
        r = {}
        for e, o in EXPOSURES.items():
            i = {}; g = scene.sensor(L, s, rng, f, 64., info=i, **(luck | dict(ev=luck["ev"] + o * (.4 if bright else 1)))); r[e] = {n: q(g) for n, q in M.items()} | {a: round(float(b), 2) for a, b in i.items()}; cv2.imwrite(f"{d}/{k:03d}_{e}.jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 93])
        return r
    if v["truth"] == "empty":
        s = scene.EMPTY[v["scene"]]; scene.make_scene(s); L = scene.render(s, None, scale)
        return json.dump(dict(v, frames=[dict(k=k, seen=shoot(L, s, k)) for k in range(4)]), open(d + "/truth.json", "w"))
    import cat, prey
    c = cats[v["cat"]]; ir = v["light"] in ("ir", "dusk"); s = scene.SCENES[v["scene"]]; tr, B, P = physics.simulate(c, v["item"], v["plan"], v["seed"])
    scene.make_scene(s); had = set(bpy.data.objects); ob = cat.build_cat(c, B, light="ir" if ir else "day"); pr = prey.build_prey(v["item"], P, v["light"]) if v["item"] else None
    objs = [o for o in bpy.data.objects if o not in had]; T = []; names = tr["names"]; sel = [i for i, n in enumerate(names) if n not in ("world",) and not n.startswith("tail")]; hb, jb = names.index("head"), names.index("jaw"); px = lambda q: [[None if np.isnan(a) else round(float(a), 1) for a in w] for w in scene.project(np.array(q, float), s)]; hc = np.array([.018, 0, .012]) * c.get("size", 1.)
    for k in range(int(tr["t"][-1] * FPS) + 1):
        i = min(int(round(k * STEP / .008)), len(tr["t"]) - 2)
        if tr["left"][i] < .06: break                               # nose at the flap: nothing left to decide
        if limit is not None and k not in limit: continue
        cat.pose_cat(ob, tr, i, look_at=(0, 0, s["cam_z"])); pr and prey.pose_prey(pr, tr, i); f = scene.flow_from_points(tr["pos"][max(0, i - 4)][sel].astype(float), tr["pos"][min(i + 4, len(tr["pos"]) - 1)][sel].astype(float), s)      # over 64 ms, about one exposure
        thru = 0.
        for n in P:                                                 # share of the prey inside the chest (nothing stops it in the physics)
            q = tr["quat"][i][names.index(n)]; m = prey.quat_mat(q) @ ((P[n][2] - P[n][1]) / 2) + tr["pos"][i][names.index(n)]; Rc = prey.quat_mat(tr["quat"][i][names.index("chest")]); m = Rc.T @ (m - tr["pos"][i][names.index("chest")]) / c.get("size", 1.)
            thru += P[n][4] * (m[0] < .085 and np.hypot(m[1], m[2]) < .04)
        thru = round(float(thru / max(1e-9, sum(w[4] for w in P.values()))), 2)
        seen = shoot(scene.render(s, None, scale, objs, spp), s, k, f)
        q = tr["quat"][i][hb]; R = prey.quat_mat(q); hd = R @ hc + tr["pos"][i][hb]; r = .046 * c.get("size", 1.) * c.get("head_w", 1.); e = scene.project(np.array([hd, hd + [0, r, 0], hd - [0, r, 0]]), s)
        T.append(dict(k=k, left=round(float(tr["left"][i]), 3), speed=round(float(tr["speed"][i]), 2), head=[round(float(x), 1) for x in e[0]], head_px=round(float(abs(e[1, 0] - e[2, 0])), 1), yaw=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 1), mouth=px([tr["pos"][i][jb] + prey.quat_mat(tr["quat"][i][jb]) @ (B["jaw"][2] - B["jaw"][1])])[0], prey={n: px([tr["pos"][i][names.index(n)]])[0] for n in P}, through_chest=thru, seen=seen))
    json.dump(dict(v, stats=tr["stats"], frames=T), open(d + "/truth.json", "w"))


# ------------------------------------------------------------------ counting
AT_FLAP = .35                                                       # nose this close: the cat is at the flap


def outcome(L, v, exposure, timing):
    """One row per start phase: what the board had decided when the cat got to the flap, and when it would go in."""
    which, mode, cost = TIMINGS[timing]; F = v["frames"]; R = [f["seen"][exposure][which] for f in F]; left = np.array([f["left"] for f in F]); N = len(F)
    at = int(np.argmax(left <= AT_FLAP)) if (left <= AT_FLAP).any() else N; rows = []; good = 3 if v["truth"] in ("prey", "forced") else 2
    for log in play(L, R, mode, cost):
        w = lambda T: next((x[2] for x in reversed(log) if x[1] <= T), 0); hit = next((x for x in log if x[2] == good and x[1] <= N), None)
        rows.append(dict(at=VERDICT[w(at)], enter=VERDICT[w(N)], good=VERDICT[good], views=sum(R[x[0]]["has"] for x in log if x[1] <= N), views_at=sum(R[x[0]]["has"] for x in log if x[1] <= at),
                         cat=any(R[x[0]]["cat"] for x in log), when=float(left[min(hit[1], N - 1)]) if hit else None))
    return rows


def timing_only(L, V, real, e, draws=30, seed=0):
    """When and how often a mouth is readable comes from the film, the mouth SCORES from real held-out pictures. Two extremes:
    every picture of a visit scored independently (too rosy) or one real score for the whole visit (too gloomy)."""
    Q = [q for q in json.load(open(real)).values() if q["m"]["has"]]; pool = {y: [(q["m"]["logit"], q["s"]["logit"]) for q in Q if q["prey"] == y] for y in (0, 1)}; rng = np.random.default_rng(seed); T = {}
    print(f"\n=== timing from the film, mouth scores from {len(pool[1])} real prey and {len(pool[0])} real clean pictures; exposure {e}; averages over {draws} draws")
    for tr, y in (("prey", 1), ("clean", 0)):
        S = [v for v in V if v["truth"] == tr]
        for thru in (None, True, False):
            U = [v for v in S if thru is None or v["plan"]["through"] == thru]; name = {None: "all", True: "never stops", False: "stops on the way"}[thru]
            for t in TIMINGS:
                r = {}
                for kind in ("independent", "one score"):
                    z = collections.Counter()
                    for v in U:
                        for _ in range(draws):
                            k = rng.integers(len(pool[y]), size=len(v["frames"])) if kind == "independent" else np.full(len(v["frames"]), rng.integers(len(pool[y]))); F = [f | dict(seen={e: {m: dict(f["seen"][e][m], logit=pool[y][j][n]) for n, m in enumerate("ms")}}) for f, j in zip(v["frames"], k)]
                            R = outcome(L, v | dict(frames=F), e, t); w = 1 / len(R) / draws
                            for q in R: z["at"] += w * (q["at"] == q["good"]); z["in"] += w * (q["enter"] == q["good"]); z["wrong"] += w * (q["enter"] == ("clear" if y else "prey"))
                    r[kind] = {a: round(b, 1) for a, b in z.items()}
                T[f"{e}|{tr}|{name}|{t}"] = dict(n=len(U), **r); g = lambda a: "-".join(f"{x:.1f}" for x in sorted(r[k].get(a, 0) for k in r)); print(f"{tr:5s} {name:17s} {t:30s} right: at flap {g('at'):>9s}, going in {g('in'):>9s} of {len(U):<3d} wrong {g('wrong')}")
    return T


def on_head(f, r):
    """Is the box that was judged really on the cat's head?"""
    h = r["head"]; x, y = (h[0] + h[2]) * 800, (h[1] + h[3]) * 600; return np.hypot(x - f["head"][0], y - f["head"][1]) < max(20, .9 * f["head_px"])


# ------------------------------------------------------------------ does the model go by coat or by shape?
def coat_swap(out, shard=(0, 1), dist=(1.5, 1., .5), place="decking_night"):
    """Every body shape in every coat with nothing, dark or pale prey: same walk, place, light, exposure and seed."""
    import bpy, cat, physics, prey, scene
    SH = dict(slim=dict(build=.75, chest_w=.82, fur=.009, ruff=.6, cheeks=0., head_w=.92), average={}, stout=dict(build=1.45, chest_w=1.3, cheeks=1., head_w=1.1, fur=.014), longhair=dict(fur=.036, ruff=1.6, cheeks=.6))
    CO = dict(black=cat._BLACK, white=cat._WHITE, tabby={}, white_chin=cat._TUX | dict(chin_light=1.), dark_chin=dict(chin_light=0.)); IT = dict(clean=None, dark=prey.spec("mouse", "middle", "dark", seed=3), pale=prey.spec("mouse", "middle", "pale", seed=3))
    s = scene.SCENES[place]; plan = dict(waypoints=[(-START, 0.), (0., 0.)], speed=[(3., .6)], stops=[(.28, .2)], look=[], through=False); M = Model(out); jobs = [(a, b, c) for a in SH for b in CO for c in IT][shard[0]::shard[1]]
    for a, b, k in jobs:
        f = f"{out}/swap_{a}_{b}_{k}"
        if os.path.exists(f + ".json"): continue
        c = CO[b] | SH[a] | dict(restless=0., seed=2); tr, B, P = physics.simulate(c, IT[k], plan, 4); scene.make_scene(s); had = set(bpy.data.objects); ob = cat.build_cat(c, B, light="ir"); pr = prey.build_prey(IT[k], P, "ir") if k != "clean" else None; objs = [o for o in bpy.data.objects if o not in had]; R = []
        for d in dist:
            i = int(np.argmax(tr["left"] <= d)); cat.pose_cat(ob, tr, i, look_at=(0, 0, s["cam_z"])); pr and prey.pose_prey(pr, tr, i); L = scene.render(s, None, 1., objs, 10); g = scene.sensor(L, s, np.random.default_rng(1)); cv2.imwrite(f"{f}_{d}.jpg", g); q = M(g)
            hb = tr["names"].index("head"); h = scene.project([tr["pos"][i][hb] + [.018, 0, .012]], s)[0]; R.append(dict(shape=a, coat=b, item=k, dist=d, head=h.round(1).tolist(), head_px=.092 / (d + .05) * 530, seen=q))
        json.dump(R, open(f + ".json", "w")); print("done", a, b, k, flush=True)


def swap_report(out):
    A = [r for f in glob.glob(out + "/swap_*.json") for r in json.load(open(f))]; ok = [r for r in A if r["seen"]["has"] and on_head(r, r["seen"])]; print(f"{len(A)} pictures, mouth judged in {len(ok)}"); T = dict(pictures=len(A), judged=len(ok))
    for w, keep in (("coat", "shape"), ("shape", "coat")):
        for key, name in (("logit", "mouth"), ("head_s", "head")):
            G = collections.defaultdict(list); [G[r[keep], r["item"], r["dist"]].append(r) for r in (ok if key == "logit" else A)]; G = [g for g in G.values() if len(g) > 2]; sp = [np.ptp([r["seen"][key] for r in g]) for g in G]; sd = [np.std([r["seen"][key] for r in g]) for g in G]; fl = sum(len({r["seen"]["logit"] > -.2 for r in g}) > 1 for g in G) if key == "logit" else None
            T[f"{name} score when only the {w} changes"] = z = dict(groups=len(G), mean_range=round(float(np.mean(sp)), 2), mean_sd=round(float(np.mean(sd)), 2), groups_where_verdict_changes=fl); print(f"{name} score when only the {w} changes:", z)
    for w in ("coat", "shape", "dist"):
        for v in sorted({r[w] for r in A}, key=str):
            z = {}
            for it in ("clean", "dark", "pale"): q = [r for r in A if r[w] == v and r["item"] == it]; j = [r for r in q if r in ok]; z[it] = dict(pictures=len(q), judged=len(j), flagged=sum(r["seen"]["logit"] > -.2 for r in j), median_mouth=round(float(np.median([r["seen"]["logit"] for r in j])), 2) if j else None)
            T[f"{w}={v}"] = z; print(f"{w}={v}", z)
    json.dump(dict(tables=T, pictures=A), open(out + "/coat_swap.json", "w"))


def load(out, pat="*"): return [json.load(open(f)) for f in sorted(glob.glob(f"{out}/{pat}/truth.json"))]


def report(out, real=None):
    L = lib(out); V = load(out, "[vex][0-9]*"); E = [v for v in V if v["truth"] == "empty"]; V = [v for v in V if v["truth"] != "empty"]; T = {}; res = dict(note="simulated film; tests timing and robustness, not accuracy on real cats", tables=T)
    print(f"{sum(v['truth'] == 'prey' for v in V)} prey visits, {sum(v['truth'] == 'clean' for v in V)} clean, {sum(v['truth'] == 'harmless' for v in V)} harmless item, {sum(v['truth'] == 'forced' for v in V)} rare prey, {len(E)} empty scenes")
    print("Each visit is played once for every moment the first picture could fall; the counts are averages over those.\n")

    def line(name, S, e, t):
        o = [outcome(L, v, e, t) for v in S]; q = lambda f: float(sum(np.mean([f(r) for r in R]) for R in o)); n = len(o); d = [r["when"] for R in o for r in R if r["when"] is not None]; wrong = "clear" if S[0]["truth"] in ("prey", "forced") else "prey"
        z = dict(n=n, at_flap=q(lambda r: r["at"] == r["good"]), going_in=q(lambda r: r["enter"] == r["good"]), wrong=q(lambda r: r["enter"] == wrong), undecided=q(lambda r: r["enter"] in ("undecided", "no cat")), cat=q(lambda r: r["cat"]), views_at=q(lambda r: r["views_at"]) / n, views=q(lambda r: r["views"]) / n, dist=float(np.median(d)) if d else None)
        print(f"{name:42s} right: at flap {z['at_flap']:4.1f}, going in {z['going_in']:4.1f} of {n:<3d} wrong {z['wrong']:4.1f} undecided {z['undecided']:4.1f} | cat found {z['cat']:4.1f} | mouth views {z['views_at']:.1f}, {z['views']:.1f} | right from {'%.2f m' % z['dist'] if d else '-'}"); return z
    for e in EXPOSURES:
        for tr in ("prey", "clean", "harmless", "forced"):
            S = [v for v in V if v["truth"] == tr]
            if not S: continue
            print(f"--- {tr} visits, exposure {e}")
            for t in TIMINGS: T[f"{e}|{tr}|{t}"] = line(t, S, e, t)
    print("\n=== breakdown at the estimated board speed")
    speed = lambda v: (lambda s: "under .7 m/s" if s < .7 else ".7 to 1 m/s" if s < 1 else "1 m/s and more")(max(b for _, b in v["plan"]["speed"]))
    by = dict(cats=lambda v: v["group"], stops=lambda v: "walks straight in" if v["plan"]["through"] else "stops on the way", manner=lambda v: v["style"], light=lambda v: "night" if v["light"] == "ir" else "day/dusk", speed=speed, prey=lambda v: v["item"]["kind"] if v["item"] else None)
    for e in EXPOSURES:
        for tr in ("prey", "clean"):
            S = [v for v in V if v["truth"] == tr]
            for nm, f in by.items():
                for k in sorted({f(v) for v in S} - {None}): T[f"{e}|{tr}|{nm}={k}"] = line(f"{e} {tr}: {k}", [v for v in S if f(v) == k], e, "estimated board")
    f = [x["through_chest"] > .25 for v in V if v["truth"] == "prey" for x in v["frames"]]; T["through_chest"] = dict(pictures=len(f), over_a_quarter=sum(f)); print("prey pictures with over a quarter of the prey inside the chest:", sum(f), "of", len(f))
    print("\n=== single pictures by distance")
    for e in EXPOSURES:
        for a, b in ((0, .35), (.35, .7), (.7, 1.2), (1.2, 2), (2, 3.1)):
            r = {}
            for tr in ("prey", "clean"):
                f = [(x, x["seen"][e]["m"]) for v in V if v["truth"] == tr for x in v["frames"] if a <= x["left"] < b]; j = [y for x, y in f if y["has"] and on_head(x, y)]
                r[tr] = dict(n=len(f), head_judged=len(j), judged_elsewhere=sum(y["has"] and not on_head(x, y) for x, y in f), flagged=sum(y["logit"] > -.2 for y in j), median_mouth=float(np.median([y["logit"] for y in j])) if j else None)
            T[f"{e}|pictures|{a}-{b} m"] = r; print(e, f"{a}-{b} m", r)
        w = [y for v in E for x in v["frames"] for y in [x["seen"][e]["m"]]]
        T[f"{e}|empty"] = z = dict(pictures=len(w), scenes=len(E), false_cat=sum(y["cat"] for y in w), scenes_false_cat=sum(any(x["seen"][e]["m"]["cat"] for x in v["frames"]) for v in E), judged=sum(y["has"] for y in w)); print(e, "empty scenes", z)
        if real:
            Q = [q["m"] for q in json.load(open(real)).values() if q["prey"] == 0]; F = [(x, x["seen"][e]["m"]) for v in V if v["truth"] == "clean" for x in v["frames"] if x["head_px"] >= 28 and abs(x["yaw"]) < 35]; g = [y for x, y in F if y["has"] and on_head(x, y)]; j = [q for q in Q if q["has"]]
            f = lambda A: [round(float(x), 2) for x in np.percentile(A, [50, 10, 90])] if len(A) else None
            T[f"{e}|gap"] = z = dict(real_n=len(Q), real_judged=len(j), sim_n=len(F), sim_judged=len(g), real_head=f([q["head_s"] for q in j]), sim_head=f([q["head_s"] for q in g]), real_mouth=f([q["logit"] for q in j]), sim_mouth=f([q["logit"] for q in g])); print(e, "clean cats, simulated against real (median, p10, p90):", z)
    if real: res["real_mouth_scores"] = timing_only(L, V, real, "real")
    json.dump(res | dict(visits=V + E), open(out + "/results.json", "w"))


# ------------------------------------------------------------------ clips to check the results by eye
def clip(v, out, exposure="real", timing="estimated board"):
    which, mode, cost = TIMINGS[timing]; F = v["frames"]; R = [f["seen"][exposure][which] for f in F]; log = next(play(lib(out), R, mode, cost)); d = f"{out}/{v['id']}"; f = f"{out}/{v['id']}_{exposure}.mp4"; last = None; j = 0
    P = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x600", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", f], stdin=subprocess.PIPE); M = Model(out); ins = np.zeros((480, 480), np.uint8)
    for n, x in enumerate(F):
        g = cv2.imread(f"{d}/{x['k']:03d}_{exposure}.jpg", 0); a = cv2.cvtColor(cv2.resize(g, (800, 600), interpolation=cv2.INTER_AREA), 8); im = np.zeros((600, 1280, 3), np.uint8)
        while j < len(log) and log[j][1] <= n:
            last = log[j]; j += 1
            if R[last[0]]["has"]: ins = cv2.resize(M.crop(cv2.imread(f"{d}/{F[last[0]]['k']:03d}_{exposure}.jpg", 0), R[last[0]]["head"]), (480, 480), interpolation=cv2.INTER_CUBIC)
        if R[n]["head_s"] >= .2: h = R[n]["head"]; cv2.rectangle(a, (int(h[0] * 800), int(h[1] * 600)), (int(h[2] * 800), int(h[3] * 600)), (0, 220, 255), 1)
        im[:, :800] = a; im[:480, 800:] = cv2.cvtColor(ins, 8); vd = VERDICT[last[2]] if last else "waiting"; col = dict(prey=(60, 60, 255), clear=(90, 220, 90)).get(vd, (200, 200, 200)); put = lambda s, y, c=(230, 230, 230), z=.5: cv2.putText(im, s, (808, y), 0, z, c, 1, cv2.LINE_AA)
        put(f"truth: {v['truth']}" + (f" ({v['item']['kind']})" if v["item"] else "") + f"  {v['style']}", 505); put(f"board says: {vd}", 535, col, .8); put(f"last picture judged: mouth {R[last[0]]['logit']:+.2f}, mean {last[3]:+.2f}" if last and R[last[0]]["has"] else "last picture: no mouth judged", 562); put(f"{n * STEP:.1f} s, nose {x['left']:.2f} m away. Simulated.", 588); P.stdin.write(im.tobytes())
    P.stdin.close(); P.wait(); return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("list", "film", "report", "clips", "swap", "swap-report")); ap.add_argument("--out", required=True); ap.add_argument("--only"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--scale", type=float, default=1.); ap.add_argument("--spp", type=int, default=10); ap.add_argument("--exposure", default="real"); ap.add_argument("--real", help="scores of real pictures, to compare")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); pick = lambda v: not a.only or v["id"] in a.only.split(",")
    if a.what in ("list", "film"):
        import time
        S, cats = visits(); i, n = map(int, a.shard.split("/"))
        for v in [v for v in S if pick(v)][i::n]:
            if a.what == "list": print(v["id"], v["truth"], v["cat"], v.get("group"), v["scene"], v.get("style"), v["item"] and v["item"]["kind"]); continue
            t = time.time()
            try: film(v, cats, a.out, a.scale, a.spp); print("done", v["id"], round(time.time() - t), "s", flush=True)
            except Exception as e: print("FAILED", v["id"], repr(e)[:300], flush=True)
    elif a.what == "report": report(a.out, a.real)
    elif a.what == "swap": coat_swap(a.out, tuple(map(int, a.shard.split("/"))))
    elif a.what == "swap-report": swap_report(a.out)
    else: [print(clip(v, a.out, a.exposure)) for v in load(a.out) if pick(v)]
