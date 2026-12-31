"""Things in a cat's mouth: limp, jointed prey that hangs and swings from the jaw, and a few harmless objects.

A prey animal is a set of bones in a plain pose (head +x, back +z). Choosing a grip picks the point between the
teeth; the bones are then re-rooted there and droop under gravity, which gives the rest pose for the physics.
Sizes and masses are real ones (metres, kilograms) and do not grow with the cat.

    p = PREY["mouse_neck"]                         # or random_prey(rng, kind=..., grip=...)
    P = prey_bones(p, cat_size, jaw)               # name -> (parent, joint, end, radius, mass); first body: "pbody"
    prey_joint(p, name)                            # dict(stiffness, damping, limits) of its ball joint, SI, radians
    obj = build_prey(p, P); pose_prey(obj, traj, i); set_light(obj, "ir")
"""
import functools
import numpy as np

V = lambda *a: np.array(a, float)
unit = lambda v: v / max(np.linalg.norm(v), 1e-9)

# L nose to tail base, T tail, D body diameter, M mass; reflectance (day r,g,b ; ~850 nm) of back, belly, bare skin.
# Reflectances are estimates: brown fur, skin and leaves are far brighter under infrared than by day, black feathers are not.
KINDS = dict(
    mouse=dict(fam="mammal", L=.076, T=.072, D=.027, M=.018, ear=.0075, snout=.5, back=((.13, .09, .06), .40), belly=((.40, .36, .31), .60), skin=((.42, .27, .23), .58)),
    vole=dict(fam="mammal", L=.090, T=.035, D=.034, M=.026, ear=.0045, snout=.75, back=((.12, .07, .04), .38), belly=((.30, .27, .22), .52), skin=((.25, .17, .14), .50)),
    shrew=dict(fam="mammal", L=.066, T=.040, D=.021, M=.009, ear=.002, snout=.25, back=((.06, .05, .045), .30), belly=((.35, .33, .30), .55), skin=((.25, .18, .16), .50)),
    rat=dict(fam="mammal", L=.165, T=.140, D=.050, M=.130, ear=.011, snout=.45, back=((.11, .08, .06), .36), belly=((.33, .31, .28), .55), skin=((.36, .26, .23), .55)),
    big_rat=dict(fam="mammal", L=.215, T=.180, D=.064, M=.270, ear=.012, snout=.45, back=((.10, .075, .055), .35), belly=((.30, .28, .25), .52), skin=((.36, .26, .23), .55)),
    small_bird=dict(fam="bird", L=.080, T=.052, D=.044, M=.027, wing=.085, back=((.14, .09, .055), .40), belly=((.38, .34, .29), .60), skin=((.25, .18, .14), .45)),
    large_bird=dict(fam="bird", L=.125, T=.095, D=.068, M=.100, wing=.130, back=((.018, .016, .015), .17), belly=((.022, .02, .018), .19), skin=((.55, .28, .04), .50)),
    frog=dict(fam="frog", L=.072, T=0., D=.036, M=.026, back=((.13, .13, .05), .34), belly=((.50, .48, .36), .55), skin=((.14, .13, .06), .36)),
    lizard=dict(fam="lizard", L=.062, T=.085, D=.013, M=.006, back=((.12, .09, .05), .32), belly=((.35, .30, .14), .50), skin=((.12, .09, .05), .32)),
    # harmless things
    toy=dict(fam="toy", prey=False, L=.070, T=.075, D=.032, M=.012, back=((.45, .45, .45), .72), belly=((.45, .45, .45), .72), skin=((.60, .10, .10), .75)),
    leaf=dict(fam="leaf", prey=False, L=.095, T=.025, D=.055, M=.0025, back=((.22, .12, .03), .55), belly=((.22, .12, .03), .55), skin=((.12, .07, .03), .45)),
    twig=dict(fam="twig", prey=False, L=.170, T=0., D=.007, M=.004, back=((.13, .09, .06), .38), belly=((.13, .09, .06), .38), skin=((.13, .09, .06), .38)),
    collar_tag=dict(fam="tag", prey=False, L=.026, T=0., D=.024, M=.006, back=((.55, .55, .55), .75), belly=((.55, .55, .55), .75), skin=((.3, .3, .3), .4)))
for _v in KINDS.values(): _v.setdefault("prey", True)
VARIANTS = dict(plain=(1., 1.), pale=(1.6, 1.35), dark=(.5, .6))                    # factor on day / infrared reflectance
GRIPS = dict(mammal=("neck", "middle", "tail", "side", "hidden"), bird=("neck", "middle", "wing", "side", "hidden"),
             frog=("neck", "middle", "leg", "hidden"), lizard=("neck", "middle", "tail", "side"), toy=("middle", "tail"), leaf=("tail",), twig=("middle",), tag=("collar",))


def spec(kind, grip, variant="plain", scale=1., side=1, roll=0., tilt=.15, seed=0):
    """side: +1/-1, to which side it hangs; roll: turn about its own long axis; tilt: lean away from hanging straight."""
    assert grip in GRIPS[KINDS[kind]["fam"]], (kind, grip)
    return dict(kind=kind, grip=grip, variant=variant, scale=scale, side=side, roll=roll, tilt=tilt, seed=seed, prey=KINDS[kind]["prey"])


# how often each kind and grip is drawn: chosen so that sizes match the prey boxes of real garden pictures
COMMON = dict(mouse=.40, vole=.18, shrew=.12, rat=.07, big_rat=.02, small_bird=.10, large_bird=.03, frog=.04, lizard=.04)
GRIP_W = dict(neck=.08, middle=.32, side=.10, hidden=.45, tail=.05, wing=.08, leg=.05)


def random_prey(rng, kind=None, grip=None, prey=True):
    ks = [k for k, v in KINDS.items() if v["prey"] == prey]; w = np.array([COMMON.get(k, .25) for k in ks]); kind = kind or rng.choice(ks, p=w / w.sum())
    g = GRIPS[KINDS[kind]["fam"]]; w = np.array([GRIP_W.get(q, 1.) for q in g])
    return spec(str(kind), grip or str(rng.choice(g, p=w / w.sum())), str(rng.choice(list(VARIANTS), p=(.6, .2, .2))), float(rng.uniform(.75, 1.1)), int(rng.choice((-1, 1))),
                float(rng.uniform(-np.pi, np.pi)), float(rng.uniform(0, .35)), int(rng.integers(1 << 30)))


# --- plain-pose bones: name -> [p0, p1, radius, mass, bone it joins at p0, chain, limit (rad)]
def _plain(p):
    K = KINDS[p["kind"]]; k = p["scale"]; L, T, D, M = K["L"] * k, K["T"] * k, K["D"] * k, K["M"] * k ** 3; R = D / 2; B = {}; f = K["fam"]
    def chain(tag, pts, radii, masses, on, lim):
        for i in range(len(pts) - 1): B[f"{tag}{i}"] = [V(*pts[i]), V(*pts[i + 1]), radii[i], masses[i], on if i == 0 else f"{tag}{i - 1}", tag, lim]
    if f in ("mammal", "toy", "frog", "lizard"):
        x = [0, .28 * L, .56 * L, .78 * L, L]
        chain("sp", [(q, 0, 0) for q in x], [R * .9, R, R * .85, R * .6], [M * w for w in (.27, .27, .22, .14)], None, .75 if f != "toy" else .15)
        if T: chain("tl", [(-T * q, 0, 0) for q in (0, .33, .67, 1)], [max(.0012, D * .055)] * 3, [M * w for w in (.012, .007, .004)], "sp0", .9)
        if f != "toy":
            hl, fl = dict(mammal=(.25, .19), frog=(1.45, .50), lizard=(.42, .34))[f]
            for s, y in (("l", 1), ("r", -1)):
                a = V(.13 * L, y * R * .7, -R * .3); d = unit(V(-.25, y * .5, -1)); n = 3 if f == "frog" else 2
                chain("h" + s, [a + d * hl * L * q for q in np.linspace(0, 1, n + 1)], [D * .09] * n, [M * .035 / n * (2 if f == "frog" else 1)] * n, "sp0", 1.)
                a = V(.68 * L, y * R * .6, -R * .4); chain("f" + s, [a, a + unit(V(.35, y * .35, -1)) * fl * L], [D * .06], [M * .012], "sp2", 1.)
    elif f == "bird":
        chain("sp", [(0, 0, 0), (.74 * L, 0, 0), (1.12 * L, 0, .1 * L)], [R, R * .5], [M * .72, M * .10], None, 1.15)
        chain("tl", [(0, 0, 0), (-T, 0, 0)], [.003], [M * .02], "sp0", .35); W = K["wing"] * k
        for s, y in (("l", 1), ("r", -1)):
            a = V(.62 * L, y * R * .8, R * .4); chain("w" + s, [a, a + V(-.30, y * .24, 0) * W, a + V(-.95, y * .42, -.05) * W], [.005, .003], [M * .04, M * .025], "sp0", 1.2)
            a = V(.12 * L, y * R * .4, -R * .7); chain("h" + s, [a, a + V(-.25, y * .1, -.45) * L], [.0014 * k], [M * .012], "sp0", 1.)
    elif f == "leaf": chain("sp", [(0, 0, 0), (L * .5, 0, 0), (L, 0, 0)], [.002] * 2, [M * .5] * 2, None, .4); chain("tl", [(0, 0, 0), (-T, 0, 0)], [.001], [M * .1], "sp0", .3)
    elif f == "twig": chain("sp", [(0, 0, 0), (L, 0, 0)], [R], [M], None, .3)
    elif f == "tag": chain("sp", [(0, 0, 0), (L, 0, 0)], [.0015], [M], None, .9)
    return B, L, T, D, K


def _grip(p, B, L, T, D):
    """Bone and point held in the teeth."""
    g = p["grip"]; f = KINDS[p["kind"]]["fam"]
    if g == "neck": return ("sp2", V(.76 * L, 0, 0)) if f != "bird" else ("sp0", V(.74 * L, 0, 0))
    if g == "middle": return ("sp1", V(.47 * L, 0, 0)) if f not in ("bird", "twig") else ("sp0", V(.45 * L, 0, 0))
    if g == "side": return ("sp2", V(.70 * L, 0, 0)) if f != "bird" else ("sp0", V(.66 * L, 0, 0))
    if g == "hidden": return ("sp1", V(.40 * L, 0, 0)) if f != "bird" else ("sp0", V(.40 * L, 0, 0))
    if g == "tail": return "tl0", B["tl0"][0] * .55 + B["tl0"][1] * .45
    if g == "wing": n = "wl0" if p["side"] > 0 else "wr0"; return n, B[n][1] * .7 + B[n][0] * .3
    if g == "leg": n = "hl0" if p["side"] > 0 else "hr0"; return n, B[n][1].copy()
    return "sp0", V(0, 0, 0)


def _rot(axis, a):
    x, y, z = unit(axis); K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _align(u, v):
    u, v = unit(u), unit(v); c = np.cross(u, v); s = np.linalg.norm(c)
    return _rot(c, np.arctan2(s, u @ v)) if s > 1e-6 else (np.eye(3) if u @ v > 0 else _rot(np.cross(u, V(.3, .5, .8)), np.pi))


@functools.lru_cache(None)
def _rig(key):
    p = dict(key); B, L, T, D, K = _plain(p); gb, g = _grip(p, B, L, T, D); side = p["side"]; f = K["fam"]
    B = {n: list(b) for n, b in B.items()}
    # split the held bone at the teeth, if it bends there; stiff bird bodies and twigs stay whole
    a, b, r, m, on, ch, lim = B[gb]; l = np.linalg.norm(b - a); u = float((g - a) @ (b - a)) / l ** 2; twin = None
    if .12 < u < .88 and not (f == "bird" and ch == "sp") and f != "twig":
        twin = gb + "b"; B[gb] = [a, g, r, m * u, on, ch, lim]; B[twin] = [g, b, r, m * (1 - u), gb, ch, lim]
        for n, q in B.items():
            if q[4] == gb and n != twin and np.linalg.norm(q[0] - b) < np.linalg.norm(q[0] - a) * .8: q[4] = twin
    links = {n: [] for n in B}
    for n, q in B.items():
        if q[4]: links[n].append((q[4], q[0])); links[q[4]].append((n, q[0]))
    # the heavier half of a split bone is the root
    def weight(n, frm): return B[n][3] + sum(weight(m, n) for m, _ in links[n] if m != frm)
    root = gb if not twin or weight(gb, twin) >= weight(twin, gb) else twin
    order, joint, parent = [root], {root: g}, {root: None}
    for n in order:
        for m, at in links[n]:
            if m not in parent: parent[m] = n; joint[m] = at; order.append(m)
    end = {n: max(B[n][:2], key=lambda q: np.linalg.norm(q - joint[n])) for n in B}; free = {n: unit(end[n] - joint[n]) for n in B}
    # how it leaves the mouth
    down = V(0, 0, -1); tl = p["tilt"]; d0 = free[root]
    if p["grip"] == "middle" or f == "twig": want = unit(V(.15, side, -.25 - tl))
    elif p["grip"] == "side": want = unit(V(.25, side, -.25 - tl))
    elif p["grip"] == "hidden": want = unit(V(.75, side * tl, -.75))
    else: want = unit(V(.12, side * tl, -1))
    roll = p["roll"] * (.25 if p["grip"] in ("middle", "side") else 1)
    C = {root: _rot(want, roll) @ _align(d0, want)}
    if p["grip"] in ("middle", "side"):                             # back upwards or forwards, legs dangling
        up = C[root] @ V(0, 0, 1); t = V(.5, 0, .85); t -= want * (t @ want); up -= want * (up @ want); C[root] = _rot(want, roll) @ _align(up, t) @ C[root]
    for n in order[1:]:
        c = C[parent[n]]; d = c @ free[n]; ang = np.arccos(np.clip(unit(d) @ down, -1, 1)); lim = B[n][6]
        C[n] = _rot(np.cross(d, down) if ang > 1e-3 else V(1, 0, 0), min(ang, lim) * .75) @ c
    pos = {root: V(0, 0, 0)}
    for n in order[1:]: q = parent[n]; pos[n] = pos[q] + C[q] @ (joint[n] - joint[q])
    # joints: weak springs and damping, scaled to the weight each joint carries
    J = {}
    for n in order[::-1]:
        S = [n]; [S.append(m) for x in S for m in order if parent[m] == x]
        ms = sum(B[m][3] for m in S); com = sum(B[m][3] * (pos[m] + C[m] @ (end[m] - joint[m]) / 2) for m in S) / ms - pos[n]
        I = sum(B[m][3] * (np.sum((pos[m] + C[m] @ (end[m] - joint[m]) / 2 - pos[n]) ** 2) + np.sum((end[m] - joint[m]) ** 2) / 12 + B[m][2] ** 2 / 2) for m in S)
        G = ms * 9.81 * max(np.linalg.norm(com), .003); firm = n == root
        ks = G * ((3. if p["grip"] in ("side", "hidden", "middle") else dict(tag=.02, twig=4.).get(f, 1.2)) if firm else (.35 if f not in ("toy", "leaf") else 3.))
        J[n] = dict(stiffness=ks, damping=2 * (.30 if firm else .16) * np.sqrt((ks + G) * I), limits=(0., (.9 if p["grip"] in ("tail", "wing", "leg", "collar") else .6) if firm else B[n][6] * 1.15))
    nm = {n: "pbody" if n == root else "p_" + n for n in order}
    return dict(order=order, name=nm, bones={n: dict(parent=parent[n] and nm[parent[n]], pos=pos[n], end=pos[n] + C[n] @ (end[n] - joint[n]), C=C[n], joint=joint[n], p0=B[n][0], p1=B[n][1], r=B[n][2], m=B[n][3], chain=B[n][5]) for n in order},
                joints={nm[n]: J[n] for n in order}, L=L, T=T, D=D, K=K)


rig = lambda p: _rig(tuple(sorted((k, v) for k, v in p.items())))


def anchor(p, s, jaw):
    """Where the teeth (or the collar) hold it. Bulky prey sits in front of the incisors, hidden prey deep in the mouth."""
    g = rig(p); jaw = np.asarray(jaw, float)
    if p["grip"] == "collar": return jaw + V(-.062, 0, -.034) * s
    if p["grip"] == "hidden": return jaw + V(-.010, 0, .007) * s
    r = g["bones"][g["order"][0]]["r"]; deep = max(r - .02, 0) if p["grip"] in ("middle", "side") else 0    # teeth reach only the top of a thick body
    return jaw + V(.7 * min(r, .02), p["side"] * .004 * s, .009 * s - .9 * deep)


def prey_bones(p, s, jaw):
    g = rig(p); o = anchor(p, s, jaw); on = "neck" if p["grip"] == "collar" else "jaw"
    return {g["name"][n]: (b["parent"] or on, o + b["pos"], o + b["end"], b["r"], b["m"]) for n, b in g["bones"].items()}


def prey_joint(p, name): return rig(p)["joints"][name]


def ball_xml(p, name):
    """MuJoCo joint for one prey body (compiler angle in degrees)."""
    j = prey_joint(p, name)
    return f'<joint name="{name}" type="ball" stiffness="{j["stiffness"]:.8f}" damping="{j["damping"]:.9f}" limited="true" range="0 {np.rad2deg(j["limits"][1]):.1f}" armature="{j["damping"] * .002:.10f}"/>'


# --- looks -----------------------------------------------------------------------------------------------------------
class _Mesh:
    def __init__(s): s.v, s.f, s.c, s.w, s.n = [], [], [], [], 0            # vertices, faces, colour (rgb, ir), chain
    def add(s, v, f, c, chain):
        v = np.asarray(v, float); s.f += [tuple(int(i) + s.n for i in q) for q in f]; s.v.append(v); s.c.append(np.broadcast_to(np.asarray(c, float), (len(v), 4)).copy()); s.w += [chain] * len(v); s.n += len(v)


def _tube(pts, rad, n=12, squash=1.):
    """Closed tube along pts; rad per point; returns vertices, faces, and per vertex how far it faces up (+1 back, -1 belly)."""
    pts = np.asarray(pts, float); t = np.gradient(pts, axis=0); vv, up = [], []
    for q, d, r in zip(pts, t, rad):
        d = unit(d); ref = V(0, 0, 1) if abs(d[2]) < .9 else V(1, 0, 0); a = unit(np.cross(ref, d)); b = np.cross(d, a)
        for k in range(n): th = 2 * np.pi * k / n; vv.append(q + r * (np.cos(th) * a + squash * np.sin(th) * b)); up.append(np.sin(th))
    m = len(pts); F = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(m - 1) for k in range(n)]
    return np.array(vv), F + [tuple(range(n))[::-1], tuple((m - 1) * n + k for k in range(n))], np.array(up)


def _geometry(p):
    g = rig(p); K, L, T, D = g["K"], g["L"], g["T"], g["D"]; f = K["fam"]; R = D / 2; rng = np.random.default_rng(p["seed"]); kd, ki = VARIANTS[p["variant"]]; M = _Mesh()
    col = {n: np.r_[np.clip(np.array(K[n][0]) * (kd if n != "skin" else 1), 0, .85), np.clip(K[n][1] * (ki if n != "skin" else 1), .02, .85)] for n in ("back", "belly", "skin")}
    ip = lambda x, xs, ys: np.interp(x, xs, ys)
    def coat(up, edge=-.15, soft=.35): w = np.clip((up - edge) / soft + .5, 0, 1)[:, None]; return col["back"] * w + col["belly"] * (1 - w)
    def tufts(v, up, tail, length, width, count, chain, keep=None):
        i = rng.integers(len(v), size=count); i = i if keep is None else i[keep(v[i])]; c = coat(up)[i] * rng.uniform(.8, 1.2, (len(i), 1)); ax = np.c_[v[i][:, 0], 0 * i, 0 * i]
        o = v[i] - ax; o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-9; b = v[i] + rng.normal(0, 1, (len(i), 3)) * D * .05 - o * length * .1
        d = o * .22 + V(-tail, 0, 0) + rng.normal(0, .16, (len(i), 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); w = np.cross(d, o + .1); w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-9
        l = length * rng.uniform(.6, 1.3, (len(i), 1)); q = np.stack([b - w * width, b + w * width, b + d * l], 1).reshape(-1, 3)
        M.add(q, np.arange(len(q)).reshape(-1, 3), np.repeat(np.clip(c, 0, .9), 3, 0), chain)
    def ball(c, r, colour, chain, sq=(1, 1, 1)):
        t = np.linspace(-1, 1, 7); v, F, _ = _tube([V(x, 0, 0) for x in t], np.sqrt(np.clip(1 - t ** 2, .01, 1)), 8); M.add(v * r * np.array(sq) + c, F, colour, chain)
    dark = np.r_[.01, .01, .01, .03]
    if f in ("mammal", "toy", "lizard", "frog"):
        prof = dict(mammal=([0, .05, .2, .4, .6, .72, .8, .88, .95, 1], [.25, .62, .95, 1, .86, .70, .66, .60, .36 * (.6 + K.get("snout", .5)), .12]),
                    toy=([0, .1, .3, .6, .85, 1], [.4, .85, 1, .85, .5, .12]), lizard=([0, .1, .3, .6, .75, .82, .92, 1], [.45, .7, 1, .95, .6, .75, .62, .2]),
                    frog=([0, .1, .3, .55, .75, .9, 1], [.3, .62, .9, 1, .92, .66, .25]))[f]
        x = np.linspace(0, 1, 34); v, F, up = _tube([V(q * L, 0, 0) for q in x], R * ip(x, *prof), 18, .92 if f != "frog" else .62)
        if f == "mammal": v += rng.normal(0, D * .012, v.shape)                                 # damp, ruffled coat
        c = coat(up); c *= rng.normal(1, .08, (len(c), 1)); M.add(v, F, np.clip(c, 0, .9), "sp")
        if f == "mammal": tufts(v, up, .9, .09 * D + .0025, .0004 + .006 * D, 4500, "sp", lambda q: q[:, 0] < .93 * L)
        hx = .86 * L if f != "frog" else .84 * L
        if f != "toy":
            for y in (1, -1): ball(V(hx + .02 * L, y * R * (.50 if f != "frog" else .62), R * (.22 if f != "frog" else .5)), max(.0011, D * (.05 if f != "frog" else .11)), dark, "sp")
        if K.get("ear"):
            for y in (1, -1): ball(V(.79 * L, y * R * .50, R * .55), K["ear"] * p["scale"], col["skin"] * V(.8, .8, .8, .9), "sp", (.35, .8, 1.))
        if T:
            t = np.linspace(0, 1, 22); r0 = dict(mammal=.055, toy=.04, lizard=.42)[f] * D; v, F, _ = _tube([V(-q * T + .02 * L * (1 - q), 0, 0) for q in t], np.maximum(r0 * (1 - .8 * t), .0006), 8); M.add(v, F, col["skin"], "tl")
        for ch in ("hl", "hr", "fl", "fr"):
            q = [b for b in g["bones"].values() if b["chain"] == ch]
            if not q: continue
            a = min((b["p0"] for b in q), key=lambda z: abs(z[1])); b_ = max((b["p1"] for b in q), key=lambda z: abs(z[1])); t = np.linspace(0, 1, 14); th = D * dict(mammal=.13, frog=.125, lizard=.13)[f] * (1.25 if ch[0] == "h" else .8)
            v, F, _ = _tube([a + (b_ - a) * z for z in t], th * ip(t, [0, .35, .7, .85, 1], [1.2, .9, .42, .40, .32]), 8)
            cc = np.repeat(np.where(t[:, None] < .62, col["back"] if f != "mammal" else (col["back"] + col["belly"]) / 2, col["skin"]), 8, 0); M.add(v, F, cc, ch); d = unit(b_ - a)
            for z in (-.6, -.2, .2, .6):                                                                       # toes
                e = unit(d + z * V(1, 0, 0)) * D * (.20 if f != "frog" else .34); w = unit(np.cross(d, V(1, 0, 0))) * D * .022
                e0 = b_ - d * D * .03; M.add([e0 - w, e0 + w, e0 + e + w * .5, e0 + e - w * .5], [(0, 1, 2, 3)], col["skin"], ch)
        if f == "toy": [ball(V(.70 * L, y * R * .7, R * .6), .009, col["back"] * .8, "sp", (.25, 1, 1)) for y in (1, -1)]
    elif f == "bird":
        x = np.linspace(-.12, 1, 24); v, F, up = _tube([V(q * .84 * L, 0, 0) for q in x], R * ip(x, [-.12, .05, .35, .65, .85, 1], [.12, .6, 1, .98, .62, .45]), 18); M.add(v, F, coat(up), "sp")
        tufts(v, up, 1.1, .17 * D, .035 * D, 2200, "sp"); h = V(1.0 * L, 0, .07 * L); ball(h, R * .50, col["back"], "sp", (1.15, 1, 1))
        v, F, _ = _tube([h + V(q, 0, -.1 * q) for q in np.linspace(R * .45, R * .45 + .17 * L, 5)], R * np.array([.2, .16, .11, .06, .02]), 6); M.add(v, F, col["skin"], "sp")
        for y in (1, -1): ball(h + V(R * .12, y * R * .44, R * .1), D * .05, dark, "sp")
        def feather(a, b, w, c, ch, nrm):
            s = unit(np.cross(b - a, nrm)) * w; M.add([a - s * .5, a + s * .5, a + (b - a) * .8 + s, b, a + (b - a) * .8 - s], [(0, 1, 2, 3, 4)], np.clip(c * rng.uniform(.75, 1.25), 0, .9), ch)
        for i in range(8): z = (i - 3.5) / 3.5; feather(V(.02 * L, z * R * .25, i * .0004), V(-T * (1 - .08 * abs(z)), z * T * .28, i * .0004), T * .07, col["back"], "tl", V(0, 0, 1))
        for s, y in (("wl", 1), ("wr", -1)):
            B0, *_ = _plain(p); a, e, t = B0[s + "0"][0], B0[s + "0"][1], B0[s + "1"][1]; W = K["wing"] * p["scale"]; nr = V(0, 0, 1)
            for i in range(16):
                z = i / 15; o = a + (e - a) * z * 2 if z < .5 else e + (t - e) * (z - .5) * 1.1; d = unit(V(-1, y * ip(z, [0, 1], [-.05, .50]), -.05)); ln = W * ip(z, [0, .5, .8, 1], [.42, .50, .55, .48]); o = o + V(0, 0, .0006 * i)
                feather(o, o + d * ln, W * .055, col["back"] * (1. if i % 3 else .8), s, nr); feather(o + V(0, 0, .002), o + d * ln * .45 + V(0, 0, .002), W * .06, col["back"] * 1.2, s, nr)
            v, F, _ = _tube([a, e, e + (t - e) * .6], [.10 * D, .08 * D, .02 * D], 6); M.add(v, F, col["back"], s)
        for ch, n in (("hl", 1), ("hr", -1)):
            b0 = _plain(p)[0][ch + "0"]; a, b = b0[0], b0[1]; v, F, _ = _tube([a, (a + b) / 2, b], [D * .04, D * .022, D * .02], 6); M.add(v, F, col["skin"], ch)
            for z in (-.5, 0, .5): v, F, _ = _tube([b, b + unit(b - a + z * V(1, 0, 0) * np.linalg.norm(b - a)) * D * .3], [D * .018, D * .008], 5); M.add(v, F, col["skin"], ch)
    elif f == "leaf":
        t = np.linspace(0, 1, 12); w = D / 2 * np.sin(np.pi * t ** .8) ** .8 * rng.uniform(.8, 1.2, 12); v = np.concatenate([[(q * L, z * a, abs(z) * a * .5 + .004 * np.sin(9 * q)) for z in (-1, 0, 1)] for q, a in zip(t, w)])
        M.add(v, [(3 * i + j, 3 * i + j + 1, 3 * i + j + 4, 3 * i + j + 3) for i in range(11) for j in range(2)], col["back"], "sp"); v, F, _ = _tube([V(.3 * L, 0, 0), V(0, 0, 0), V(-T, 0, 0)], [.001] * 3, 5); M.add(v, F, col["skin"], "tl")
    elif f == "twig":
        t = np.linspace(0, 1, 14); v, F, _ = _tube([V(q * L, rng.normal(0, .002), rng.normal(0, .002)) for q in t], R * rng.uniform(.6, 1.1, 14), 7); M.add(v, F, col["back"], "sp"); a = V(.7 * L, 0, 0); v, F, _ = _tube([a, a + V(.03, .025, .01)], [R * .6, R * .3], 6); M.add(v, F, col["back"], "sp")
    else: v, F, _ = _tube([V(L * .55, 0, -.001), V(L * .55, 0, .001)], [D / 2] * 2, 24); M.add(v, F, col["back"], "sp"); v, F, _ = _tube([V(0, 0, 0), V(.12 * L, 0, 0)], [.003] * 2, 8); M.add(v, F, col["skin"], "sp")
    v, c, ch = np.concatenate(M.v), np.concatenate(M.c), np.array(M.w); names = g["order"]; W = np.zeros((len(v), len(names)))
    for j, n in enumerate(names):                                    # smooth skin weights along each chain
        b = g["bones"][n]; d = b["p1"] - b["p0"]; l = np.linalg.norm(d); u = (v - b["p0"]) @ d / l
        out = np.maximum(-u, u - l); W[:, j] = np.where(ch == b["chain"], np.clip(1 - np.maximum(out, 0) / max(.45 * b["r"], .0035), 1e-6 / (1 + np.abs(out) * 1e4), 1), 0)
    return v, M.f, c, W / W.sum(1, keepdims=True)


def _posed(o, pos, Rm):
    """Skinned vertices; pos, Rm per bone in rig order (body origin and rotation from its rest pose)."""
    out = np.zeros_like(o["v"])
    for j, n in enumerate(o["rig"]["order"]):
        b = o["rig"]["bones"][n]; w = o["W"][:, j]; k = w > 0; out[k] += w[k, None] * ((o["v"][k] - b["joint"]) @ (Rm[j] @ b["C"]).T + pos[j])
    return out


def build_prey(p, P, light="ir"):
    """One Blender mesh, in rest pose. P as given by prey_bones."""
    import bpy
    v, f, c, W = _geometry(p); g = rig(p); o = dict(p=p, v=v, W=W, rig=g, names=[g["name"][n] for n in g["order"]]); me = bpy.data.meshes.new("prey")
    x = _posed(o, [np.asarray(P[n][1]) for n in o["names"]], [np.eye(3)] * len(o["names"])); me.from_pydata(x.tolist(), [], f)
    for nm, q in (("day", c[:, :3]), ("ir", np.repeat(c[:, 3:], 3, 1))):
        a = me.color_attributes.new(nm, "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.c_[q, np.ones(len(q))].astype(np.float32).ravel())
    m = bpy.data.materials.new("prey"); m.use_nodes = True; N = m.node_tree.nodes; b = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    wet = g["K"]["fam"] in ("frog", "lizard", "tag"); b.inputs["Roughness"].default_value = .35 if wet else .85; b.inputs["Specular IOR Level"].default_value = .5 if wet else .2
    if g["K"]["fam"] == "tag": b.inputs["Metallic"].default_value = .8
    at = N.new("ShaderNodeAttribute"); at.name = "light"; at.attribute_name = "ir"; m.node_tree.links.new(at.outputs["Color"], b.inputs["Base Color"]); me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [len(q) == 4 for q in f]); ob = bpy.data.objects.new("prey", me); bpy.context.scene.collection.objects.link(ob); ob.pass_index = 2; o["ob"] = ob; set_light(o, light); return o


def set_light(obj, light):
    """"ir" or "dusk" (lamp on): infrared reflectance; "day" or "sun": colours."""
    obj["ob"].data.materials[0].node_tree.nodes["light"].attribute_name = "ir" if light in (True, "ir", "dusk") else "day"


def quat_mat(q):
    w, x, y, z = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_prey(obj, traj, i):
    k = [traj["names"].index(n) for n in obj["names"]]; x = _posed(obj, traj["pos"][i][k].astype(float), [quat_mat(traj["quat"][i][j]) for j in k])
    me = obj["ob"].data; me.vertices.foreach_set("co", x.astype(np.float32).ravel()); me.update(); return x


PREY = {}
for _k, _K in KINDS.items():
    for _j, _g in enumerate(GRIPS[_K["fam"]]): PREY[f"{_k}_{_g}"] = spec(_k, _g, side=1 if _j % 2 else -1, roll=.9 * _j - .8, seed=len(PREY))
