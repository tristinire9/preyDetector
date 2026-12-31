"""Cat appearance: skin mesh, fur, face, eyes, whiskers, collar, coat patterns, for the skeleton of physics.py.

What is physics and what is not
  physics        every hair is a damped spring rooted in the skin: stiffness falls with length, and the hair lags,
                 overshoots and droops with the real accelerations of the bones and gravity (first bending mode only)
  approximation  no hair-hair contact, no hair-prey contact; skin follows the bones by blended weights (no muscles);
                 hair shading uses the skin normal; eye shine is a very bright pupil lit by the lamp
Rest pose: bones(c), cat facing +x, z up, metres. `c` = DEFAULT of physics.py + LOOKS below.
"""
import bpy
import numpy as np

LOOKS = dict(coat="tabby", dark=(.045, .035, .028), base=(.30, .22, .15), light=(.62, .54, .45), white=(.80, .78, .75), stripes=1., stripe_w=1.,
             blaze=0., blaze_shift=0., bib=0., socks=0., belly_white=0., patch=0., second=None, point=0., chin_light=.30, seed=0,
             fur=.016, ruff=1., head_w=1., cheeks=.4, muzzle=1., ear_h=1., ear_w=1., ear_tilt=0., muzzle_w=1., brow=1., eye_gap=1., ear_gap=1., eye=(.45, .42, .08), eye_size=1., lid=.35,
             nose=(.30, .13, .11), shine=5., collar=None, tag=False, ref=None, group="mixed")


# ---------- small helpers
def _unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def _step(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def _mix(a, b, w): return a * (1 - w[:, None]) + np.asarray(b) * w[:, None]


def _noise(p, freq, seed, n=14):
    r = np.random.default_rng(seed); k = _unit(r.normal(size=(n, 3))) * freq * r.uniform(.6, 1.6, (n, 1))
    return np.sin(p @ k.T + r.uniform(0, 6.28, n)).sum(1) / np.sqrt(n / 2)


def _ell(p, c, r):
    r = np.asarray(r, float); q = (p - c) / r; k = np.linalg.norm(q, axis=-1); g = np.linalg.norm(q / r, axis=-1)
    return k * (k - 1) / np.maximum(g, 1e-6)


def _cap(p, a, b, ra, rb, sq=1.):
    d = b - a; t = np.clip((p - a) @ d / max(d @ d, 1e-9), 0, 1); e = (p - a - t[..., None] * d) * [1, 1 / sq, 1]
    return np.linalg.norm(e, axis=-1) - (ra + (rb - ra) * t)


def _smin(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k / 4


# ---------- shape
def _body_sdf(p, c, B):
    s, w, f = c["size"], c["chest_w"], c["build"] ** .5; J = {n: (a, b) for n, (_, a, b) in B.items()}; v = lambda *a: np.array(a) * s
    d = _ell(p, J["chest"][0] + v(.022, 0, -.014), v(.082, .043 * w * f, .062))
    d = _smin(d, _cap(p, J["belly"][0] + v(0, 0, -.012), J["belly"][1] + v(0, 0, -.010), .052 * s * f, .050 * s * f, w), .05 * s)
    d = _smin(d, _cap(p, J["pelvis"][0] + v(0, 0, -.006), J["pelvis"][1] + v(0, 0, -.012), .049 * s * f, .044 * s, w), .05 * s)
    d = _smin(d, _cap(p, J["neck"][0] + v(-.02, 0, -.012), J["neck"][1] + v(-.004, 0, -.006), .044 * s * f, .0360 * s), .040 * s)
    for i in range(6): d = _smin(d, _cap(p, *J[f"tail{i}"], (.0105 - .0008 * i) * s, (.0097 - .0008 * i) * s), (.012 if i == 0 else .003) * s)
    for l, y in (("l", 1), ("r", -1)):
        for h, r, k in (("f", (.029, .0175, .0165, .0115), .022), ("h", (.038, .024, .021, .0115), .028)):
            j = [J[l + h + q] for q in "123"]; L = _cap(p, j[0][0] - v(0, y * .006, 0), j[0][1], r[0] * s, r[1] * s)
            for x in (_cap(p, *j[1], r[2] * s, r[3] * s), _cap(p, *j[2], .0115 * s, .0115 * s), _ell(p, j[2][1] + v(.007, 0, .002), v(.0195, .0145, .0105))): L = _smin(L, x, .010 * s)
            d = _smin(d, L, k * s)
    return d


def _face(c):
    """Face landmarks in head units (head joint = 0, x forward)."""
    m = .0110 * c["muzzle"]; w = c["muzzle_w"]
    return dict(eye=np.array([.0380, .0172 * c["eye_gap"], .0060]), eye_r=.0098 * c["eye_size"], nose=np.array([.0530 + m, 0, -.0060]), pad=np.array([.0420 + m, .0068 * w, -.0148]), mouth=-.0212, chin=np.array([.0365 + .92 * m, 0, -.0258]))


def _head_sdf(q, c):
    """Wedge: widest just below the ears, flat forehead, narrowing through the cheekbones to a small muzzle."""
    F = _face(c); u = np.stack([q[..., 0], np.abs(q[..., 1]), q[..., 2]], -1); ck, w = c["cheeks"], c["muzzle_w"]
    d = _ell(u, [.002, 0, .008], [.046, .0370, .0300 * c["brow"]])
    d = _smin(d, _ell(u, [.013, .0155, -.0065], [.029, .0200 + .0080 * ck, .0190 + .0055 * ck]), .016)          # cheeks; jowls of a tomcat
    d = _smin(d, _ell(u, [-.008, 0, -.010], [.036, .0265 + .006 * ck, .0230]), .018)
    d = _smin(d, _ell(u, [.037, 0, .000], [.026, .0088, .0095]), .014)                                          # bridge of the nose
    d = _smin(d, _ell(u, [.027, 0, -.0125], [.026, .0205 * w, .0125]), .022)                                    # the muzzle grows out of the cheeks, no overhang
    d = _smin(d, _ell(u, F["pad"] - [.002, 0, 0], [.0115, .0082 * w, .0072]), .014)                             # whisker pads
    d = np.maximum(d, -_ell(u, F["eye"] + [.0085, 0, 0], [.0135, 1.06 * F["eye_r"], .90 * F["eye_r"]]))
    low = _smin(_ell(u, F["chin"] - [.002, 0, 0], [.0100, .0085 * w, .0054]), _ell(u, [.018, 0, -.0205], [.030, .0185 * w, .0095]), .014)
    return _smin(d, low, .0070)


def _march(f, lo, hi, h):
    from skimage.measure import marching_cubes
    ax = [np.arange(l, u + h, h) for l, u in zip(lo, hi)]; V = np.stack([f(g) for g in np.stack(np.meshgrid(*ax, indexing="ij"), -1)])
    v, t, _, _ = marching_cubes(V, 0.); v = v * h + np.asarray(lo); e = h * .5 * np.eye(3)
    n = _unit(np.stack([f(v + e[i]) - f(v - e[i]) for i in range(3)], -1)); tr = v[t]
    if (np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]) * n[t[:, 0]]).sum() < 0: t = t[:, ::-1]
    return v, t, n


def _ear(c, side, nu=13, nv=11):
    """One ear as a curled sheet: points, triangles, normals (towards the back of the ear), height 0..1, across -1..1."""
    u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv), indexing="ij"); H, W = .043 * c["ear_h"], .0245 * c["ear_w"]
    w = W * (1 - v ** 1.5) ** .85 + .0010; a = np.deg2rad(22 + c["ear_tilt"]); yaw = np.deg2rad(24)
    P = np.stack([-.020 * (1 - u * u) * (1 - .75 * v) - .004 * v, u * w, H * v - .012 * u * u * (1 - v) * np.where(u > 0, 1.6, .4)], -1).reshape(-1, 3)
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]); X = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    P = P @ R.T @ X.T + [.002, .0215 * c["ear_gap"], .0245 * c["brow"]]; i = np.arange(nu * nv).reshape(nu, nv)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    if side < 0: P = P * [1, -1, 1]
    N = np.zeros_like(P); fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3): np.add.at(N, T[:, k], fn)
    N = _unit(N)
    if N[:, 0].mean() > 0: N = -N; T = T[:, ::-1]
    return P, T, N, v.reshape(-1), u.reshape(-1)


# ---------- coat
def coat(c, p, part, q=None, v=None):
    """Reflectance (visible light, linear RGB) at rest points p. part: body, head, ear. q: head units. v: height on the ear."""
    s, k, sd, B = c["size"], c["coat"], c["seed"], c["_B"]; base, dark, light = (np.asarray(c[x], float) for x in ("base", "dark", "light"))
    n1, n2 = _noise(p / s, 90, sd), _noise(p / s, 28, sd + 1); col = np.tile(base, (len(p), 1)); hz = B["chest"][1][2]; cx = B["chest"][1][0]; j = .35 * n2 + .15 * n1
    if part == "body":
        leg = _step(p[:, 2], hz - .055 * s, hz - .085 * s); px = B["pelvis"][2][0]; tail = _step(p[:, 0], px - .015 * s, px - .035 * s) * (p[:, 2] > hz - .05 * s)
    if k == "tabby":
        if part == "body":
            w = np.sin(2 * np.pi * (p[:, 0] / (.031 * s) + .55 * n2 + 1.2 * (p[:, 2] - hz) / (.1 * s))) + .35 * n1; back = np.exp(-(p[:, 1] / (.014 * s)) ** 2) * (p[:, 2] > hz)
            r = np.sin(2 * np.pi * (p[:, 2] / (.021 * s) + .30 * n2)) + .3 * n1; t = np.sin(2 * np.pi * np.linalg.norm(p - B["tail0"][1], axis=1) / (.036 * s)) + .4
            fr = _step(p[:, 0] - cx, .035 * s, .055 * s) * (1 - leg); w = w * (1 - fr) + fr * (np.sin(2 * np.pi * ((p[:, 2] + 6 * p[:, 1] ** 2 / s) / (.027 * s) + .30 * n2)) + .3 * n1); z = w * (1 - leg) * (1 - tail) + r * leg + t * tail; m = np.maximum(_step(z, .75 - .5 * c["stripe_w"], 1.15 - .5 * c["stripe_w"]), back) * c["stripes"]
            col = _mix(col, light, _step(p[:, 2], hz - .02 * s, hz - .075 * s) * (1 - leg) * .6); th = _step(p[:, 0] - cx, .030 * s, .050 * s) * _step(np.abs(p[:, 1]), .036 * s, .020 * s) * _step(p[:, 2], hz - .060 * s, hz - .035 * s); col = _mix(col, light, th * .75); col = _mix(col, dark, m * .9 * (1 - .75 * th))      # pale throat
        elif part == "head":
            y = np.abs(q[:, 1]); e = _face(c)["eye"]
            m = _step(q[:, 2], .012, .020) * _step(np.sin(2 * np.pi * (y * (1 + 6 * np.clip(.045 - q[:, 0], 0, .05)) / .0085 + .1)) + .25 * n1, .1, .7) * (y < .034)     # "M"
            line = np.exp(-((q[:, 2] - (e[2] - .003 - .35 * (y - e[1]))) / .0032) ** 2) * _step(y, e[1] + .006, e[1] + .012)
            chk = np.exp(-((q[:, 2] + .012 + .3 * (y - e[1])) / .0030) ** 2) * _step(y, .024, .030)
            side = np.exp(-((y - .0078 - .10 * (q[:, 2] + .004)) / .0019) ** 2) * _step(q[:, 2], -.011, -.006) * _step(q[:, 2], .012, .006) * _step(q[:, 0], .030, .038) * .7; back = _step(q[:, 0], .008, -.008) * _step(np.sin(2 * np.pi * (q[:, 0] / .022 + .2 * n2)) + .2 * n1, .2, .8); m = np.clip(np.maximum.reduce([m, line, chk, side, back * .9]), 0, 1) * c["stripes"]
            col = _mix(col, light, np.exp(-(np.linalg.norm((np.stack([q[:, 0], y, q[:, 2]], 1) - e) * [1, 1, .8], axis=1) / .0135) ** 4) * .75)
            col = _mix(col, light, _step(q[:, 0] - np.abs(q[:, 2] + .014), .034, .046) * .3); pad = np.exp(-((y - .0085) / .0060) ** 2 - ((q[:, 2] + .0145) / .0050) ** 2) * _step(q[:, 0], .034, .044); col = _mix(col, dark, m * .9); col = _mix(col, light, pad * .55)
        else: col = _mix(col, dark, .35 + .3 * _step(v, .6, .95))
        col = col * (1 + .13 * n1[:, None])
    else: col = col * (1 + .05 * n1[:, None])
    if c["second"] is not None: col = _mix(col, c["second"], _step(_noise(p / s, 34, sd + 5) + .5 * n1, .05, .35))          # tortoiseshell / calico
    if c["point"]:                                                                                                        # colourpoint
        m = np.ones(len(p)) if part == "ear" else _step(q[:, 0], .022, .040) if part == "head" else np.maximum(tail, _step(p[:, 2], hz - .10 * s, hz - .15 * s)); col = _mix(col, dark, m * c["point"])
    w = np.zeros(len(p))
    if part == "head":
        y = np.abs(q[:, 1] - .006 * c["blaze_shift"]); mo = _face(c)["mouth"]; w = _step((mo + .001 - q[:, 2]) / .004 + .3 * j, 0, 1) * c["chin_light"] * (.45 if k == "tabby" and not c["blaze"] else 1) * _step(y, .022, .012) * _step(q[:, 0], .012, .024)
        if c["blaze"]:                                                                                                    # inverted V, wide at the muzzle
            b = c["blaze"]; ww = .003 + (.013 + .013 * b) * _step(q[:, 2], .040 * b + .004, -.016) ** 1.2 + .012 * _step(q[:, 2], -.010, -.022) * b
            w = np.maximum(w, _step((ww - y) / .003 + j, -.5, .5) * (q[:, 2] < .040 * b + .006) * _step(q[:, 0], -.004, .006)); w = np.maximum(w, _step(-(q[:, 2] + .020) / .004 + j, -.5, .5) * min(1, 2 * b))
    if part == "body":
        if c["bib"]:                                                                                                      # white chest, seen from the front
            b = c["bib"]; front = (p[:, 0] - cx) / s - .040 + .9 * (hz - .01 * s - p[:, 2]) / s; w = np.maximum(w, _step(front / .012 + j, -.5, .5) * (1 - _step(np.abs(p[:, 1]) / s, .030 * b + .008, .042 * b + .012)) * (p[:, 2] > hz - .10 * s))
        for a, d in ((c["belly_white"], .012), (c["socks"], .008)):
            if a: w = np.maximum(w, _step((hz * a - p[:, 2]) / (d * s) + j, -.5, .5) * (1 - tail))
        if c["patch"]: w = np.maximum(w, _step(_noise(p / s, 20, sd + 9) + .25 * n1, c["patch"] - .1, c["patch"] + .1))      # mostly white with coloured patches
    return np.clip(_mix(col, c["white"], np.clip(w, 0, 1)), .008, .92)


def infrared(rgb):
    """Fur under 850-940 nm: melanin absorbs far less, so contrast shrinks and black fur turns mid-grey."""
    g = .045 + .87 * np.clip(rgb @ [.45, .40, .15], 0, 1) ** .80; return np.repeat(np.clip(g, 0, .9)[:, None], 3, 1)


# ---------- Blender objects
def _attr(d, name, dom, val, typ="FLOAT_VECTOR", key="vector"):
    a = d.attributes.get(name) or d.attributes.new(name, typ, dom); a.data.foreach_set(key, np.asarray(val, np.float32).ravel())


def _mat(name, normal=False, rough=.6, gloss=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); N = t.nodes.new; L = t.links.new
    out = N("ShaderNodeOutputMaterial"); a = N("ShaderNodeAttribute"); a.attribute_name = "col"; d = N("ShaderNodeBsdfDiffuse"); L(a.outputs["Color"], d.inputs["Color"]); last = d
    if normal: n = N("ShaderNodeAttribute"); n.attribute_name = "nrm"; L(n.outputs["Vector"], d.inputs["Normal"])
    if gloss:
        g = N("ShaderNodeBsdfAnisotropic"); g.inputs["Roughness"].default_value = rough; last = N("ShaderNodeMixShader"); last.inputs[0].default_value = gloss; L(d.outputs[0], last.inputs[1]); L(g.outputs[0], last.inputs[2])
    L(last.outputs[0], out.inputs["Surface"]); return m


def _obj(name, data, mat): data.materials.append(mat); o = bpy.data.objects.new(name, data); bpy.context.scene.collection.objects.link(o); return o


def _mesh(name, v, t, mat, smooth=True):
    m = bpy.data.meshes.new(name); m.from_pydata(np.asarray(v).tolist(), [], np.asarray(t).tolist()); m.polygons.foreach_set("use_smooth", [smooth] * len(m.polygons)); return _obj(name, m, mat)


def _hair(name, n, k, mat): h = bpy.data.hair_curves.new(name); h.add_curves([k] * n); return _obj(name, h, mat)


BONE_R = dict(chest=.050, belly=.05, pelvis=.05, neck=.042, head=.04, f1=.022, f2=.014, f3=.011, h1=.032, h2=.016, h3=.011, tail=.010)
def _kind(n): return n[1:] if n[:2] in ("lf", "rf", "lh", "rh") else "tail" if n.startswith("tail") else n


def _sphere(a, r):
    """Unit sphere patch around +x: angles a around the axis, r away from it."""
    A, R = np.meshgrid(np.linspace(0, 2 * np.pi, a, endpoint=False), r, indexing="ij"); I = np.arange(A.size).reshape(A.shape); J = np.roll(I, -1, 0)
    T = np.concatenate([np.stack([I[:, :-1], I[:, 1:], J[:, 1:]], -1).reshape(-1, 3), np.stack([I[:, :-1], J[:, 1:], J[:, :-1]], -1).reshape(-1, 3)])
    return np.stack([np.cos(R), np.sin(R) * np.cos(A), np.sin(R) * np.sin(A)], -1).reshape(-1, 3), T, A.reshape(-1), R.reshape(-1)


def build_cat(c, B, density=1., light="ir"):
    """Make the cat in the current Blender scene. density scales the number of hairs. Returns a handle for pose_cat."""
    from physics import DEFAULT
    c = DEFAULT | LOOKS | c; c["_B"] = B; s = c["size"]; rng = np.random.default_rng(c["seed"] + 77); names = list(B); hs = s * 1.06; hw = np.array([1, c["head_w"], 1.]); n1 = B["head"][1]
    world = lambda q: q * hw * hs + n1; F = _face(c); rigid = lambda b, n: np.tile(np.eye(len(names))[names.index(b)], (n, 1)); parts = []
    # body: marching cubes on the shape above; weights fall off with distance to each bone
    P = np.concatenate([[a, b] for _, a, b in B.values()]); lo, hi = P.min(0) - .07 * s, P.max(0) + .07 * s; hi[0] = n1[0] + .012 * s; lo[2] = -.004
    v, t, n = _march(lambda p: _body_sdf(p, c, B), lo, hi, .0062 * s); D = np.stack([_cap(v, B[m][1], B[m][2], *(2 * [BONE_R.get(_kind(m), .02) * s])) if m != "jaw" else np.full(len(v), 1.) for m in names], 1); D[:, names.index("head")] += .02 * s
    for i, m in enumerate(names):
        if _kind(m)[0] in "fh" and _kind(m)[1:].isdigit(): D[:, i] += .5 * np.clip(-v[:, 1] * (1 if m[0] == "l" else -1), 0, None)
    W = np.exp(-(D - D.min(1, keepdims=True)) / (.007 * s)); W[W < .02] = 0; parts.append(("body", v, t, n, W / W.sum(1, keepdims=True), None, None))
    q, t, n = _march(lambda p: _head_sdf(p, c), [-.052, -.056, -.050], [.078, .056, .054], .0017); jw = (_step(F["mouth"] - q[:, 2], -.0008, .0012) * _step(q[:, 0], .002, .022))[:, None]
    parts.append(("head", world(q), t, _unit(n / hw), rigid("jaw", len(q)) * jw + rigid("head", len(q)) * (1 - jw), q, None))
    for side in (1, -1): q, t, n, ev, eu = _ear(c, side); parts.append(("ear", world(q), t, n, rigid("head", len(q)), q, (ev, eu)))
    skin, wet, eye, fur = _mat("skin"), _mat("wet", gloss=.06, rough=.25), _mat("eye", gloss=.045, rough=.03), _mat("fur", normal=True); H = []
    obj = dict(c=c, names=names, rest=np.array([B[m][1] for m in names]), skins=[], light=light, eyes=[]); add = lambda name, v, t, mat, W, vis, smooth=True: obj["skins"].append(dict(o=_mesh(name, v, t, mat, smooth), v=np.asarray(v), W=W, vis=vis, name=name))
    for part, v, t, n, W, q, ev in parts:
        col = coat(c, v, part, q, ev and ev[0]); bare = np.zeros(len(v)); tri = v[t]; area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2; L0 = c["fur"]
        if part == "head":
            y = np.abs(q[:, 1]); u = np.stack([q[:, 0], y, q[:, 2]], 1); de = np.linalg.norm((u - F["eye"] - [.004, 0, 0]) * [.6, 1, 1.12], axis=1); rim = _step(de, F["eye_r"] * 1.14, F["eye_r"] * 1.02)
            lip = _step(np.abs(q[:, 2] - F["mouth"] - .0012 + .45 * y), .0012, .0004) * _step(q[:, 0], .028, .037) * _step(.0125 * c["muzzle_w"] - y, 0, .005) * .85; phil = _step(y, .0010, .0003) * (q[:, 2] < F["nose"][2]) * (q[:, 2] > F["mouth"]) * (q[:, 0] > .05)
            bare = np.maximum.reduce([rim, lip, phil * .8]); col = _mix(col, (.025, .018, .016), bare); front = _step(q[:, 0], .010, .044)
            ln = (.45 + .55 * (1 - front)) * min(L0, .016) * .8 * (1 - .55 * _step(np.linalg.norm(u - F["nose"], axis=1), .024, .008)); ln += L0 * c["ruff"] * (.30 * _step(y, .026, .040) * _step(q[:, 2], .006, -.012) + .35 * _step(q[:, 0], .006, -.02) * (q[:, 2] < 0))
            flow = u - F["nose"] + [.004, 0, .003]; flow[:, 1] *= np.sign(q[:, 1]); lift = .30; dens = 60e4 * (1 + 1.5 * front)
        elif part == "ear": ln = .0050 + .003 * (ev[0] < .3); flow = np.tile([-.2, 0, 1.], (len(v), 1)); lift = .28; dens = np.full(len(v), 90e4)
        else:
            K = np.array([_kind(m) for m in names])[W.argmax(1)]; low = np.isin(K, ("f2", "f3", "h2", "h3")); tl = K == "tail"; fr = _step(n[:, 0], -.1, .5) * _step(v[:, 2], .09 * s, .14 * s) * ~low * 1.
            lw = np.where(tl, 0, _step(v[:, 2], B["lf1"][1][2] + .005 * s, B["lf1"][2][2] - .01 * s)); ln = (.80 * L0 * (1 - lw) + min(.45 * L0, .010) * lw) * (1 + .5 * c["ruff"] * fr) * np.where(v[:, 2] < .025 * s, .5, 1); flow = np.where(low[:, None], [-.15, 0, -1.], [-1., 0, -.55]); flow = np.where(tl[:, None], _unit(B["tail5"][2] - B["tail0"][1]), flow); flow = np.where((fr > .4)[:, None], [-.25, 0, -1.], flow)
            lift = .24; dens = np.where(low, 26e4, 24e4 * np.sqrt(.016 / L0)) * np.where(v[:, 0] < -.09 * s, .3, 1)          # hind body: fewer hairs, barely seen
        add(part, v, t, skin, W, col)
        if part == "ear":                                                                                               # inner side: pale, thinly haired
            pale = _mix(np.array([.50, .36, .30]) * (.10 + .90 * np.clip(col.mean(1, keepdims=True) * 2.5, 0, 1)), col, _step(np.abs(ev[1]), .72, .92)) * (.45 + .55 * ev[0])[:, None]; add("earin", v - n * .0009 * s, t[:, ::-1], skin, W, pale)
        for inner in ((0, 1) if part == "ear" else (0,)):
            pr = area * dens[t].mean(1) * (1 - bare[t].max(1)) * (.35 if inner else 1); N = int(pr.sum() * density / s ** 1.2); i = rng.choice(len(t), N, p=pr / pr.sum()); b = rng.dirichlet([1, 1, 1], N); T = t[i]; g = lambda A: np.einsum("nk,nk...->n...", b, A[T])
            hn = _unit(g(n)) * (-1 if inner else 1); f = g(flow); f = f - (f * hn).sum(1, keepdims=True) * hn; f = _unit(f + rng.normal(0, .16, f.shape) * np.linalg.norm(f, axis=1, keepdims=True)); hl = np.maximum(g(ln), .002) * s ** .5 * rng.uniform(.65, 1.2, N); hc = g(col); r0 = g(v) + hn * .001 * s * inner
            sn = _unit(hn + 1.1 * _unit(r0 - n1 + np.array([.030, 0, .004]) * hs)) if part == "head" else _unit(hn + np.array([.9, 0, .45]) * g(fr)[:, None]) if part == "body" else hn             # fur scatters light: shading follows the broad form, not every crease
            if inner: hl = hl * np.where((g(np.abs(ev[1])) > .55) & (r0[:, 2] < v[:, 2].min() + .03 * s), 2.6, .6); f = _unit(f + [.5, 0, 0]); hc = _mix(hc, c["light"], np.full(N, .7))
            H.append(dict(root=r0, sn=sn, n=hn, f=f, L=hl, lift=np.full(N, lift), col=np.clip(hc * rng.lognormal(0, .16, (N, 1)), .006, .92), W=g(W).astype(np.float32)))
    h = obj["hair"] = {k: np.concatenate([x[k] for x in H]) for k in H[0]}; N = len(h["L"]); obj["K"] = K = 4; h["o"] = _hair("fur", N, K, fur); h["bend"] = rng.normal(0, .10, (N, 3))
    _attr(h["o"].data, "radius", "POINT", np.array([1, .95, .75, .15]) * (.00021 * s * np.clip(h["L"] / .010, .62, 1.5) * np.where(h["root"][:, 0] < -.09 * s, 1.7, 1))[:, None] / density ** .5, "FLOAT", "value")
    h["w"] = 2 * np.pi * np.clip(22 * (.010 / h["L"]) ** 1.5, 3., 40)                                                      # natural frequency: long hair is soft
    # nose, inside of the mouth
    S, ST, _, _ = _sphere(20, np.linspace(0, np.pi, 12)); nv = S * [.0040, .0056, .0038]; nv[:, 1] *= np.clip(1 + nv[:, 2] / .0065, .35, 1.15); nq = nv + F["nose"] - [.0012, 0, 0]
    nost = np.exp(-(((np.abs(nq[:, 1]) - .0032) / .0014) ** 2 + ((nq[:, 2] - F["nose"][2] + .0012) / .0013) ** 2)); add("nose", world(nq), ST, wet, rigid("head", len(S)), _mix(np.tile(np.asarray(c["nose"], float), (len(S), 1)), (.01, .008, .008), nost))
    add("mouth", world(S * [.022, .0090 * c["muzzle_w"], .0042] + [.030, 0, F["mouth"]]), ST, wet, rigid("head", len(S)), np.tile([.10, .035, .03], (len(S), 1)))
    E, ET, ea, er = _sphere(48, np.r_[np.linspace(0, 1.25, 34), np.linspace(1.4, np.pi, 5)])
    for side in (1, -1):
        cen = world(F["eye"] * [1, side, 1] - [.0002, 0, 0]); obj["eyes"].append(dict(o=_mesh("eye", cen + E * .01, ET, eye), c=cen, r=F["eye_r"] * hs * 1.02, E=E, aa=ea, rr=er, side=side))
        lv, lt = _lid(c, F, side); add("lid", world(lv), lt, skin, rigid("head", len(lv)), coat(c, world(lv), "head", lv) * np.repeat([.15, .75, 1.] * 2, 21)[:, None])
    wk = []; u = np.linspace(0, 1, 6)[:, None]                                                                              # whiskers: stiff, follow the head only
    for side in (1, -1):
        for row in range(3):
            for k in range(3):
                r0 = F["pad"] * [1, side, 1] + [.003 - .0035 * k, side * (.004 + .0022 * k), .003 - .0026 * row]; d = _unit(np.array([.25 - .28 * k, side, .16 - .17 * row + rng.normal(0, .06)])); l = rng.uniform(.03, .055); wk.append(world(r0 + d * u * l + np.array([-.012, 0, -.010]) * u ** 2 * l / .045))
        for k in range(3): d = _unit(np.array([.35, side * (.15 + .25 * k), 1.])); wk.append(world(F["eye"] * [1, side, 1] + [.002, side * .002 * k, F["eye_r"] + .001] + d * u * .026 + np.array([-.010, 0, 0]) * u ** 2))
    wk = np.array(wk); o = _hair("whiskers", len(wk), 6, fur); _attr(o.data, "radius", "POINT", np.tile(np.linspace(.00007, .00002, 6) * s, len(wk)), "FLOAT", "value"); _attr(o.data, "col", "CURVE", np.full((len(wk), 3), .5)); _attr(o.data, "nrm", "CURVE", np.tile([1., 0, .2], (len(wk), 1))); obj["whiskers"] = (o, wk)
    if c["collar"] is not None: _collar(c, B, wet, add, rigid)
    set_light(obj, light); return obj


def _lid(c, F, side):
    """Upper and lower eyelid: two strips around an almond-shaped opening."""
    R = F["eye_r"] * 1.10; ph = np.linspace(-1, 1, 21); V, T = [], []
    for up in (1, -1):
        op = (1 - (.08 + 1.1 * c["lid"] if up > 0 else .40)) * np.clip(1 - ph ** 2, 0, 1) ** .75; a = 21 * len(V)
        for w in (0, .5, 1.): out = 1.10 * np.sqrt(np.clip(1 - (ph * .98) ** 2, .02, 1)); z = up * (op * (1 - w) + out * w) + .24 * ph; y = ph * (1.02 + .10 * w); x = np.sqrt(np.clip(1.32 - y * y * .8 - np.minimum(z * z, 1.2) * .55, .05, None)); V.append(np.stack([x * R * (.97 - .10 * w), side * y * R, z * R], 1))
        for k in range(2):
            for i in range(20): q = a + k * 21 + i; T += [[q, q + 1, q + 22], [q, q + 22, q + 21]]
    return np.concatenate(V) + F["eye"] * [1, side, 1] - [.0002, 0, 0], np.array(T)


def _collar(c, B, mat, add, rigid):
    s = c["size"]; a, b = B["neck"][1:]; o = (a + b) / 2 - [0, 0, .004 * s]; ax = _unit(np.array([.80, 0, .62])); e1 = np.array([0, 1., 0]); th = np.linspace(0, 2 * np.pi, 48, endpoint=False); d = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * np.cross(ax, e1)
    rr = np.linspace(.01, .09, 60) * s; f = np.stack([_body_sdf(o + d * r, c, B) for r in rr]); r = rr[(f > 0).argmax(0)]; r = np.minimum(r, 1.12 * np.median(np.sort(r)[:24])) + .35 * min(c["fur"], .02); r = (r + np.roll(r, 1) + np.roll(r, -1)) / 3
    V = np.concatenate([o + d * (r + k * s)[:, None] + ax * w * s for w, k in ((-.0055, 0), (-.0055, .0022), (.0055, .0022), (.0055, 0))]); T = []
    for k in range(4):
        for i in range(48): j, k2 = (i + 1) % 48, (k + 1) % 4; T += [[k * 48 + i, k * 48 + j, k2 * 48 + j], [k * 48 + i, k2 * 48 + j, k2 * 48 + i]]
    add("collar", V, T, mat, rigid("neck", len(V)), np.tile(np.asarray(c["collar"], float), (len(V), 1)), False)
    if c["tag"]:
        p = V[V[48:96, 2].argmin() + 48] + np.array([.004, 0, -.010]) * s; a = np.linspace(0, 2 * np.pi, 16, endpoint=False); C = np.concatenate([[p + [.0008, 0, 0]], p + np.stack([0 * a, np.cos(a), np.sin(a)], 1) * .0095 * s])
        add("tag", C, [[0, k + 1, (k + 1) % 16 + 1] for k in range(16)], mat, rigid("neck", 17), np.full((17, 3), .6), False)


def set_light(obj, light):
    """'ir' (night, lamp beside the lens: infrared reflectance, wide pupils, eye shine) or 'day'."""
    obj["light"] = light; f = infrared if light == "ir" else (lambda x: x); c = obj["c"]; h = obj["hair"]
    for k in obj["skins"]: _attr(k["o"].data, "col", "POINT", f(k["vis"]) * (.45 if light == "ir" and k["name"] == "nose" else 1))   # bare wet nose: dark in real infrared pictures
    _attr(h["o"].data, "col", "CURVE", f(h["col"]))
    for e in obj["eyes"]:
        y, z = np.sin(e["rr"]) * np.cos(e["aa"]), np.sin(e["rr"]) * np.sin(e["aa"]); iris = _mix(np.tile(np.asarray(c["eye"], float), (len(y), 1)), (.02, .015, .012), _step(e["rr"], .72, .90))
        if light == "ir": iris = infrared(iris) * .38; pr = np.hypot(y, z) / .58; pupil = np.full(3, max(c["shine"], .01))
        else: pr = np.hypot(y / .20, z / .62); pupil = np.full(3, .006)
        _attr(e["o"].data, "col", "POINT", _mix(iris, pupil, _step(pr, 1.06, .94)))


# ---------- motion
def _rot(q):
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*w.shape, 3, 3)


def _frames(obj, traj, i):
    ix = [traj["names"].index(n) for n in obj["names"]]; return np.asarray(traj["pos"][i], float)[..., ix, :], _rot(np.asarray(traj["quat"][i])[..., ix, :])


def _skin(v, W, X, R, rest):
    A = np.einsum("nb,bij->nij", W, R); return np.einsum("nij,nj->ni", A, v) + W @ (X - np.einsum("bij,bj->bi", R, rest)), A


def _lag(obj, traj, i, hist=60):
    """Tip offset of every hair (world, metres): x'' = -w^2 x - 2 z w x' - a_root + g, integrated exactly over the last ~0.5 s."""
    h = obj["hair"]; w = h["w"]; w2 = (w * w)[:, None]; g = np.array([0, 0, -9.81]); x = g / w2; idx = np.arange(max(0, i - hist), min(i + 2, len(traj["t"])))
    if len(idx) < 4: return x
    dt = float(traj["t"][1] - traj["t"][0]); X, R = _frames(obj, traj, idx); top = h["W"].argmax(1); rr = h["root"] - obj["rest"][top]; pts = lambda k: X[k][top] + np.einsum("nij,nj->ni", R[k][top], rr)
    p0, p1 = pts(0), pts(1); z = .35; wd = (w * np.sqrt(1 - z * z))[:, None]; zw = (z * w)[:, None]; e = np.exp(-zw * dt); co, si = np.cos(wd * dt), np.sin(wd * dt); vel = np.zeros_like(x)
    for k in range(2, len(idx)):
        p2 = pts(k); eq = (g - np.clip((p2 - 2 * p1 + p0) / dt ** 2, -60, 60)) / w2; d = x - eq; b = (vel + zw * d) / wd
        x = eq + e * (d * co + b * si); vel = e * ((b * wd - zw * d) * co - (d * wd + zw * b) * si); p0, p1 = p1, p2
    return x


def pose_cat(obj, traj=None, i=0, look_at=None, lag=True):
    """Put the cat in trajectory sample i (None: rest pose). look_at: world point for the eyes (default: straight ahead)."""
    rest = obj["rest"]; nb = len(rest); X, R = (rest, np.tile(np.eye(3), (nb, 1, 1))) if traj is None else _frames(obj, traj, i); ih = obj["names"].index("head"); Rh = R[ih]
    for k in obj["skins"]: k["o"].data.vertices.foreach_set("co", _skin(k["v"], k["W"], X, R, rest)[0].astype(np.float32).ravel()); k["o"].data.update()
    h = obj["hair"]; r, A = _skin(h["root"], h["W"], X, R, rest); n = _unit(np.einsum("nij,nj->ni", A, h["n"])); f = np.einsum("nij,nj->ni", A, h["f"]); L = h["L"][:, None]; li = h["lift"][:, None]
    tip = _lag(obj, traj, i) if traj is not None and lag else np.array([0, 0, -9.81]) / (h["w"] ** 2)[:, None]; tip = tip * np.minimum(1, .55 * L / np.maximum(np.linalg.norm(tip, axis=1, keepdims=True), 1e-9))
    d1 = _unit(f * np.cos(li + .55) + n * np.sin(li + .55)); d2 = _unit(f + n * .10 * np.sin(li) + h["bend"]); u = np.linspace(0, 1, obj["K"]); P = np.stack([r + L * (d1 * (a - .5 * a * a) + d2 * .5 * a * a) + tip * a * a for a in u], 1)
    P[:, 1:] -= (np.minimum(np.einsum("nkj,nj->nk", P - r[:, None], n) - .0004, 0)[..., None] * n[:, None])[:, 1:]; P[..., 2] = np.maximum(P[..., 2], .0006)       # stay outside skin and floor
    h["o"].data.points.foreach_set("position", P.astype(np.float32).ravel()); _attr(h["o"].data, "nrm", "CURVE", _unit(np.einsum("nij,nj->ni", A, h["sn"]) + 1.75 * h["bend"])); h["o"].data.update_tag()
    o, wk = obj["whiskers"]; o.data.points.foreach_set("position", ((wk.reshape(-1, 3) - rest[ih]) @ Rh.T + X[ih]).astype(np.float32).ravel()); o.data.update_tag()
    for e in obj["eyes"]:
        cen = Rh @ (e["c"] - rest[ih]) + X[ih]; fw = Rh @ _unit(np.array([1., .14 * e["side"], 0.]))
        if look_at is not None: t = _unit(np.asarray(look_at, float) - cen); fw = _unit(fw + (t - fw) * min(1, .45 / max(np.arccos(np.clip(t @ fw, -1, 1)), 1e-3)))
        y = _unit(np.cross(Rh @ [0, 0, 1.], fw)); M = np.stack([fw, y, np.cross(fw, y)], 1); e["o"].data.vertices.foreach_set("co", (cen + (e["E"] * e["r"]) @ M.T).astype(np.float32).ravel()); e["o"].data.update()


def clear_cat(obj):
    for o in [k["o"] for k in obj["skins"]] + [e["o"] for e in obj["eyes"]] + [obj["hair"]["o"], obj["whiskers"][0]]: bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.orphans_purge(do_recursive=True)


# ---------- the cats. "copied": modelled by eye on one training picture (ref); "mixed": drawn at random, no single model
_ORANGE = dict(coat="tabby", base=(.55, .25, .08), dark=(.33, .115, .03), light=(.80, .60, .38)); _BLACK = dict(coat="solid", base=(.026, .022, .020), light=(.045, .04, .036), chin_light=0., nose=(.03, .025, .025))
_GREY = dict(coat="solid", base=(.13, .14, .16), light=(.24, .25, .27), chin_light=.1, nose=(.08, .08, .09)); _WHITE = dict(coat="solid", base=(.80, .78, .75), light=(.85, .83, .8), nose=(.62, .33, .30))
_TUX = _BLACK | dict(white=(.82, .80, .77), blaze=.55, bib=1., socks=.38, belly_white=.62, chin_light=1., nose=(.45, .22, .20))
CATS = {k: v | dict(group="copied", seed=i) for i, (k, v) in enumerate(dict(
    garden_tabby=dict(ref="flap065", stripes=.8, stripe_w=.9, fur=.013, shine=0., cheeks=.2, speed=.9, ear_h=1.05, chin_light=.15, muzzle_w=0.95, brow=1.02, ear_gap=1.05, neck_up=0.06, head_low=0.1),
    garden_bicolour=_TUX | dict(ref="flap060", base=(.05, .045, .045), blaze=.60, shine=0., fur=.012, cheeks=.1, blaze_shift=.35, socks=.75, ear_h=1.05, head_w=1.02, muzzle=1.15, muzzle_w=1.05, ear_gap=1.08, eye_gap=1.04, neck_up=0.055, head_low=0.25),
    garden_tuxedo=_TUX | dict(ref="flap015", blaze=.45, blaze_shift=-.3, shine=0., fur=.013, socks=.75, cheeks=.4, head_w=1.06, muzzle_w=1.12, brow=0.94, ear_h=0.9, neck_up=0.045, head_low=0.35),
    garden_striped=dict(ref="flap062", stripes=1., fur=.015, light=(.5, .42, .33), shine=0., collar=(.08, .08, .10), chin_light=.4, head_w=0.95, muzzle_w=0.88, brow=1.04, eye_size=1.05, neck_up=0.068),
    white_tabby=dict(ref="wb005", blaze=.35, bib=1., chin_light=1., stripes=1.1, stripe_w=1.2, nose=(.5, .24, .2), fur=.015, cheeks=.5, head_w=1.03, ear_gap=1.02, eye_size=1.08, neck_up=0.055),
    black_slim=_BLACK | dict(ref="wb016", fur=.011, cheeks=0., head_w=.93, chest_w=.88, ear_h=1.08, leg=1.05, shine=7., eye=(.5, .45, .10), muzzle_w=0.85, muzzle=1.1, brow=0.96, neck_up=0.072, eye_size=0.95),
    ginger=_ORANGE | dict(ref="wb039", fur=.017, cheeks=.7, shine=3., eye=(.55, .30, .05), chin_light=1., nose=(.55, .28, .22), head_w=1.07, muzzle_w=1.12, ear_gap=1.1, neck_up=0.05, head_low=0.3),
    ginger_white=_ORANGE | dict(ref="wb034", blaze=.7, bib=1.1, socks=.5, belly_white=.6, chin_light=1., nose=(.6, .3, .26), fur=.020, eye=(.5, .33, .08), muzzle_w=1.05, ear_h=0.95, neck_up=0.062),
    white_collar=_WHITE | dict(ref="wb010", collar=(.55, .02, .03), tag=True, fur=.010, cheeks=0., head_w=.94, eye=(.30, .42, .22), ear_h=1.12, shine=6., muzzle=1.2, muzzle_w=0.86, brow=0.94, ear_gap=0.95, neck_up=0.075),
    grey_slim=dict(ref="wb055", coat="tabby", stripes=.35, base=(.30, .26, .22), dark=(.15, .13, .11), light=(.42, .37, .32), fur=.009, cheeks=.1, chest_w=.85, leg=1.08, ear_h=1.15, ear_w=1.1, head_w=0.88, muzzle=1.2, muzzle_w=0.8, brow=0.9, ear_gap=1.02, lid=0.55, neck_up=0.055, head_low=0.45),
    longhair=dict(ref="wb031", stripes=.8, blaze=.75, bib=1.2, chin_light=1., socks=.6, belly_white=.6, fur=.036, ruff=1.4, cheeks=.6, nose=(.5, .26, .22), ear_h=.95, muzzle=0.9, muzzle_w=1, eye_size=1.05, neck_up=0.052),
    black_long=_BLACK | dict(ref="wb056", base=(.032, .022, .018), fur=.032, ruff=1.2, cheeks=.6, build=1.15, eye=(.6, .35, .05), shine=8., head_w=1.08, muzzle=0.8, muzzle_w=1.1, ear_h=0.85, neck_up=0.042, head_low=0.3),
    big_tabby=dict(ref="wb061", stripes=1.1, stripe_w=1.15, build=1.2, cheeks=1., head_w=1.08, base=(.24, .21, .18), light=(.45, .42, .38), fur=.018, size=1.08, muzzle=1.1, muzzle_w=1.2, brow=0.95, ear_h=0.88, eye_size=0.92, lid=0.45, neck_up=0.045, head_low=0.35)).items())}


def _mixed(n=11, seed=5):
    r = np.random.default_rng(seed); out = {}; kinds = ["tabby", "tux", "black", "grey", "white", "calico", "tortie", "point", "ginger", "patched", "silver"]
    for i in range(n):
        k = kinds[i % len(kinds)]; long = i % 3 == 2
        c = dict(tabby=dict(stripe_w=.8), tux=_TUX, black=_BLACK, grey=_GREY, white=_WHITE, ginger=_ORANGE | dict(chin_light=1.), tortie=_BLACK | dict(second=(.42, .19, .06)), calico=_TUX | dict(second=(.55, .25, .08), patch=.35, socks=.9), patched=_TUX | dict(patch=.25, blaze=.8, socks=.9),
                 point=dict(coat="solid", base=(.62, .53, .42), dark=(.10, .07, .055), point=.95, chin_light=0., eye=(.18, .35, .60), nose=(.14, .09, .08)), silver=dict(base=(.36, .36, .36), dark=(.05, .05, .055), light=(.66, .66, .66)))[k]
        c = dict(c) | dict(size=r.uniform(.88, 1.12), build=r.uniform(.85, 1.3), chest_w=r.uniform(.85, 1.15), leg=r.uniform(.9, 1.1), body_len=r.uniform(.93, 1.08), fur=r.uniform(.024, .038) if long else r.uniform(.009, .018), ruff=r.uniform(.8, 1.4),
                           head_w=r.uniform(.92, 1.1), cheeks=r.uniform(0, 1), muzzle_w=r.uniform(.8, 1.2), brow=r.uniform(.9, 1.06), eye_gap=r.uniform(.95, 1.07), ear_gap=r.uniform(.94, 1.1), neck_up=r.uniform(.042, .075), head_low=r.uniform(.05, .45), muzzle=r.uniform(.75, 1.2), ear_h=r.uniform(.85, 1.15), ear_w=r.uniform(.9, 1.12), ear_tilt=r.uniform(-5, 12), eye_size=r.uniform(.92, 1.08), lid=r.uniform(.25, .55), shine=r.choice([0., 0., 4., 8.]), seed=100 + i, group="mixed")
        if i % 4 == 1: c |= dict(collar=[(.02, .03, .3), (.5, .03, .03), (.7, .7, .65)][i % 3], tag=bool(i % 8 == 1))
        out[f"mix_{k}"] = {q: float(v) if isinstance(v, np.floating) else v for q, v in c.items()}
    return out


CATS |= _mixed()
