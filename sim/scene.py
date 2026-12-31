"""Surroundings and the simulated camera (OV3660 behind the 160 degree lens of the DFRobot ESP32-S3 AI Camera).

    make_scene(spec)                     fresh Blender scene: ground, clutter, IR lamp or daylight, camera
    render(spec, path, scale, objs)      LINEAR light, float .npy; with objs only the part around them is traced,
                                         the rest comes from a cached picture of the empty scene
    sensor(linear, spec, rng, flow)      -> uint8 grey 1600x1200: exposure, blur, noise, tone curve
    project(points, spec)                world points -> pixels at 1600x1200 (NaN outside the lens)

World: camera at x=0 looking along -x, y to the right in the picture, z up, metres.
Documented by DFRobot: OV3660, field of view 160 deg, focal length 0.95 mm, distortion < 8 %, F2.0, lamp on GPIO 47.
Assumed: 160 deg is the diagonal; lamp strength, its beam and its place 3 cm beside the lens; all of SENSOR below.
"""
import hashlib
import os

import cv2
import numpy as np

W, H = 1600, 1200
SW, FL = 2.867, .95                                       # sensor width mm (2048 x 1.4 um, scaled to 1600), focal length mm
_hd = np.hypot(SW / 2, SW * .375); _th = np.deg2rad(80)
K3 = (_hd / FL - _th) / _th ** 3                          # r = FL (th + K3 th^3): centre scale and 160 deg corner both hold
_t = np.linspace(0, 1.55, 600); _r = FL * (_t + K3 * _t ** 3)
INV = np.linalg.lstsq(np.stack([_r ** i for i in range(1, 5)], 1), _t, rcond=None)[0]        # th(r) for the renderer
CACHE = os.environ.get("SIM_CACHE", "/tmp/sim_cache")

# electrons per unit of light and ms; full well; read noise (e-); longest exposure (ms); largest gain; blur (px); AE target
SENSOR = dict(ev=0., k=22., well=5000., read=3., tmax=66., gmax=16., soft=.75, denoise=.35, sharpen=.5, jpeg=0, black=.004)
# average picture brightness the exposure aims for. Night: fitted so that faces at 1.5 ... 0.24 m are as bright and as burnt out as in the
# real garden night pictures (assuming that camera sees 90 deg across). Day: median brightness of the real day pictures.
TARGET = dict(ir=43., dusk=52., sun=118., day=118.)
CONTRAST = dict(ir=1., dusk=1.1, sun=1.5, day=1.6)       # the chip stretches flat daylight pictures; set to match the real spread

N = dict(light="ir", lamp=1., cam_z=.20, tilt=0., clutter=3, foes=(), wall=None, back="dark", wind=0., seed=0)
SCENES = {k: N | v for k, v in dict(
    decking_night=dict(ground="deck", back="hedge"),
    patio_night=dict(ground="slabs", back="wall", seed=1),
    lawn_night=dict(ground="grass", back="hedge", seed=2),
    gravel_night=dict(ground="gravel", back="fence", seed=3),
    hallway_night=dict(ground="tiles", back="room", clutter=2, seed=4),
    plants_night=dict(ground="slabs", back="wall", clutter=7, wind=.6, seed=5),
    wet_night=dict(ground="wet", back="fence", seed=6),
    snow_night=dict(ground="snow", back="hedge", clutter=2, seed=7),
    step_night=dict(ground="concrete", back="wall", cam_z=.14, tilt=4, clutter=2, seed=8),
    dim_lamp_night=dict(ground="deck", back="open", lamp=.35, seed=9),
    decking_day=dict(ground="deck", back="hedge", light="day", seed=10),
    lawn_day=dict(ground="grass", back="fence", light="day", seed=11),
    patio_sun=dict(ground="slabs", back="wall", light="sun", seed=12),
    snow_day=dict(ground="snow", back="hedge", light="day", clutter=2, seed=13),
    patio_dusk=dict(ground="slabs", back="fence", light="dusk", seed=14),
    gravel_dusk=dict(ground="gravel", back="hedge", light="dusk", seed=15)).items()}
# no cat, but things a cat finder could fall for
EMPTY = {f"{s}+{'+'.join(f)}": SCENES[s] | dict(foes=f, seed=SCENES[s]["seed"] + 100) for s, f in (
    ("patio_night", ("pot",)), ("decking_night", ("bag",)), ("lawn_night", ("ornament",)), ("plants_night", ("pot", "bag")),
    ("hallway_night", ("boots", "ball")), ("gravel_night", ("hedgehog",)), ("snow_night", ("pot", "ball")), ("wet_night", ("bag", "boots")),
    ("patio_sun", ("ornament", "pot")), ("lawn_day", ("hedgehog", "bag")), ("patio_dusk", ("pot", "boots")), ("step_night", ("ball", "ornament")))}


# ---------------------------------------------------------------- lens
def _axes(spec):
    t = np.deg2rad(spec["tilt"]); return np.array([[0, 1, 0], [np.sin(t), 0, np.cos(t)], [-np.cos(t), 0, np.sin(t)]])   # right, up, forward


def project(p, spec):
    v = (np.atleast_2d(p) - [0, 0, spec["cam_z"]]) @ _axes(spec).T; th = np.arctan2(np.hypot(v[:, 0], v[:, 1]), v[:, 2])
    r = FL * (th + K3 * th ** 3) * W / SW; a = np.arctan2(v[:, 1], v[:, 0]); o = np.stack([W / 2 + r * np.cos(a), H / 2 - r * np.sin(a)], 1)
    o[th > 1.55] = np.nan; return o


def camera(spec):
    import bpy
    from mathutils import Matrix
    c = bpy.data.cameras.new("cam"); o = bpy.data.objects.new("cam", c); bpy.context.collection.objects.link(o); A = _axes(spec)
    m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = A[0], A[1], -A[2], [0, 0, spec["cam_z"]]; o.matrix_world = Matrix(m.tolist())
    c.type = "PANO"; c.panorama_type = "FISHEYE_LENS_POLYNOMIAL"; c.sensor_fit = "HORIZONTAL"; c.sensor_width = SW; c.fisheye_fov = np.pi
    c.fisheye_polynomial_k0 = 0
    for i, k in enumerate(INV): setattr(c, f"fisheye_polynomial_k{i + 1}", -k)
    c.clip_start = .005; bpy.context.scene.camera = o; return o


# ---------------------------------------------------------------- materials and shapes
def mat(name, lo, hi, scale=8., kind="noise", rough=.85, stretch=(1, 1, 1), bump=0., detail=6., upright=False):
    """Grey (infrared) reflectance between lo and hi."""
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True; T = m.node_tree; n = T.nodes; b = n["Principled BSDF"]; b.inputs["Roughness"].default_value = rough
    g = n.new("ShaderNodeNewGeometry"); mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = [scale * s for s in stretch]; T.links.new(g.outputs["Position"], mp.inputs[0])
    if upright: mp.vector_type = "POINT"; mp.inputs["Rotation"].default_value = (0, np.pi / 2, np.pi / 2)      # wall facing the camera: lay bricks in y-z
    x = n.new({"noise": "ShaderNodeTexNoise", "cells": "ShaderNodeTexVoronoi", "brick": "ShaderNodeTexBrick"}[kind]); T.links.new(mp.outputs[0], x.inputs["Vector"]); r = n.new("ShaderNodeValToRGB")
    if kind == "brick":
        x.inputs["Color1"].default_value = (.9, .9, .9, 1); x.inputs["Color2"].default_value = (.6, .6, .6, 1); x.inputs["Mortar"].default_value = (.05, .05, .05, 1); x.inputs["Mortar Size"].default_value = .012; x.inputs["Scale"].default_value = 1
        # a little noise over the bricks
        q = n.new("ShaderNodeTexNoise"); q.inputs["Scale"].default_value = 30; q.inputs["Detail"].default_value = 8; T.links.new(g.outputs["Position"], q.inputs["Vector"])
        a = n.new("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; a.inputs[1].default_value = .5; T.links.new(q.outputs[0], a.inputs[0])
        h = n.new("ShaderNodeMath"); h.operation = "SUBTRACT"; h.inputs[1].default_value = .25; T.links.new(x.outputs["Color"], h.inputs[0]); T.links.new(h.outputs[0], a.inputs[2]); out = a.outputs[0]
    else:
        if kind == "noise": x.inputs["Detail"].default_value = detail
        out = x.outputs["Color"] if kind == "cells" else x.outputs[0]
    e = r.color_ramp.elements; e[0].position, e[1].position = (.3, .7) if kind == "noise" else (0, 1); e[0].color = (lo, lo, lo, 1); e[1].color = (hi, hi, hi, 1)
    T.links.new(out, r.inputs[0]); T.links.new(r.outputs[0], b.inputs["Base Color"])
    if bump: u = n.new("ShaderNodeBump"); u.inputs["Strength"].default_value = bump; u.inputs["Distance"].default_value = .01; T.links.new(out, u.inputs["Height"]); T.links.new(u.outputs[0], b.inputs["Normal"])
    return m


def mesh(name, v, f, m, smooth=False):
    import bpy
    d = bpy.data.meshes.new(name); d.from_pydata(np.asarray(v).tolist(), [], np.asarray(f).tolist() if not isinstance(f, list) else f); d.materials.append(m)
    if smooth: d.polygons.foreach_set("use_smooth", [True] * len(d.polygons))
    o = bpy.data.objects.new(name, d); bpy.context.collection.objects.link(o); return o


def box(x0, x1, y0, y1, z0, z1, m, rot=0.):
    v = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * [x1 - x0, y1 - y0, z1 - z0]; c, s = np.cos(rot), np.sin(rot)
    v = v @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
    return mesh("box", v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], m)


def turned(at, prof, m, n=28, squash=(1, 1), wob=0., rng=None):
    """Solid of revolution from (radius, height) pairs."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); w = 1 + (wob * np.stack([np.convolve(np.tile(rng.normal(size=n), 3), np.ones(5) / 2, "same")[n:2 * n] for _ in prof]) if wob else 0)
    v = np.array([[(r * np.cos(t) * squash[0], r * np.sin(t) * squash[1], z) for t in a] for r, z in prof]); v[..., :2] *= np.broadcast_to(w, v.shape[:2])[..., None]; v = v.reshape(-1, 3) + [*at, 0]
    f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(prof) - 1) for j in range(n)]
    return mesh("turned", v, f, m, True)


def blades(p, h, w, m, rng, lean=.5, wind=0., name="blades"):
    """Many thin leaves or grass blades as one mesh: base points p, heights h."""
    n = len(p); a = rng.uniform(0, 2 * np.pi, n); d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); l = np.stack([np.cos(b := rng.uniform(0, 2 * np.pi, n)), np.sin(b), 0 * b], 1) * (lean * rng.random(n) * h)[:, None]
    up = np.array([0, 0, 1.]); q = p + l * .35 + up * (h * .6)[:, None]; t = p + l + up * h[:, None] + np.array([wind, wind * .6, 0]) * h[:, None]; w = np.broadcast_to(w, n)[:, None]
    v = np.concatenate([p - d * w, p + d * w, q + d * w * .7, q - d * w * .7, t]); i = np.arange(n); f = np.concatenate([np.stack([i, i + n, i + 2 * n, i + 3 * n], 1).tolist()]).tolist() + np.stack([i + 3 * n, i + 2 * n, i + 4 * n], 1).tolist()
    return mesh(name, v, f, m)


def bush(at, r, m, rng, wind=0., n=1500):
    u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]; c = np.array([*at, r * .9]) + u * (r * rng.uniform(.45, 1, n) ** .5)[:, None] * [1, 1, 1.1]; c[:, 2] = np.maximum(c[:, 2], .01)
    return blades(c, rng.uniform(.03, .07, n), rng.uniform(.006, .016, n), m, rng, 2.2, wind, "bush")


def pebbles(n, lo, hi, m, rng, x=(-3.6, .4), y=(-1.6, 1.6)):
    t = (1 + 5 ** .5) / 2; V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]) / 1.9
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    s = rng.uniform(lo, hi, (n, 1, 1)) * rng.uniform(.6, 1.2, (n, 1, 3)); v = V[None] * s * (1 + .12 * rng.normal(size=(n, 12, 1))); v += np.stack([rng.uniform(*x, n), rng.uniform(*y, n), s[:, 0, 2] * .1 - .004], 1)[:, None]
    return mesh("pebbles", v.reshape(-1, 3), (F[None] + 12 * np.arange(n)[:, None, None]).reshape(-1, 3), m)


# ---------------------------------------------------------------- scene
def foe(kind, at, rng):
    x, y = at; dark, mid = mat("dark", .04, .10, 20), mat("mid", .25, .45, 12)
    if kind == "pot":                                      # plant pot: head-sized, leaves standing up like ears
        turned(at, [(.0, 0), (.06, 0), (.085, .15), (.095, .15), (.095, .17), (.08, .17), (.075, .15), (0, .15)], mid); bl = mat("leaf", .45, .7, 20)
        n = 14; blades(np.c_[x + rng.normal(0, .03, n), y + rng.normal(0, .03, n), np.full(n, .15)], rng.uniform(.10, .22, n), .012, bl, rng, .7)
    elif kind == "bag":                                    # bin bag, two knotted corners
        m = mat("bag", .05, .16, 9, rough=.25, bump=1.); turned(at, [(0, 0), (.14, .01), (.17, .10), (.14, .20), (.07, .26), (.03, .28)], m, 40, (1, 1.15), .10, rng)
        for s in (-1, 1): turned((x, y + s * .035), [(.022, .26), (.016, .30), (.002, .34)], m, 8)
    elif kind == "ornament":                               # stone cat: truly cat-shaped, counted separately
        m = mat("stone", .35, .55, 30, bump=.4); turned(at, [(0, 0), (.07, .0), (.075, .08), (.05, .18), (.035, .21)], m, squash=(1.1, .9)); turned((x + .015, y), [(.0, .19), (.04, .205), (.052, .24), (.042, .28), (0, .293)], m)
        for s in (-1, 1): turned((x + .012, y + s * .032), [(.017, .27), (.010, .30), (.001, .322)], m, 6)
    elif kind == "boots":
        for s in (-.06, .06): turned((x, y + s), [(0, 0), (.045, 0), (.045, .06), (.05, .24), (.052, .25), (.045, .25), (.04, .1), (0, .1)], dark, squash=(1.15, .9)); turned((x + .07, y + s), [(0, 0), (.042, 0), (.044, .03), (.03, .06), (0, .07)], dark, squash=(1.6, .95))
    elif kind == "ball": turned(at, [(.11 * np.sin(a), .11 - .11 * np.cos(a)) for a in np.linspace(0, np.pi, 14)], mat("ball", .1, .8, 14, "cells", .4))
    elif kind == "hedgehog":
        m = mat("hog", .12, .5, 60); a = np.linspace(0, np.pi / 2, 8); turned(at, [(.075 * np.cos(q) + .001, .09 * np.sin(q)) for q in a], m, squash=(1.4, 1)); n = 900; u = rng.uniform(0, 2 * np.pi, n); q = np.arcsin(rng.random(n)); c = np.cos(q)
        blades(np.c_[x + .105 * c * np.cos(u), y + .075 * c * np.sin(u), .09 * np.sin(q)], np.full(n, .022), .0009, m, rng, 1.8); turned((x + .11, y), [(.03, .005), (.028, .03), (.0, .045)], mat("face", .3, .4, 9), 12, (1.5, .8))


def make_scene(spec):
    import bpy
    rng = np.random.default_rng(spec["seed"]); bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; J = rng.uniform
    G, B, ir = spec["ground"], spec["back"], spec["light"] == "ir"; leaf = mat("leaf", .35, .7, 25) if ir else mat("leaf", .07, .22, 25)      # leaves shine in infrared
    a, s = J(.8, 1.2), J(-.4, .4)
    floor = dict(deck=lambda: mat("deck", .16, .42, 6, stretch=(1.5, 14, 1), bump=.3, detail=10), slabs=lambda: mat("slabs", .08, .45, 2.4 * a, "brick", stretch=(1, 1, 1)), grass=lambda: mat("soil", .06, .2, 30, bump=.6), gravel=lambda: mat("soil", .1, .3, 60, bump=.6),
                 tiles=lambda: mat("tiles", .12, .6, 3.2 * a, "brick", .22), wet=lambda: mat("wet", .05, .22, 5, rough=.12, bump=.15, detail=12), snow=lambda: mat("snow", .75, .92, 4, rough=.7, bump=.7), concrete=lambda: mat("conc", .22, .42, 7, bump=.3, detail=12))[G]()
    mesh("floor", [(-40, -30, 0), (3, -30, 0), (3, 30, 0), (-40, 30, 0)], [(0, 1, 2, 3)], floor)
    if G == "deck":                                        # real boards with gaps, along or across the path
        dk = mat("gap", .02, .03); w = .12; i = np.arange(-46, 47); j = np.zeros(len(i)); e = .003      # tops only: sides would glare
        al = spec["seed"] % 2; u0, u1, v0, v1 = (j - 6, j + 1, i * w + e, (i + 1) * w - e) if al else (i * w - 2.2 + e, (i + 1) * w - 2.2 - e, j - 3, j + 3)
        q = np.stack([np.stack([u, v, j], 1) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))], 1).reshape(-1, 3); mesh("boards", q, np.arange(len(q)).reshape(-1, 4), floor)
        bpy.data.objects["floor"].data.materials[0] = dk; bpy.data.objects["floor"].location.z = -.006
    if G == "grass":
        n = 90000; x = -4.5 * rng.random(n) ** .8 + .2; blades(np.c_[x, J(-2.2, 2.2, n), 0 * x], J(.02, .05, n), .0013, leaf, rng, .9, .0)
    if G == "gravel": pebbles(9000, .006, .014, mat("peb", .12, .6, 40), rng)
    if G in ("slabs", "concrete", "wet", "deck") and B != "room":             # fallen leaves, grit
        n = 60; blades(np.c_[J(-4, 0, n), J(-2, 2, n), np.full(n, .010)], J(.004, .012, n), .014, leaf, rng, 6.)
    if G == "snow": pebbles(60, .02, .06, mat("lump", .75, .92), rng)
    bx = J(-6, -4.2); wood = mat("wood", .2, .45, 4, stretch=(6, 6, .7), bump=.2)
    if B == "wall": box(bx - .2, bx, -8, 8, 0, 3, mat("bricks", .12, .5, 4.6, "brick", upright=True))
    if B == "fence": [box(bx - .02, bx, y, y + .105, .03, 1.7, wood) for y in np.arange(-5, 5, .115)]
    if B == "hedge": [bush((bx + J(-.5, .3), y), J(.4, .8), leaf, rng, 0, 2500) for y in np.arange(-3.6, 3.7, .75)]
    if B == "room":
        pl = mat("plaster", .55, .65, 3); box(-4.4, -4.3, -3, 3, 0, 2.6, pl); box(-6, .2, -1.05, -.95, 0, 2.6, pl); box(-6, .2, .95, 1.05, 0, 2.6, pl); box(-6, .2, -1.1, 1.1, 2.5, 2.6, pl)
        for y in (-.945, .935): box(-4.3, .2, y, y + .01, 0, .1, mat("skirt", .7, .8))
        box(-4.29, -4.26, -.4, .4, 0, 2., wood)
    for i in range(spec["clutter"]):                       # beside the path, never on it
        x, sd = J(-3.6, -.9), rng.choice([-1, 1]); y = sd * J(.62, .85 if B == "room" else 1.7); k = rng.integers(6); m = mat("obj", *sorted(J(.05, .7, 2)), J(3, 30))
        if B == "room" and k in (0, 4): k = 1
        if k == 0: bush((x, y + sd * .25), J(.2, .4), leaf, rng, spec["wind"] * .3)
        elif k == 1: z = J(.1, .4); box(x - .1, x + .12, y - .1, y + .15, 0, z, m, J(0, 1.5))
        elif k == 2: r = J(.08, .16); turned((x, y), [(0, 0), (r * .7, 0), (r, r * 1.6), (r * .9, r * 1.6), (0, r * 1.5)], m); B != "room" and bush((x, y), r * 1.5, leaf, rng, spec["wind"] * .3, 400)
        elif k == 3:                                       # pallet-like shelf, as in the garden pictures
            for z in (.05, .28, .5): box(x - .3, x + .3, y - .02, y + sd * .35, z, z + .03, wood)
            for q in (-.28, .25): box(x + q, x + q + .04, y - .02, y + .03, 0, .75, wood)
        elif k == 4: turned((x, y), [(.02, 0), (.018, J(.5, 1.6))], wood, 8)
        else: turned((x, y), [(0, 0), (.1, 0), (.12, .25), (.11, .25), (.09, .02), (0, .02)], m)
    for i, k in enumerate(spec["foes"]): foe(k, (J(-2., -.8), J(-.35, .35) + .5 * (i - (len(spec["foes"]) - 1) / 2)), rng)
    # light
    w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; day = dict(ir=.0004, day=9., sun=5., dusk=.05)[spec["light"]]; soft = spec["light"] in ("day", "sun")
    if B == "room" and ir: day = .00005
    bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = day
    if soft:                                               # overcast sky: brighter overhead, clouds
        n, T = w.node_tree.nodes, w.node_tree; t = n.new("ShaderNodeTexCoord"); z = n.new("ShaderNodeSeparateXYZ"); q = n.new("ShaderNodeTexNoise"); q.inputs["Scale"].default_value = 3; q.inputs["Detail"].default_value = 5
        T.links.new(t.outputs["Generated"], z.inputs[0]); T.links.new(t.outputs["Generated"], q.inputs["Vector"]); a = n.new("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; a.inputs[1].default_value = 1.6; a.inputs[2].default_value = .1; T.links.new(z.outputs[2], a.inputs[0])
        b = n.new("ShaderNodeMath"); T.links.new(a.outputs[0], b.inputs[0]); T.links.new(q.outputs[0], b.inputs[1]); T.links.new(b.outputs[0], bg.inputs[0])
    if spec["light"] in ("sun", "day"):
        l = bpy.data.lights.new("sun", "SUN"); l.energy = 75 if spec["light"] == "sun" else 22; l.angle = .01 if spec["light"] == "sun" else .5; o = bpy.data.objects.new("sun", l); o.rotation_euler = (np.deg2rad(J(35, 60)), 0, J(0, 6.28)); bpy.context.collection.objects.link(o)
    if spec["light"] in ("ir", "dusk"):                    # LED: small, wide beam, brightest straight ahead
        l = bpy.data.lights.new("lamp", "SPOT"); l.energy = 78. * spec["lamp"]; l.shadow_soft_size = .004; l.spot_size = np.deg2rad(150); l.spot_blend = 1.
        o = bpy.data.objects.new("lamp", l); o.location = (0, .03, spec["cam_z"]); o.rotation_euler = (0, np.deg2rad(90 + spec["tilt"]), 0); bpy.context.collection.objects.link(o)
    camera(spec); return S


# ---------------------------------------------------------------- rendering
def _trace(scale, spp, border=None, threads=1, seed=0):
    import bpy
    S = bpy.context.scene; R = S.render; R.engine = "CYCLES"; C = S.cycles; C.device = "CPU"; C.samples = spp; C.use_adaptive_sampling = True; C.adaptive_threshold = .05; C.seed = seed
    C.use_denoising = True; C.denoiser = "OPENIMAGEDENOISE"; C.denoising_prefilter = "FAST"; C.max_bounces = 2; C.diffuse_bounces = 1; C.glossy_bounces = 1; C.transparent_max_bounces = 4; C.caustics_reflective = C.caustics_refractive = False
    C.sample_clamp_indirect = 3; R.threads_mode = "FIXED"; R.threads = threads; R.resolution_x, R.resolution_y, R.resolution_percentage = round(W * scale), round(H * scale), 100; R.use_persistent_data = False
    R.use_motion_blur = False; S.view_settings.view_transform = "Raw"; R.image_settings.file_format = "OPEN_EXR"; R.image_settings.color_mode = "RGB"; R.image_settings.color_depth = "32"
    R.use_border = R.use_crop_to_border = border is not None
    if border is not None: R.border_min_x, R.border_max_x, R.border_min_y, R.border_max_y = border
    os.makedirs(CACHE, exist_ok=True); f = os.path.join(CACHE, f"t{os.getpid()}.exr"); R.filepath = f; bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(f); w, h = im.size; a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); os.remove(f)
    return a.reshape(h, w, 4)[::-1, :, :3].mean(2)


def region(objs, spec, margin=None):
    """Pixel box (x0, y0, x1, y1) around objects and the shadow they throw."""
    import bpy
    from mathutils import Vector
    if margin is None: margin = .04 if spec["light"] == "ir" else .12
    dg = bpy.context.evaluated_depsgraph_get(); P = []
    for o in objs:
        e = o.evaluated_get(dg); b = np.array([e.matrix_world @ Vector(c) for c in e.bound_box]); lo, hi = b.min(0) - margin, b.max(0) + margin
        P.append(np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], 4) for i in range(3)]), -1).reshape(-1, 3))
    P = np.concatenate(P); q = P.copy(); sun = bpy.data.objects.get("sun")
    if sun is not None: d = np.array(sun.matrix_world.to_3x3() @ Vector((0, 0, -1))); q = P + d * (P[:, 2] / max(1e-3, -d[2]))[:, None]
    elif spec["light"] in ("ir", "dusk"): l = np.array([0, .03, spec["cam_z"]]); d = P - l; t = np.where(d[:, 2] < -.01, np.clip(-l[2] / np.minimum(d[:, 2], -.01), 1, 6), 1); q = l + d * t[:, None]
    P = np.concatenate([P, q]); v = project(P, spec); bad = np.isnan(v).any(1)
    if bad.any(): e = (P[bad] - [0, 0, spec["cam_z"]]) @ _axes(spec).T; v[bad] = np.stack([W / 2 + np.sign(e[:, 0]) * W, H / 2 - np.sign(e[:, 1]) * H], 1)
    x0, y0 = np.clip(np.floor(v.min(0)), 0, [W - 8, H - 8]); x1, y1 = np.clip(np.ceil(v.max(0)), [8, 8], [W, H]); return [int(x0), int(y0), int(x1), int(y1)]


def render(spec, path=None, scale=1., objs=None, spp=12, plate_spp=16, threads=1, seed=0):
    """Linear light (float32, HxW). objs: moving objects; everything else is taken from a cached plate."""
    import bpy
    if not objs: a = _trace(scale, plate_spp, None, threads, seed)
    else:
        key = hashlib.md5(repr((sorted((k, str(v)) for k, v in spec.items() if k != "sensor"), scale, plate_spp, "v4")).encode()).hexdigest()[:16]; f = os.path.join(CACHE, key + ".npy")
        if not os.path.exists(f):
            hid = [(o, o.hide_render) for o in objs]; [setattr(o, "hide_render", True) for o in objs]; a = _trace(scale, plate_spp, None, threads); [setattr(o, "hide_render", h) for o, h in hid]; np.save(f + f".{os.getpid()}.npy", a); os.replace(f + f".{os.getpid()}.npy", f)
        a = np.load(f); h, w = a.shape; bpy.context.view_layer.update(); x0, y0, x1, y1 = [int(round(v * scale)) for v in region(objs, spec)]
        b = _trace(scale, spp, (x0 / w, x1 / w, 1 - y1 / h, 1 - y0 / h), threads, seed); x0, y0 = min(x0, w - b.shape[1]), min(y0, h - b.shape[0]); q = max(2, int(10 * scale)); r = lambda n, lo, hi: np.minimum(np.ones(n) if lo else np.arange(1, n + 1) / q, np.ones(n) if hi else np.arange(n, 0, -1) / q).clip(0, 1)
        m = (r(b.shape[0], y0 == 0, y0 + b.shape[0] >= h)[:, None] * r(b.shape[1], x0 == 0, x0 + b.shape[1] >= w)).astype(np.float32); c = a[y0:y0 + b.shape[0], x0:x0 + b.shape[1]]; c += (b - c) * m      # soft edge
    if path: np.save(path, a)
    return a


# ---------------------------------------------------------------- sensor
def flow_from_points(p0, p1, spec, reach=60.):
    """Picture motion (px per given time step) around moving points, e.g. bone positions now and one step later.
    Returns an HxWx2 field for sensor(): nearest points count most, fading to 0 away from them."""
    a, b = project(p0, spec), project(p1, spec); ok = ~np.isnan(a + b).any(1); a, d = a[ok], (b - a[:])[ok] if ok.all() else b[ok] - project(p0, spec)[ok]; g = 8
    y, x = np.mgrid[g / 2:H:g, g / 2:W:g]; w = 0; f = 0; near = np.full(x.shape, 1e9)
    if not len(a): return np.zeros((H, W, 2), np.float32)
    r = max(reach, .25 * np.ptp(a, 0).max())
    for (px, py), v in zip(a, d): q = (x - px) ** 2 + (y - py) ** 2; k = 1 / (q + (.15 * r) ** 2); w = w + k; f = f + k[..., None] * v; near = np.minimum(near, q)
    f = f / w[..., None] * np.clip(2 - np.sqrt(near) / r, 0, 1)[..., None]; return cv2.resize(f.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def tone(v): return np.clip(np.where(v < .012, 5.5 * v, 1.075 * np.maximum(v, 1e-9) ** .45 - .0805), 0, 1)


def expose(L, spec, c):
    """Auto exposure on the centre-weighted average brightness: longest exposure first, then gain."""
    s = cv2.resize(L, (80, 60), interpolation=cv2.INTER_AREA); y, x = np.mgrid[-1:1:60j, -1:1:80j]; w = .35 + np.exp(-(x * x + y * y) * 1.6); w /= w.sum(); lo, hi = 1e-4, c["tmax"] * c["gmax"]
    for _ in range(30):
        m = np.sqrt(lo * hi); v = 255 * (tone(np.minimum(s * c["k"] * m / c["well"], 1)) * w).sum(); lo, hi = (m, hi) if v < c.get("target", TARGET[spec["light"]]) else (lo, m)
    return min(m, c["tmax"]), max(1., m / c["tmax"])


VARY = dict(mu=0., sd=.45, dark=.05, slow=.25, soft=.3)
def vary(rng, light="ir"):
    """Per-visit camera luck, for spec["sensor"]: exposure off target (stops), slow night mode, lens a bit out of focus.
    Spread as in the real night pictures, which come from ANOTHER camera."""
    v = VARY; night = light in ("ir", "dusk"); ev = rng.normal(v["mu"], v["sd"]) if night else rng.normal(0, .4)
    if night and rng.random() < v["dark"]: ev -= 1.5
    return dict(ev=float(ev), tmax=132. if night and rng.random() < v["slow"] else 66., soft=float(.75 + rng.exponential(v["soft"])))


def sensor(L, spec, rng, flow=None, flow_ms=8., exposure=None, info=None, **over):
    """flow: picture motion in px per flow_ms. exposure: (ms, gain) from an earlier frame, if auto exposure should lag."""
    c = SENSOR | spec.get("sensor", {}) | over; L = np.asarray(L, np.float32)
    if L.shape != (H, W): L = cv2.resize(L, (W, H), interpolation=cv2.INTER_CUBIC if L.shape[0] < H else cv2.INTER_AREA)
    y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j].astype(np.float32); L = np.maximum(L, 0) * (1 - .38 * (x * x * .64 + y * y * .36))            # corner shading
    ms, gain = exposure or expose(L, spec, c)
    if not exposure: q = ms * gain * 2 ** c["ev"]; ms, gain = min(q, c["tmax"]), max(1., q / c["tmax"])      # exposure off target, in stops
    if flow is not None:                                   # smear along the path covered while the shutter is open
        f = flow * (ms / flow_ms); m = float(np.linalg.norm(f, axis=2).max()); n = int(np.clip(np.ceil(m / 1.5), 1, 24))
        if m > .7:
            yy, xx = np.mgrid[:H, :W].astype(np.float32); L = np.mean([cv2.remap(L, np.float32(xx - f[..., 0] * t), np.float32(yy - f[..., 1] * t), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for t in (np.arange(n) + .5) / n - .5], 0, dtype=np.float32)
    L = cv2.GaussianBlur(L, (0, 0), c["soft"]) * .97 + cv2.GaussianBlur(cv2.resize(L, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 6).repeat(8, 0).repeat(8, 1) * .03      # lens and glare
    e = L * c["k"] * ms; e = e + rng.normal(size=e.shape).astype(np.float32) * np.sqrt(e + c["read"] ** 2); v = np.clip(e * gain / c["well"], 0, 1) - c["black"]
    g = tone(np.maximum(v, 0)).astype(np.float32) * 255
    d = c["denoise"] * min(1, np.log2(1 + gain) / 3)       # the chip's own noise filter, stronger at high gain; then edge sharpening
    g = g * (1 - d) + d * cv2.bilateralFilter(g, 5, 22, 1.4); g = g + c["sharpen"] * (g - cv2.GaussianBlur(g, (0, 0), 1.1)); g = np.clip(g + .5, 0, 255).astype(np.uint8)
    k = CONTRAST[spec["light"]]
    if k != 1: g = np.clip(c.get("target", TARGET[spec["light"]]) * (1 - k) + g.astype(np.float32) * k, 0, 255).astype(np.uint8)
    if c["jpeg"]: g = cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(c["jpeg"])])[1], 0)
    if info is not None: info.update(ms=ms, gain=gain)
    return g


# ---------------------------------------------------------------- stand-in cat for tests
def dummy_cat(x, y=0., fur=.45):
    """Ellipsoid cat, nose at x. Returns its objects."""
    m = mat("fur", fur * .5, min(fur * 1.4, .95), 14, stretch=(3, 1, 1)); e = mat("eye", .02, .03, rough=.1); O = []; a = np.linspace(0, np.pi, 12)
    def ell(c, r, m): o = turned((0, 0), [(np.sin(t) + 1e-4, -np.cos(t)) for t in a], m, 20); o.location = (x + c[0], y + c[1], c[2]); o.scale = r; O.append(o)
    ell((-.05, 0, .255), (.05, .05, .045), m); ell((-.015, 0, .24), (.02, .022, .016), m); ell((-.26, 0, .19), (.17, .07, .07), m); ell((-.12, 0, .21), (.06, .055, .07), m)
    for s in (-1, 1):
        ell((-.055, s * .033, .30), (.008, .017, .033), m); ell((-.008, s * .02, .262), (.008, .009, .008), e); ell((-.12, s * .035, .09), (.016, .016, .10), m); ell((-.36, s * .035, .09), (.02, .018, .10), m)
    return O


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--only", nargs="*"); ap.add_argument("--scale", type=float, default=.5); ap.add_argument("--spp", type=int, default=12); ap.add_argument("--cat", type=float, default=1.1); ap.add_argument("--empty", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for n, s in (EMPTY if a.empty else SCENES).items():
        if a.only and n not in a.only: continue
        t0 = time.time(); make_scene(s); O = None if a.empty else dummy_cat(-a.cat); t1 = time.time(); L = render(s, None, a.scale, O, a.spp); t2 = time.time(); i = {}
        g = sensor(L, s, np.random.default_rng(0), info=i); cv2.imwrite(f"{a.out}/{n}.png", g); np.save(f"{a.out}/{n}.npy", L.astype(np.float16)); print(n, f"build {t1 - t0:.1f}s render {t2 - t1:.1f}s", {k: round(float(v), 1) for k, v in i.items()}, "mean", round(float(g.mean()), 1), flush=True)
