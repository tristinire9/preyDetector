"""Rigid-body cat (MuJoCo): bones, joints with limits, masses, foot contacts, motors, and prey hanging
from the jaw. Walks along +x. Returns the pose of every bone over time.

The legs carry the weight; planted feet are locked to the ground by friction, and the next footfall is placed to keep
the body over its path. A weak "balance reflex" (limited to 0.15 body weights of horizontal force, plus a torque) helps
on the chest; its size is logged in stats. There is no vertical help.
"""
import mujoco
import numpy as np

DT = .002
LEGS = ("lh", "lf", "rh", "rf")                                    # lateral-sequence order of footfalls


def bones(c):
    """Rest-pose bone table: name -> (parent, joint position, end position), metres, cat facing +x."""
    s, L, leg = c["size"], c["body_len"], c["leg"]
    hz = .19 * s * leg + .03 * s; B = {}
    B["chest"] = (None, [0, 0, hz], [.085 * s, 0, hz - .005 * s])
    B["belly"] = ("chest", [-.05 * s * L, 0, hz + .008 * s], [-.14 * s * L, 0, hz + .008 * s])
    B["pelvis"] = ("belly", [-.15 * s * L, 0, hz + .010 * s], [-.24 * s * L, 0, hz + .004 * s])
    n0 = np.array([.075 * s, 0, hz + .018 * s]); n1 = n0 + np.array([.070, 0, c["neck_up"]]) * s
    B["neck"] = ("chest", n0, n1)
    B["head"] = ("neck", n1, n1 + [.05 * s, 0, 0]); B["jaw"] = ("head", n1 + np.array([.012, 0, -.022]) * s, n1 + np.array([.050, 0, -.032]) * s)
    p = "pelvis"; a = np.array(B["pelvis"][2]) + [0, 0, .008 * s]
    for i in range(6):
        ang = np.deg2rad(c["tail_up"] * (.2 + i / 5)); b = a + np.array([-np.cos(ang), 0, np.sin(ang)]) * .042 * s * c["tail_len"]
        B[f"tail{i}"] = (p, a, b); p, a = f"tail{i}", b
    for side, y in (("l", 1), ("r", -1)):
        h = hz - .015 * s; k = .001 * s; w = c["chest_w"]
        S = np.array([.048 * s, y * .030 * s * w, h]); E = S + np.array([-.030, 0, -.085]) * s * leg; W = E + np.array([.022, 0, -.080]) * s * leg
        z0 = W[2] - .026 * s
        B[side + "f1"] = ("chest", S, E); B[side + "f2"] = (side + "f1", E, W); B[side + "f3"] = (side + "f2", W, [W[0] + .018 * s, W[1], z0])
        H = np.array([-.205 * s * L, y * .032 * s * w, h]); K = H + np.array([.032, 0, -.078]) * s * leg; A = K + np.array([-.070, 0, -.058]) * s * leg
        B[side + "h1"] = ("pelvis", H, K); B[side + "h2"] = (side + "h1", K, A); B[side + "h3"] = (side + "h2", A, [A[0] + .022 * s, A[1], z0])
    return {k: (p, np.array(a, float), np.array(b, float)) for k, (p, a, b) in B.items()}


MASS = dict(chest=.24, belly=.17, pelvis=.17, neck=.05, head=.085, jaw=.008, f1=.026, f2=.016, f3=.007, h1=.040, h2=.020, h3=.012, tail=.004)
#            joint: axis, range (deg), stiffness Nm/rad
JOINT = dict(belly=[("0 1 0", 25, 9), ("0 0 1", 18, 7)], pelvis=[("0 1 0", 25, 9), ("0 0 1", 18, 7)], neck=[("0 1 0", 45, 4), ("0 0 1", 40, 3)],
             head=[("0 1 0", 45, 2.2), ("0 0 1", 35, 1.5), ("1 0 0", 25, 1.5)], jaw=[("0 1 0", 32, .5)], f1=[("0 1 0", 70, 9), ("1 0 0", 25, 7)], f2=[("0 1 0", 85, 7)],
             f3=[("0 1 0", 80, 2.5)], h1=[("0 1 0", 70, 10), ("1 0 0", 25, 7)], h2=[("0 1 0", 85, 9)], h3=[("0 1 0", 85, 5)])
kind = lambda n: n[1:] if n[:2] in ("lf", "rf", "lh", "rh") else "tail" if n.startswith("tail") else n


def prey_module():
    """prey.py if it is there and complete, else None (then the simple built-in prey below is used)."""
    try: import prey as m; return m if hasattr(m, "prey_bones") and hasattr(m, "prey_joint") else None
    except ImportError: return None


def prey_bones(kind_, s, hold, jaw):
    """Prey in the teeth: chain of small bodies on ball joints. hold: 0 = by the middle (hangs both sides), 1 = by one end."""
    y = lambda *v: np.array(jaw) + np.array(v) * s
    if kind_ == "bird":
        T = dict(pbody=("jaw", (0, 0, 0), (.004, .055 * (1 - hold), -.045), .022, .020), phead=("pbody", (0, -.020, .002), (.004, -.046, -.012), .011, .004),
                 pwing=("pbody", (0, .018, -.020), (.006, .065, -.075), .007, .002), pwing2=("pbody", (.008, .010, -.025), (.014, -.022, -.088), .007, .002), ptail=("pbody", (.004, .055 * (1 - hold), -.045), (.004, .085 * (1 - hold), -.092), .006, .002))
    else:
        k = 1.7 if kind_ == "rat" else 1.
        T = dict(pbody=("jaw", (0, 0, 0), (.003, .022 * k * (1 - hold), -.034 * k), .0135 * k, .011 * k ** 3), phip=("pbody", (.003, .022 * k * (1 - hold), -.034 * k), (.002, .030 * k * (1 - hold), -.058 * k), .0125 * k, .008 * k ** 3),
                 phead=("pbody", (0, -.010 * k, .002), (.004, -.034 * k, -.010 * k), .0095 * k, .003 * k ** 3),
                 pt0=("phip", (.002, .030 * k * (1 - hold), -.058 * k), (.002, .032 * k * (1 - hold), -.085 * k), .0016 * k, .0004), pt1=("pt0", (.002, .032 * k * (1 - hold), -.085 * k), (.002, .034 * k * (1 - hold), -.110 * k), .0011 * k, .0003))
    return {n: (p, y(*a), y(*b), r * s, m) for n, (p, a, b, r, m) in T.items()}


def build(c, prey=None):
    B = bones(c); s = c["size"]; m = 4.6 * s ** 3 * c["build"]; kids = {}
    for n, (p, *_ ) in B.items(): kids.setdefault(p, []).append(n)
    R = dict(chest=.045, belly=.042, pelvis=.040, neck=.028, head=.038, jaw=.008, f1=.014, f2=.010, f3=.008, h1=.018, h2=.011, h3=.008, tail=.007)
    P = {}; pj = None
    if prey and prey_module():
        pj = prey_module(); jaw = B["jaw"][2] + np.array([0, 0, .010]) * s; P = pj.prey_bones(prey, s, jaw)          # held between the tips of the jaws
    elif prey:
        jaw = (B["jaw"][2] * .9 + B["jaw"][1] * .1) + np.array([.004, 0, .008]) * s
        P = prey_bones(prey["kind"], s * prey["scale"], prey["hold"], jaw)
    for n, v in P.items(): kids.setdefault(v[0], []).append(n)
    f = lambda v: " ".join(f"{x:.5f}" for x in v); act = []

    def node(n, o):
        pr = n in P; a, b = (P[n][1], P[n][2]) if pr else B[n][1:]; k = kind(n)
        x = f'<body name="{n}" pos="{f(a - o)}">'
        if n == "chest": x += '<freejoint name="root"/>'
        elif pr:                                                    # dead, limp: weak springs, some damping, held by the teeth
            g = 6 if P[n][0] == "jaw" else 1; j = pj.prey_joint(prey, n) if pj else {}; lm = j.get("limits")
            if j: x += f'<joint name="{n}" type="ball" damping="{j["damping"]:.8f}" stiffness="{j["stiffness"]:.8f}" armature="1e-6"' + (f' limited="true" range="0 {np.degrees(np.max(np.abs(lm))):.1f}"' if lm is not None else "") + "/>"
            else: x += f'<joint name="{n}" type="ball" damping="{P[n][4] * .012 * g:.7f}" stiffness="{P[n][4] * .05 * g:.7f}" armature="1e-6"/>'
        elif k == "tail":
            for ax, t in (("0 1 0", "y"), ("0 0 1", "z")): x += f'<joint name="{n}{t}" axis="{ax}" range="-40 40" limited="true" stiffness="{.10 * s:.4f}" damping="{.006 * s:.5f}" armature="2e-5"/>'
        else:
            for i, (ax, r, kp) in enumerate(JOINT[k]):
                q = kp * s ** 3 * 2.2; x += f'<joint name="{n}{i}" axis="{ax}" range="{-r} {r}" limited="true" damping="{q * .018:.5f}" armature="{q * 2e-5:.7f}"/>'
                act.append(f'<position name="{n}{i}" joint="{n}{i}" kp="{q:.4f}" forcerange="{-q * .9:.3f} {q * .9:.3f}"/>')
        r, w = (P[n][3], P[n][4]) if pr else (R[k] * s, MASS[k] * m)
        x += f'<geom type="capsule" fromto="0 0 0 {f(b - a)}" size="{r:.5f}" mass="{w:.6f}" contype="0" conaffinity="0"/>'
        if k in ("f3", "h3"): x += f'<geom name="{n}_foot" type="sphere" pos="{f([b[0] - a[0], 0, b[2] - a[2]])}" size="{.010 * s:.5f}" mass="{.004 * m:.5f}" contype="1" conaffinity="1" friction="1.4 .01 .001"/>'
        return x + "".join(node(q, a) for q in kids.get(n, [])) + "</body>"
    xml = f'''<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic"/><compiler angle="degree"/><worldbody>
    <geom name="floor" type="plane" size="20 20 .1" contype="1" conaffinity="1" friction="1.4 .01 .001"/>{node("chest", np.zeros(3))}</worldbody><actuator>{"".join(act)}</actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml), B, P


def ik(dx, dz, l1, l2, bend):
    """Two-link leg in the x-z plane: angles of both links from straight down (positive = foot forward)."""
    d = np.clip(np.hypot(dx, dz), abs(l1 - l2) + 1e-4, (l1 + l2) * .998); a = np.arctan2(dx, -dz)
    k = np.arccos(np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)); q1 = a + bend * k
    ex, ez = l1 * np.sin(q1), -l1 * np.cos(q1); return q1, np.arctan2(dx - ex, -(dz - ez))


class Path:
    """Smoothed polyline for the nose. s = distance walked; the last waypoint is extended straight on."""
    def __init__(p, w):
        w = np.array(w, float); d = w[-1] - w[-2]; w = np.r_[[w[0] - (w[1] - w[0]) / np.linalg.norm(w[1] - w[0])], w, [w[-1] + 2 * d / np.linalg.norm(d)]]
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]; p.s = np.arange(0, l[-1], .01); q = np.c_[np.interp(p.s, l, w[:, 0]), np.interp(p.s, l, w[:, 1])]
        k = np.hanning(43)[1:-1]; k /= k.sum(); pad = 20; e = np.r_[2 * q[0] - q[pad:0:-1], q, 2 * q[-1] - q[-2:-pad - 2:-1]]; p.q = np.c_[np.convolve(e[:, 0], k, "valid"), np.convolve(e[:, 1], k, "valid")]; p.s0 = 1.
    def at(p, s): s = s + p.s0; return np.array([np.interp(s, p.s, p.q[:, 0]), np.interp(s, p.s, p.q[:, 1])])


def default_plan(c): return dict(waypoints=[(-3., 0.), (0., 0.)], speed=[(3., c["speed"])], stops=[(.32, 2.)], look=[], through=True)


def simulate(c, prey=None, plan=None, seed=0):
    """Follow `plan` (see INTERFACE.md). Falls are retried with other small disturbances; stats["fell"] tells if all failed."""
    for k in range(6):
        r = _simulate(c, prey, plan or default_plan(c), seed + 1000 * k); r[0]["stats"]["tries"] = k + 1
        if not r[0]["stats"]["fell"]: break
    return r


def _simulate(c, prey, plan, seed):
    c = DEFAULT | c; rng = np.random.default_rng(seed); M, B, P = build(c, prey); D = mujoco.MjData(M); s = c["size"]; mass = M.body_mass.sum(); Mg = mass * 9.81
    bid = {n: M.body(n).id for n in [*B, *P]}; act = {M.actuator(i).name: i for i in range(M.nu)}; nose = B["jaw"][2][0] + .01 * s; tipv = B["jaw"][2] - B["jaw"][1] + np.array([.01, 0, 0]) * s; path = Path(plan["waypoints"])
    zc = B["chest"][1][2]; rest = {n: np.arctan2((b - a)[0], -(b - a)[2]) for n, (p, a, b) in B.items()}; ln = {n: np.hypot((b - a)[0], (b - a)[2]) for n, (p, a, b) in B.items()}
    sp = sorted(plan.get("speed") or [(3., c["speed"])]); sd, sv = [a for a, _ in sp], [b for _, b in sp]; stops = sorted([list(q) for q in plan.get("stops") or []], reverse=True); through = plan.get("through", True)
    if not through and (not stops or stops[-1][0] > .30): stops.append([.28, 2.])
    prog = nose_x0 = 0.; yaw_of = lambda a: np.arctan2(*(path.at(a - nose + .06) - path.at(a - nose - .10))[::-1])
    yaw = yaw_of(0.); p0 = path.at(-nose); D.qpos[:3] = [*p0, zc]; D.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    rot = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    hip = {l: B[l + "1"][1] - B["chest"][1] for l in LEGS}; home = {l: B[l + "3"][2] - B[l + "1"][1] for l in LEGS}
    for l in LEGS: home[l] = home[l] * [.75 if l[1] == "h" else .4, 1, 1]; home[l][1] = -np.sign(hip[l][1]) * .012 * s * c["narrow"]
    foot = {l: np.r_[(p0 + (rot(yaw) @ (hip[l] + home[l]))[:2]), 0.] for l in LEGS}; lift = {}; was = {l: False for l in LEGS}; fid = {l: M.geom(l + "3_foot").id for l in LEGS}
    t = 0.; v = 0. if plan.get("from_rest") else .85 * float(np.interp(-path.at(0.)[0], sd, sv)); D.qvel[:2] = rot(yaw)[:2, 0] * v; ph = rng.random(); wait = 0.; end = None; look = rng.uniform(-1, 1, 6); T, X, Q, F, W, H = [], [], [], [], [], []; cf = np.zeros(6); slip = []; hlook = np.zeros(2); push = rng.normal(0, .02, 2)
    hj = [j for j in range(M.njnt) if M.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not M.joint(j).name.startswith("tail")]; qa, rg = M.jnt_qposadr[hj], M.jnt_range[hj]; atl = np.zeros(len(hj))
    lim_t, lim_f = .04 * Mg, .15 * Mg; arrive = None
    while True:
        px = path.at(prog)[0]; left = -px; j = bid["jaw"]; true = -(D.xpos[j] + D.xmat[j].reshape(3, 3) @ tipv)[0] if T else -px      # nose to flap: planned, and real
        behind = float((cd - D.xpos[bid["chest"]])[:2] @ Ry[:2, 0]) if T else 0.
        if arrive is None and true <= .02: arrive = t
        if true < -.25 or left < -.6 or t > 40: break
        want = float(np.interp(left, sd, sv))
        if wait > 0: wait -= DT; want = 0.; 
        elif stops:
            gap = left - stops[0][0]
            if gap < .004 and v < .05: wait = stops.pop(0)[1]; want = 0.; end = t + wait if not stops and not through else None
            else: want = min(want, max(.03, np.sqrt(max(0., 2 * .9 * (gap - .002)))) if gap > 0 else 0.)
        if end is not None and t >= end: break
        v += np.clip(want - v, -3.5 * DT, 2. * DT); prog += v * DT * np.clip(1.5 - behind / .10, .25, 1); yaw += np.clip(yaw_of(prog) - yaw, -4 * DT, 4 * DT)
        cd = np.r_[path.at(prog - nose), zc]; Ry = rot(yaw); vel = Ry[:, 0] * v
        stride = s * c["leg"] * (.17 + .14 * min(max(v, .25), 1.5)); duty = float(np.clip(.72 - .16 * (v - .3), .52, .72)); per = np.clip(stride / max(v, .05), .22, .95)
        err = {l: np.linalg.norm((foot[l] - cd - Ry @ (hip[l] + home[l]))[:2]) for l in LEGS}; stepping = v > .04 or max(err.values()) > .022 * s or any(was.values())
        ph += DT / per * stepping; lag = .25 + .20 * np.clip((v - .9) / .6, 0, 1); off = dict(lh=0, lf=lag, rh=.5, rf=.5 + lag)
        R0 = D.xmat[bid["chest"]].reshape(3, 3); pit = np.arcsin(np.clip(-R0[2, 0], -1, 1)); rol = np.arctan2(R0[2, 1], R0[2, 2])
        for l in LEGS:
            u = (ph - off[l]) % 1; hind = l[1] == "h"; sw = u > duty and stepping and (was[l] or v > .04 or err[l] > .012 * s); h0 = cd + Ry @ hip[l]; w = (u - duty) / (1 - duty) if sw else u / duty
            if sw:
                if not was[l]: lift[l] = foot[l].copy()
                land = h0 + Ry @ home[l] + vel * (per * (1 - duty) * (1 - w) + per * duty / 2) + .06 * np.r_[D.qvel[:2] - vel[:2], 0]; land[2] = 0; e = w - np.sin(2 * np.pi * w) / (2 * np.pi)
                foot[l] = lift[l] * (1 - e) + land * e; foot[l][2] = .034 * s * np.sin(np.pi * w) ** 1.2 * (1 if hind else 1.15)
            else: foot[l][2] = -.0045 * s
            was[l] = sw; g = Ry.T @ (foot[l] - h0); dz = g[2] - (B[l + "3"][2][2] - zc - hip[l][2]) * 0 ; n1, n2, n3 = l + "1", l + "2", l + "3"
            g[2] = foot[l][2] + B[n3][2][2] - B[n1][1][2]; ab = np.arctan2(g[1], -g[2]); gz = -np.hypot(g[1], g[2])
            meta = rest[n3] + ((.55 if hind else -.85) * np.sin(np.pi * w) if sw else -.35 * (w - .4) * min(v / .3, 1))
            q1, q2 = ik(g[0] - ln[n3] * np.sin(meta), gz + ln[n3] * np.cos(meta), ln[n1], ln[n2], 1 if hind else -1)
            for n, q in ((n1 + "0", -(q1 - rest[n1])), (n1 + "1", ab), (n2 + "0", -((q2 - rest[n2]) - (q1 - rest[n1]))), (n3 + "0", -((meta - rest[n3]) - (q2 - rest[n2])))): D.ctrl[act[n]] = q
        m = min(v / .3, 1); sn = np.sin(2 * np.pi * ph); D.ctrl[act["belly1"]] = D.ctrl[act["pelvis1"]] = .05 * sn * m; D.ctrl[act["belly0"]] = .02 * np.sin(4 * np.pi * ph) * m
        a = np.zeros(2)
        for t0, t1, y_, p_ in plan.get("look") or []:
            if t0 <= t < t1: a = np.array([y_, p_])
        hlook += (a - hlook) * min(1, DT / .10)                     # a glance takes about a quarter of a second
        k = c["restless"]; ly = hlook[0] + .13 * k * (look[0] * np.sin(1.3 * t + 6 * look[1]) + look[2] * np.sin(2.9 * t + 6 * look[3])); lp = hlook[1] + .06 * k * np.sin(1.7 * t + 6 * look[4])
        nod = .025 * np.sin(4 * np.pi * ph + 1.) * m; yerr = np.arctan2(R0[1, 0], R0[0, 0]) - yaw; hp = c["head_low"]     # eyes and inner ear keep the head level: trunk pitch, roll and yaw are undone at the neck
        D.ctrl[act["neck0"]] = hp + .4 * lp - pit * .5 + nod; D.ctrl[act["head0"]] = -hp + c["head_pitch"] + .6 * lp - pit * .5 - nod * .6; D.ctrl[act["neck1"]] = .4 * ly - yerr * .5; D.ctrl[act["head1"]] = .6 * ly - yerr * .5; D.ctrl[act["head2"]] = .05 * look[5] - rol
        D.ctrl[act["jaw0"]] = c.get("jaw_open", .26) + .03 * max(0, np.sin(2.1 * t + look[1])) ** 8 if prey and prey.get("grip") != "collar" else 0.                                  # grip, with a rare re-grip
        b = bid["chest"]; om = D.cvel[b][:3]; tq = np.clip(np.array([Ry[0, 0] * -rol + Ry[0, 1] * -pit, Ry[1, 0] * -rol + Ry[1, 1] * -pit, -yerr]) * 3. * mass - om * .12 * mass, -lim_t, lim_t)
        fo = np.clip(mass * (60 * (cd - D.xpos[b]) + 12 * (vel - D.qvel[:3])), -lim_f, lim_f); fo[2] = 0; D.xfrc_applied[b] = [*fo, *tq]
        mujoco.mj_step(M, D); t += DT; atl += (D.qpos[qa] < rg[:, 0] + .01) | (D.qpos[qa] > rg[:, 1] - .01); W.append([np.linalg.norm(fo) / Mg, np.linalg.norm(tq) / Mg]); L = np.zeros(4)
        for i in range(D.ncon):
            mujoco.mj_contactForce(M, D, i, cf)
            for j, l in enumerate(LEGS):
                if fid[l] in (D.contact[i].geom1, D.contact[i].geom2): L[j] += cf[0]
        F.append(L / Mg); T.append(t); X.append(D.xpos.copy()); Q.append(D.xquat.copy()); H.append([true, v, D.xpos[b][0] - cd[0], np.hypot(*(D.xpos[b][:2] - cd[:2])), pit, rol]); slip.append([[*D.geom_xpos[fid[l]][:2]] for l in LEGS])
        if not np.isfinite(D.qpos).all() or D.xpos[b][2] < .6 * zc or abs(rol) > .8: break
    X, Q, F, W, H, slip = map(np.array, (X, Q, F, W, H, slip)); k = 4; n0 = min(150, len(X) // 3); fell = bool(X[-1, bid["chest"], 2] < .6 * zc or abs(H[-1, 5]) > .8 or t > 40)
    down = (F[1:] > .03) & (F[:-1] > .03); sv_ = np.linalg.norm(np.diff(slip, axis=0), axis=2); hz = X[:, bid["head"], 2]
    mid = np.where((H[:, 0] < 2.2) & (H[:, 0] > 1.4))[0]
    st = dict(fell=fell, walk_speed=float((H[mid[0], 0] - H[mid[-1], 0]) / max(1e-6, (mid[-1] - mid[0]) * DT)) if len(mid) > 1 else -1., duration=t, arrive=arrive if arrive is not None else -1., chest_drop_mm=1000 * (zc - X[n0:, bid["chest"], 2].mean()), head_bob_mm=1000 * hz[n0:].std(), path_err_max_mm=1000 * np.abs(H[n0:, 3]).max(), lag_mm=1000 * np.abs(H[n0:, 2]).mean(),
              legs_carry=F[n0:].sum(1).mean(), help_force=W[n0:, 0].mean(), help_force_max=W[n0:, 0].max(), help_torque_m=W[n0:, 1].mean(), feet_down=(F[n0:] > .03).sum(1).mean(), slip_share=float(sv_[n0:][down[n0:]].sum() / max(1e-6, prog)) / 4, pitch_deg=np.degrees(H[n0:, 4].std()), roll_deg=np.degrees(H[n0:, 5].std()), at_limit=float((atl / len(T)).max()), mass_kg=mass)
    return dict(t=np.array(T)[::k], pos=X[::k].astype(np.float32), quat=Q[::k].astype(np.float32), names=[M.body(i).name for i in range(M.nbody)], grf=F[::k].astype(np.float32), left=H[::k, 0].astype(np.float32), speed=np.gradient(-np.convolve(np.pad(H[:, 0], 50, mode="edge"), np.ones(101) / 101, "valid"), DT)[::k].astype(np.float32), stats={a: (b if isinstance(b, bool) else float(b)) for a, b in st.items()}), B, P


DEFAULT = dict(size=1., body_len=1., leg=1., neck_up=.045, tail_up=35, tail_len=1., chest_w=1., build=1., speed=.8, narrow=.5, restless=.5, head_low=.15, head_pitch=.1)
if __name__ == "__main__":
    import sys
    for v in (.4, .8, 1.2, 1.5):
        r, B, P = simulate(DEFAULT | dict(speed=v), dict(kind="rat", scale=1., hold=.4) if "prey" in sys.argv else None); print(v, {k: round(q, 3) for k, q in r["stats"].items()}, flush=True)
