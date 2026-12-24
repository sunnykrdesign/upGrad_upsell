"""Builds, rigs, animates and exports the leather-jacket character.
   python3 build.py  ->  character.glb (+ character.blend)      needs: bpy numpy scipy scikit-image pillow"""
import bpy, math, os, sys
import numpy as np
from mathutils import Matrix, Quaternion, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sculpt import *
bpy.ops.wm.read_factory_settings(use_empty=True)
rng = np.random.default_rng(7)

# ------------------------------------------------------------------ textures
def image(name, arr, colour):
    h, w = arr.shape[:2]
    im = bpy.data.images.new(name, w, h); im.colorspace_settings.name = 'sRGB' if colour else 'Non-Color'
    im.pixels.foreach_set(np.dstack([arr, np.ones((h, w))]).astype('f4').ravel()); im.pack(); return im
def normal_map(h, s):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * s; dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * s
    n = np.dstack([-dx, -dy, np.ones_like(h)]); return n / np.linalg.norm(n, axis=2, keepdims=True) * .5 + .5
def leather_height(S=512, n=1500):
    p = rng.random((n, 2)); t = cKDTree(p, boxsize=1)
    g = np.stack(np.meshgrid(np.arange(S) / S, np.arange(S) / S), -1)
    d = t.query(g.reshape(-1, 2), k=2)[0]; return np.clip((d[:, 1] - d[:, 0]).reshape(S, S) * 60, 0, 1) ** .6
def weave_height(S=256):
    y, x = np.mgrid[0:S, 0:S] / S * 2 * np.pi
    return .5 + .5 * np.sin((x + y) * 24) * (.7 + .3 * np.sin((x - y) * 24))
LEATHER = image('leather_n', normal_map(leather_height(), 1.1), False)
WEAVE = image('weave_n', normal_map(weave_height(), .5), False)
def stripe_image(n=1024):      # v spans z 2..4; crisp stripes, plain above the top one
    z = 2 + (np.arange(n) + .5) / n * 2; q = (z - 2.62) / .146; k = ((np.abs(q - np.round(q)) * .146 < .028) & (z < 3.70))[:, None, None]
    rgb = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.broadcast_to(np.where(k, rgb('#1c1f22'), rgb('#ece5d8')), (n, 16, 3))
STRIPES = image('stripes', stripe_image(), True)
def lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def material(name, col, rough, metal=0, nmap=None, nstr=1., vcol=False, tex=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*lin(col), 1)
    b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    if nmap:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = nmap
        n = nt.nodes.new('ShaderNodeNormalMap'); n.inputs[0].default_value = nstr
        nt.links.new(t.outputs[0], n.inputs[1]); nt.links.new(n.outputs[0], b.inputs['Normal'])
    if tex:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = tex; nt.links.new(t.outputs[0], b.inputs['Base Color'])
    if vcol:
        a = nt.nodes.new('ShaderNodeVertexColor'); a.layer_name = 'Col'; nt.links.new(a.outputs[0], b.inputs['Base Color'])
    return m
M = dict(
    skin=material('Skin', '#ffffff', .48, vcol=True),
    hair=material('Hair', '#3b261d', .42),
    black=material('EyesBrows', '#16181a', .5),
    jacket=material('JacketLeather', '#603722', .5, nmap=LEATHER, nstr=.55),
    wool=material('Shearling', '#d9c3a4', .95),
    shirt=material('Shirt', '#ffffff', .85, tex=STRIPES),
    denim=material('Denim', '#1d2324', .72, nmap=WEAVE, nstr=.5),
    cuff=material('DenimCuff', '#7d7f7c', .8, nmap=WEAVE, nstr=.5),
    belt=material('Belt', '#141516', .42, nmap=LEATHER, nstr=.4),
    metal=material('Metal', '#d4d2cc', .28, 1),
    tape=material('ZipTape', '#1a1614', .8),
    boot=material('BootLeather', '#7a4229', .4, nmap=LEATHER, nstr=.35),
    sole=material('Sole', '#5a3122', .65),
    welt=material('Welt', '#c89d6c', .7),
    lace=material('Laces', '#121212', .7))

# ------------------------------------------------------------------ mesh -> blender
PARTS = []
def add(name, mat, v, f, weights, tris=None, sdf=None, uv=0, colour=None, smooth=True):
    v = np.asarray(v, float); me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], [tuple(int(i) for i in q) for q in f]); me.validate()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    if tris and len(f) > tris:
        d = ob.modifiers.new('d', 'DECIMATE'); d.ratio = tris / len(f)
        me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        ob.modifiers.clear(); ob.data = me2; me2.name = name; me = me2
    if smooth: me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    P = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3)
    if sdf is not None: me.normals_split_custom_set_from_vertices(grad(sdf, P, .006).tolist())
    if uv:
        L = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', L)
        N = np.empty(len(me.polygons) * 3); me.polygons.foreach_get('normal', N); N = np.abs(N.reshape(-1, 3))
        C = np.empty(len(me.polygons), int); me.polygons.foreach_get('loop_total', C)
        ax = np.repeat(N.argmax(1), C); q = P[L] * (1 if callable(uv) else uv)
        U = np.where((ax == 0)[:, None], q[:, [1, 2]], np.where((ax == 1)[:, None], q[:, [0, 2]], q[:, [0, 1]]))
        if callable(uv): U = uv(P[L])
        me.uv_layers.new(name='UVMap').data.foreach_set('uv', U.ravel())
    if colour is not None:
        a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        a.data.foreach_set('color', np.c_[colour(P), np.ones(len(P))].astype('f4').ravel())
    me.materials.append(M[mat])
    if isinstance(weights, str): weights = {weights: lambda p: np.ones(len(p))}
    for g, fn in weights.items():
        vg = ob.vertex_groups.new(name=g); w = np.round(fn(P), 2)
        for u in np.unique(w):
            if u > 0: vg.add(np.nonzero(w == u)[0].tolist(), float(u), 'REPLACE')
    PARTS.append(ob); print(f'{name:16s}{len(me.polygons):7d}', flush=True); return ob
def carve(name, mat, f, lo, hi, res, tris, weights, **k): 
    v, t = mesh(f, lo, hi, res); return add(name, mat, v, t, weights, tris, f, **k)
def flip(f, s): return lambda p: f(p * V(s, 1, 1))
def box_mesh(c, half, R=np.eye(3)):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    return s @ R.T + c, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
def join(ms):
    v, f, o = [], [], 0
    for a, b in ms: v.append(a); f += [tuple(i + o for i in q) for q in b]; o += len(a)
    return np.vstack(v), f
SIDES = (('R', -1), ('L', 1))      # character's own right is image left

# ------------------------------------------------------------------ head
def skull(p):
    q = p.copy(); q[:, 0] *= 1 + .035 * (p[:, 2] - 4.9)
    d = rbox(q, (0, 0, 4.98), (.875, .80, .86), .40)
    return smax(d, length(p - V(0, 3.2, 4.95)) - 4.03, .12)          # gently domed face
def head(p):
    d = skull(p); a = np.abs(p[:, 0]); q = np.c_[a, p[:, 1:]]
    ear = ellipsoid(q, (.975, .06, 4.72), (.275, .17, .32))
    ear = smax(ear, -ellipsoid(q, (1.03, -.16, 4.73), (.17, .075, .21)), .06)
    return smin(d, ear, .06)
SKIN, BLUSH, WARM = lin('#e2aa83'), lin('#dd6248'), lin('#d48e66')
def skin_col(p):
    a = np.abs(p[:, 0]); r = np.sqrt(((a - .62) / .27) ** 2 + ((p[:, 2] - 4.53) / .22) ** 2)
    b = (np.exp(-r ** 2 * 1.1) * .68 * step(.15, -.35, p[:, 1]))[:, None]
    w = (step(.95, 1.2, a) * .35 * (p[:, 2] > 4))[:, None]
    c = SKIN * (1 - w) + WARM * w; return c * (1 - b) + BLUSH * b
carve('Head', 'skin', head, (-1.35, -1.0, 4.0), (1.35, 1.0, 5.95), .02, 16000, 'head', colour=skin_col)
carve('Neck', 'skin', lambda p: smax(length(p[:, :2]) - .26, np.abs(p[:, 2] - 3.9) - .42, .03),
      (-.35, -.35, 3.4), (.35, .35, 4.4), .025, 900, 'neck', colour=lambda p: np.tile(lin('#d59b75'), (len(p), 1)))
for n, s in SIDES:
    eye = flip(lambda p: smax(np.hypot(p[:, 0] - .385, p[:, 2] - 4.90) - .182, np.abs(skull(p)) - .032, .03), s)
    brow = flip(lambda p: smax(rrect2(p[:, 0], p[:, 2], .395, 5.155, .305, .08, .06), np.abs(skull(p)) - .085, .05), s)
    lo, hi = sorted((s * .03, s * .80))
    carve('Eye.' + n, 'black', eye, (lo, -1.0, 4.65), (hi, -.55, 5.15), .0125, 1200, 'head')
    carve('Brow.' + n, 'black', brow, (lo, -1.0, 5.0), (hi, -.5, 5.3), .0125, 1500, 'head')

# ------------------------------------------------------------------ hair
def form(p):      # the overall mass the locks lie on
    d = skull(p) - .085
    d = smin(d, ellipsoid(p, (-.02, .02, 5.72), (.90, .78, .50)), .15)
    return smin(d, ellipsoid(p, (.12, -.1, 5.9), (.72, .6, .42)), .15)
def cap(p):
    a = np.abs(p[:, 0]); d = np.maximum(form(p), -(skull(p) + .03))
    face = np.maximum.reduce([rrect2(a, p[:, 2], 0, 4.7, .80, .98, .12), p[:, 1] + .28])      # window for the face
    d = smax(d, -face, .04)
    line = 4.42 + .42 * step(.30, .05, p[:, 1]) - .06 * step(-.3, -.6, p[:, 1])               # nape -> over ear -> sideburn
    d = smax(d, line - p[:, 2], .04)
    return groove(d, p[:, 2] - 5.04 - .18 * p[:, 1], .02, .02)
carve('HairBase', 'hair', cap, (-1.15, -1.1, 4.3), (1.15, 1.15, 6.5), .02, 11000, 'head')
locks = []
def lock(P, w, h, tip=.35, root=.6, proj=0, n=34, lift=0.):
    C = catmull(P, n)
    if proj: C[:proj] = project(form, C[:proj])
    N = grad(form, C); u = np.linspace(0, 1, n)
    C = C + N * lift
    prof = np.minimum(1, root + (1 - root) * step(0, .25, u)) * (1 - (1 - tip) * step(.55, 1, u))
    end = np.sqrt(np.clip(1 - np.clip((u - .95) / .05, 0, 1) ** 2, .004, 1)) * np.sqrt(np.clip(1 - np.clip((.05 - u) / .05, 0, 1) ** 2, .004, 1))
    locks.append(sweep(C, N, w * prof * end, h * prof * end))
# quiff: rises off the hairline, rolls over to the character's left
Q = [  # start x, crest(x,y,z), end(x,y,z), width
    (-.70, (-.60, -.42, 6.13), (-.12, .30, 6.30), .125),
    (-.57, (-.42, -.48, 6.31), (.27, .16, 6.47), .125),
    (-.43, (-.24, -.55, 6.36), (.45, .02, 6.46), .12),
    (-.30, (-.06, -.62, 6.33), (.62, -.10, 6.38), .12),
    (-.17, (.12, -.70, 6.24), (.78, -.22, 6.26), .12),
    (-.04, (.30, -.76, 6.12), (.91, -.32, 6.12), .13)]
for i, (x, c, e, w) in enumerate(Q):
    m = [(x + (c[0] - x) * .3), -.90 - .02 * i, 5.72 + (c[2] - 5.72) * .5]
    k = [(c[0] + e[0]) / 2, (c[1] + e[1]) / 2, max(c[2], e[2]) + .05]
    lock([(x, -.80, 5.66), m, c, k, e], w, .13, tip=.5, root=.85)
lock([(.02, -.84, 5.71), (.28, -.97, 5.84), (.62, -.88, 5.97), (.90, -.62, 6.05), (1.05, -.42, 6.15)], .17, .13, tip=.42, root=.5)
lock([(.18, -.82, 5.70), (.50, -.90, 5.75), (.80, -.74, 5.82), (.99, -.40, 5.90), (1.04, .0, 5.92)], .12, .10, tip=.5, root=.45)
# crown runs unbroken from behind the quiff down to the nape
for i in range(8):
    k = (i - 3.5) / 3.5; j = .05 * (i % 2)
    lock([(k * .60 - .10, -.10, 6.3), (k * .72 - .02, .35, 6.25), (k * .78 + .02, .80, 5.75), (k * .74, .98, 5.2), (k * .66, .95, 4.80 + j), (k * .60, .92, 4.42 + j)],
         .135, .075, tip=.45, root=.7, proj=48, n=48)
# sides comb back and down, tucking under the crown
for s in (-1, 1):
    for i in range(6):
        z = 6.10 - i * .165
        lock([(s * .90, -.60, z + .02), (s * .97, -.42, z - .01), (s * 1.0, -.15, z - .07), (s * 1.0, .25, z - .17), (s * .88, .66, z - .31), (s * .60, .95, z - .45)],
             .108, .07, tip=.55, root=.8, proj=40, n=40)
v, f = join(locks); add('HairLocks', 'hair', v, f, 'head')

# ------------------------------------------------------------------ torso
def shirt(p):
    d = rbox(p, (0, 0, 2.98), (.62, .47, .84), .30)
    d = smin(d, smax(length(p[:, :2] * V(1, 1.05)) - .345, np.abs(p[:, 2] - 3.70) - .13, .03), .08)
    return smax(d, -(length(p[:, :2]) - .245), .02)
carve('Shirt', 'shirt', shirt, (-.7, -.6, 2.1), (.7, .6, 3.9), .016, 9000, 'spine', uv=lambda p: np.c_[p[:, 0] * .5 + .5, (p[:, 2] - 2) / 2])

def shell(p):     # jacket silhouette
    t = np.clip((p[:, 2] - 2.1) / 1.7, 0, 1); q = p.copy()
    q[:, 0] /= 1.02 - .13 * t; q[:, 1] /= 1.04 - .10 * t
    return rbox(q, (0, 0, 2.86), (.86, .62, 1.02), .36) * .92
def jacket_solid(p):
    d = shell(p); a = np.abs(p[:, 0]); fr = p[:, 1] < 0; z = p[:, 2]
    d = d - .022 * step(2.41, 2.37, z)                                               # hem band
    d = groove(d, z - 2.40, .03, .018); d = groove(d, z - 2.21, .012, .012)
    pocket = rrect2(a, z, .645, 2.74, .125, .315, .03)
    d = np.where(fr, d - .016 * step(.012, -.012, pocket), d)
    d = np.where(fr, groove(d, pocket + .045, .014, .012), d)
    d = np.where(fr, groove(d, (p[:, 0] - .475) + 1e3 * (z > 3.25), .016, .012), d)
    d = np.where(~fr, groove(d, z - 3.28 + .10 * a, .02, .014), d)                   # back yoke
    d = np.where(~fr, groove(d, p[:, 0] + 1e3 * (z > 3.28), .016, .012), d)
    return groove(d, p[:, 1] - .02 + 1e3 * (z > 3.3), .014, .012)                    # side seam
def jacket(p):
    d = smax(jacket_solid(p), -(shell(p) + .10), .03)
    d = smax(d, 2.13 - p[:, 2], .04)
    d = smax(d, -np.maximum(np.abs(p[:, 0]) - .245, p[:, 1]), .035)
    return smax(d, -(length(p[:, :2] * V(1, 1.1)) - .40), .03)
carve('Jacket', 'jacket', jacket, (-1.05, -.85, 2.05), (1.05, .85, 3.95), .0145, 42000, 'spine', uv=1.1)

# shearling: folded collar, lapels, facing strip
wool = Wool((-1.1, -1.1, 2.0), (1.1, 1.1, 4.4), .052)
def collar(p):
    x, y, z = p.T; a = np.abs(x)
    r = np.hypot(x, y * 1.12); fr = step(.1, -.45, y)
    r1, z1 = .75 + .10 * fr, 3.72 - .07 * fr
    A = np.stack([np.full_like(r, .37), np.full_like(r, 4.12) - .02 * fr], -1); B = np.stack([r1, z1], -1)
    q = np.stack([r, z], -1); ab = B - A; t = np.clip(((q - A) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    bow = .06 * np.sin(np.pi * t)
    d = length(q - A - t[:, None] * ab - np.stack([bow, bow], -1)) - .085
    gap = np.minimum(.29 + .10 * np.clip((4.0 - z), 0, 1) - a, -y)                    # open at the front
    return smax(d, gap, .06) - .022 * wool(p)
def lapel(p):
    a = np.abs(p[:, 0])
    out = poly2(a, p[:, 2], [(.29, 3.79), (.52, 3.68), (.765, 3.47), (.50, 3.22), (.36, 3.04), (.27, 2.86), (.232, 2.86), (.232, 3.6)])
    strip = rrect2(a, p[:, 2], .262, 2.6, .02, .42, .015)
    s = shell(p)
    d = smax(out, np.abs(s - .05) - .055, .05)
    d = np.minimum(d, smax(strip, np.abs(s - .0) - .03, .02))
    return np.maximum(d, p[:, 1]) - .020 * wool(p) * step(.05, -.02, out)
carve('Collar', 'wool', collar, (-1.05, -1.0, 3.45), (1.05, .95, 4.35), .0145, 30000, 'spine')
carve('Lapels', 'wool', lapel, (-.88, -.9, 2.12), (.88, -.0, 3.9), .0125, 24000, 'spine')
def studs(p):
    a = np.abs(p[:, 0]); return smax(np.hypot(a - .66, p[:, 2] - 3.47) - .024, np.abs(shell(p) - .11) - .022, .012)
carve('LapelStuds', 'black', studs, (-.75, -.8, 3.4), (.75, -.2, 3.55), .008, 700, 'spine')

# zippers: tape + individual teeth riding the leather surface
teeth, tape = [], []
def zipper(P, step_=.036, off=.03, w=.020):
    P = np.array(P, float); s = np.r_[0, np.cumsum(length(np.diff(P, axis=0)))]
    u = np.arange(0, s[-1], step_); x, z = np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])
    C = march_front(lambda q: shell(q) - off, x, z); N = grad(shell, C)
    T = np.gradient(C, axis=0); T /= length(T)[:, None]
    for c, n, t in zip(C, N, T):
        b = np.cross(t, n); teeth.append(box_mesh(c, V(w, .010, .016), np.stack([b, t, n], -1)))
    tape.append(sweep(C - N * .012, N, np.full(len(C), w * 1.75), np.full(len(C), .014), 8))
    return C[-1]
end = zipper([(-.775, 3.43), (-.51, 3.17), (-.50, 3.10), (-.50, 2.12)], off=.034)
zipper([(-.243, 2.84), (-.243, 2.13)], off=.02, w=.017); zipper([(.243, 2.84), (.243, 2.13)], off=.02, w=.017)
teeth.append(box_mesh(end + V(0, -.02, .02), V(.032, .02, .04)))
teeth.append(box_mesh(end + V(0, -.03, -.07), V(.018, .008, .055)))
v, f = join(teeth); add('ZipTeeth', 'metal', v, f, 'spine', smooth=False)
v, f = join(tape); add('ZipTape', 'tape', v, f, 'spine')

# belt
def hipsec(p, g=0.): return rbox(p, (0, 0, 2.25), (.655 + g, .485 + g, 2), .34 + g)
carve('Belt', 'belt', lambda p: smax(np.abs(hipsec(p, .03)) - .035, np.abs(p[:, 2] - 2.455) - .095, .02),
      (-.8, -.65, 2.3), (.8, .65, 2.6), .016, 3000, 'hips', uv=1.1)
def buckle(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]; d = rrect2(x, z, 0, 2.455, .105, .095, .025)
    ring = smax(np.abs(d + .016) - .016, np.abs(y + .565) - .022, .012)
    return np.minimum(ring, capsule(p, (-.09, -.585, 2.455), (.02, -.585, 2.455), .013))
carve('Buckle', 'metal', buckle, (-.13, -.63, 2.33), (.13, -.52, 2.58), .0055, 2600, 'hips')

# ------------------------------------------------------------------ arms
SH, WR = V(.70, 0, 3.50), V(1.125, -.03, 2.10); AX = (WR - SH) / np.linalg.norm(WR - SH)
def arm_t(p): return (p * V(1, 1, 1) - SH) @ AX
LEN = np.linalg.norm(WR - SH)
def sleeve(p):
    t = arm_t(p); r = length(p - SH - t[:, None] * AX); u = np.clip(t / LEN, 0, 1)
    R = .275 + .035 * np.sin(u * np.pi * .9) - .01 * u
    d = np.where(t < 0, length(p - SH) - .275, (r - R) * .98)
    d = d - .025 * step(LEN - .335, LEN - .31, t)                                     # turned-back cuff
    d = groove(d, t - (LEN - .345), .025, .016); d = groove(d, t - (LEN - .255), .014, .012)
    for c, k in ((.60, .4), (.72, -.35)):                                             # elbow creases
        d = groove(d, t - c * LEN * .95 - k * (p[:, 1]), .012 * step(-.05, .2, p[:, 1] + .1), .03)
    d = groove(d, p[:, 1] - .16 + 1e3 * (t > LEN - .35), .010, .012)
    d = smax(d, t - LEN, .05)
    return smax(d, -smax(r - .225, LEN - .13 - t, .02), .03)
def hand(p):
    d = capsule(p, (1.13, -.02, 2.15), (1.14, -.03, 1.93), .165, .19)
    d = smin(d, ellipsoid(p, (1.15, -.02, 1.84), (.19, .19, .24)), .08)
    d = smin(d, capsule(p, (1.13, -.04, 1.67), (.955, -.13, 1.60), .135, .105), .07)        # curled fingers
    return smin(d, capsule(p, (1.05, -.15, 2.0), (.905, -.25, 1.80), .115, .095), .045)     # thumb

for n, s in SIDES:
    el = lambda p, s=s: step(.42 * LEN, .66 * LEN, arm_t(p * V(s, 1, 1)))
    W = {'upper_arm.' + n: lambda p, e=el: 1 - np.round(e(p), 2), 'forearm.' + n: el}
    lo, hi = sorted((s * .3, s * 1.6))
    carve('Sleeve.' + n, 'jacket', flip(sleeve, s), (lo, -.45, 1.9), (hi, .45, 3.9), .0165, 11000, W, uv=1.1)
    lo, hi = sorted((s * .7, s * 1.45))
    carve('Hand.' + n, 'skin', flip(hand, s), (lo, -.45, 1.4), (hi, .3, 2.4), .018, 4000, 'hand.' + n,
          colour=lambda p: np.tile(lin('#d9a07a'), (len(p), 1)))

# ------------------------------------------------------------------ trousers
def trousers(p):
    a = np.abs(p[:, 0]); q = np.c_[a, p[:, 1:]]; z = p[:, 2]
    hips = smax(hipsec(p, .015), np.abs(z - 2.27) - .27, .05)
    leg = np.stack([a - .415, p[:, 1] - .01], -1); w = .322 + .012 * step(1.7, 1.0, z)
    d = (np.abs(leg) ** 2.6).sum(-1) ** (1 / 2.6) - w
    for h in (1.66, 1.50): d = groove(d, z - h, .024, .014)
    d = d - .008 * step(1.52, 1.50, z) * 0 - .010 * (step(1.50, 1.52, z) - step(1.64, 1.66, z))
    d = groove(d, p[:, 1] - .01 + 1e3 * (a < .4), .012, .012)
    d = smax(d, np.maximum(z - 2.35, .95 - z), .02)
    d = smin(d, hips, .10)
    d = np.where(p[:, 1] < 0, groove(d, p[:, 0] - .005 + 1e3 * ((z > 2.36) | (z < 1.98)), .02, .012), d)
    for k in (.05, .14):                                                              # crotch creases
        d = np.where(p[:, 1] < 0, groove(d, (z - 2.02 + k * .6) - (a - .1) * (.55 - k), .014 * step(.42, .12, a) * step(.05, .1, a), .016), d)
    return d
def w_leg(s, lo, hi):   # share of a point owned by one leg between two heights
    return lambda p: step(hi, lo, p[:, 2]) * step(-.02, .02, s * p[:, 0])
W = {'hips': lambda p: 1 - np.round(step(2.18, 1.92, p[:, 2]), 2)}
for n, s in SIDES:
    W['thigh.' + n] = lambda p, s=s: np.round(step(2.18, 1.92, p[:, 2]), 2) * (s * p[:, 0] > 0) * (1 - np.round(step(1.72, 1.42, p[:, 2]), 2))
    W['shin.' + n] = lambda p, s=s: np.round(step(1.72, 1.42, p[:, 2]), 2) * (s * p[:, 0] > 0)
carve('Trousers', 'denim', trousers, (-.95, -.7, .9), (.95, .7, 2.6), .0165, 44000, W, uv=2.)
def cuff(p):
    a = p[:, 0] - .415; d = (np.abs(np.stack([a, p[:, 1] - .01], -1)) ** 2.6).sum(-1) ** (1 / 2.6)
    d1 = smax(np.abs(d - .305) - .062, np.abs(p[:, 2] - .985) - .128, .035)
    return groove(d1, p[:, 2] - 1.085, .008, .010)

# ------------------------------------------------------------------ boots
BX = .43
def outline(p, g=0.):    # boot footprint, toe towards the camera
    q = np.stack([p[:, 0] - BX, p[:, 1]], -1)
    return smin(length(q - V(0, -.42)) - .335 - g, smin(length(q - V(0, .16)) - .29 - g, np.maximum(np.abs(q[:, 0]) - .30 - g, np.abs(q[:, 1] + .13) - .3), .08), .05)
def boot_body(p):
    x = p[:, 0] - BX; y, z = p[:, 1], p[:, 2]
    shaft = (np.abs(np.stack([x, y - .06], -1)) ** 2.3).sum(-1) ** (1 / 2.3) - (.315 - .02 * step(.4, .9, z))
    shaft = smax(shaft, z - .95, .03)
    toe = ellipsoid(p, (BX, -.40, .30), (.335, .36, .30)); mid = ellipsoid(p, (BX, -.10, .34), (.315, .5, .34))
    d = smin(smin(toe, mid, .06), shaft, .10); return smax(d, .20 - z, .03)
def toeline(p):          # curved vamp seam between toe cap and upper
    x = p[:, 0] - BX; return p[:, 1] + .30 + .9 * x * x - .55 * (p[:, 2] - .55)
def boot(p):
    d = boot_body(p); x = p[:, 0] - BX; y, z = p[:, 1], p[:, 2]; k = toeline(p)
    d = d - .020 * step(-.012, .012, k); d = groove(d, k - .045, .010, .010)
    tongue = np.maximum.reduce([np.abs(x) - (.115 + .05 * np.clip(z - .5, 0, 1)), y, .47 - z])
    d = d + .035 * step(.012, -.012, tongue)
    d = groove(d, np.where((y < 0) & (z > .47), np.abs(tongue - .085), 9), .010, .009)
    return groove(d, np.where(y > .1, np.abs(x) - .10, 9), .010, .010)
def welt(p): return smax(outline(p, .045), np.abs(p[:, 2] - .195) - .034, .018)
def sole(p):
    d = smax(outline(p, .055), np.abs(p[:, 2] - .085) - .085, .015); x, y, z = p[:, 0] - BX, p[:, 1], p[:, 2]
    d = groove(d, z - .118, .012, .009)
    ang = np.arctan2(x, -(y + .13)) * 1.0; n = 16; cell = np.abs((ang / (2 * np.pi) * n + .5) % 1 - .5) * 2 * np.pi / n * np.hypot(x, y + .13)
    notch = np.maximum(np.maximum(cell - .024, z - .085), -(outline(p, .055) + .05))
    return smax(d, -notch, .008)
def laces(s):
    out = []
    for i, z in enumerate((.56, .65, .74, .83)):
        for a, b, dz in ((-1, 1, .035), (1, -1, .035)):
            if i == 3 and a > 0: dz = 0
            u = np.linspace(-1, 1, 15); x = BX + u * a * (.155 + .02 * i); zz = z + (u + 1) / 2 * dz * 1.6 - .02
            C = march_front(lambda q: boot_body(q) - .036, x, zz)
            C = C - np.outer(1 - u ** 2, V(0, .012 + .012 * (a > 0), 0)); C[:, 0] *= s
            N = np.tile(V(0, -1, .3), (15, 1)); out.append(sweep(C, N, np.full(15, .022), np.full(15, .017), 8))
    return join(out)
def eyelets(p):
    d = np.full(len(p), 9.); x = np.abs(p[:, 0] - BX)
    for i, z in enumerate((.55, .645, .74, .835)):
        e = np.hypot(np.hypot(x - (.17 + .02 * i), p[:, 2] - z) - .020, boot_body(p) - .024) - .009
        d = np.minimum(d, np.where(p[:, 1] < 0, e, 9.))
    return d
for n, s in SIDES:
    b = sorted((s * (-.02), s * .88)); g = lambda z0, z1, y0=-.95, y1=.6: ((b[0], y0, z0), (b[1], y1, z1))
    carve('Cuff.' + n, 'cuff', flip(cuff, s), *g(.8, 1.2, -.5, .5), .0165, 4000, 'shin.' + n, uv=2.)
    carve('Boot.' + n, 'boot', flip(boot, s), *g(.15, 1.0), .0135, 13000, 'foot.' + n, uv=1.3)
    carve('Welt.' + n, 'welt', flip(welt, s), *g(.13, .26), .012, 2500, 'foot.' + n)
    carve('Sole.' + n, 'sole', flip(sole, s), *g(-.03, .2), .0125, 7000, 'foot.' + n)
    carve('Eyelets.' + n, 'metal', flip(eyelets, s), *g(.48, .9, -.7, 0), .0075, 2400, 'foot.' + n)
    v, f = laces(s); f = f if s > 0 else [q[::-1] for q in f]; add('Laces.' + n, 'lace', v, f, 'foot.' + n)

# ------------------------------------------------------------------ rig
arm = bpy.data.armatures.new('Rig'); rig = bpy.data.objects.new('Character', arm)
bpy.context.scene.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
def bone(n, a, b, parent=None):
    e = arm.edit_bones.new(n); e.head, e.tail = a, b
    if parent: e.parent = arm.edit_bones[parent]
bone('root', (0, 0, 0), (0, .5, 0)); bone('hips', (0, 0, 2.1), (0, 0, 2.4), 'root')
bone('spine', (0, 0, 2.4), (0, 0, 3.6), 'hips'); bone('neck', (0, 0, 3.6), (0, 0, 4.05), 'spine'); bone('head', (0, 0, 4.05), (0, 0, 5.9), 'neck')
for n, s in SIDES:
    m = V(s, 1, 1); el = SH + AX * LEN * .54
    bone('upper_arm.' + n, SH * m, el * m, 'spine'); bone('forearm.' + n, el * m, WR * m, 'upper_arm.' + n)
    bone('hand.' + n, WR * m, (WR + AX * .4) * m, 'forearm.' + n)
    bone('thigh.' + n, (s * .415, 0, 2.05), (s * .415, 0, 1.57), 'hips'); bone('shin.' + n, (s * .415, 0, 1.57), (s * .43, .05, .75), 'thigh.' + n)
    bone('foot.' + n, (s * .43, .05, .75), (s * .43, -.4, .2), 'shin.' + n)
bpy.ops.object.mode_set(mode='OBJECT')
for ob in PARTS:
    ob.parent = rig; ob.modifiers.new('Armature', 'ARMATURE').object = rig

# ------------------------------------------------------------------ animation (rotations given about character axes)
FPS = 30; bpy.context.scene.render.fps = FPS
REST = {b.name: b.matrix_local.to_3x3().to_quaternion() for b in arm.bones}
for pb in rig.pose.bones: pb.rotation_mode = 'QUATERNION'
rig.animation_data_create()
def eul(x=0, y=0, z=0):
    r = math.radians; return Quaternion((0, 0, 1), r(z)) @ Quaternion((0, 1, 0), r(y)) @ Quaternion((1, 0, 0), r(x))
def clip(name, frames, fn, step_=2):
    act = bpy.data.actions.new(name); rig.animation_data.action = act
    for f in range(0, frames + 1, step_):
        pose, move = fn(f / frames)
        for pb in rig.pose.bones:
            q = REST[pb.name]; pb.rotation_quaternion = q.inverted() @ eul(*pose.get(pb.name, (0, 0, 0))) @ q
            pb.keyframe_insert('rotation_quaternion', frame=f)
        h = rig.pose.bones['hips']; h.location = REST['hips'].inverted() @ Vector(move); h.keyframe_insert('location', frame=f)
    tr = rig.animation_data.nla_tracks.new(); tr.name = name; tr.strips.new(name, 0, act); rig.animation_data.action = None; tr.mute = True
S = lambda t, k=1, o=0: math.sin(2 * math.pi * (t * k + o))
def sm(a, b, t): t = min(1, max(0, (t - a) / (b - a))); return t * t * (3 - 2 * t)
def idle(t):
    b = S(t, 2)
    return {'spine': (.8 * b, .7 * S(t), 0), 'head': (-1.2 * b, 1.2 * S(t, 1, .1), 7 * S(t, 1, .05)),
            'upper_arm.R': (2 * S(t, 1, .2), 1.6 + 1.6 * b, 0), 'upper_arm.L': (2 * S(t, 1, .55), -1.6 - 1.6 * b, 0),
            'forearm.R': (-4 - 2 * b, 0, 0), 'forearm.L': (-4 - 2 * b, 0, 0)}, (0, 0, 0)
def wave(t):
    k = sm(0, .2, t) * sm(1, .8, t); w = S(t, 4) * sm(.15, .28, t) * sm(.86, .74, t)
    return {'upper_arm.L': (-14 * k, -106 * k, 0), 'forearm.L': (0, -38 * k + 20 * w, 0), 'hand.L': (0, 9 * w, 0),
            'spine': (0, 3.5 * k, 0), 'head': (-2 * k, 6 * k + 1.5 * w, 5 * k), 'upper_arm.R': (0, 3 * k, 0), 'forearm.R': (-6 * k, 0, 0)}, (0, 0, 0)
def walk(t):
    s = S(t); p = {}
    for n, o in (('L', 0), ('R', .5)):
        a = S(t, 1, o); lift = max(0, S(t, 1, o - .25 + .5))
        p['thigh.' + n] = (-24 * a, 0, 0); p['shin.' + n] = (30 * lift, 0, 0); p['foot.' + n] = (9 * a - 14 * lift, 0, 0)
        p['upper_arm.' + n] = (24 * a, 0, 0); p['forearm.' + n] = (-14 + 8 * a, 0, 0)
    p['hips'] = (0, 1.5 * S(t, 1, .25), 4 * s); p['spine'] = (3, -2.5 * S(t, 1, .25), -8 * s); p['head'] = (-2, 1.5 * S(t, 1, .25), 4 * s)
    return p, (0, 0, .07 * math.cos(4 * math.pi * t) - .07)
clip('Idle', 120, idle, 4); clip('Wave', 90, wave); clip('Walk', 32, walk)
for pb in rig.pose.bones: pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)

print('total faces', sum(len(o.data.polygons) for o in PARTS))
bpy.ops.wm.save_as_mainfile(filepath=os.environ.get('BLEND', os.path.join(HERE, 'character.blend')), compress=True)
for t in rig.animation_data.nla_tracks: t.mute = False
bpy.ops.export_scene.gltf(filepath=os.path.join(HERE, 'character.glb'), export_format='GLB', export_animation_mode='NLA_TRACKS',
    export_vertex_color='MATERIAL', export_yup=True, export_apply=False)
