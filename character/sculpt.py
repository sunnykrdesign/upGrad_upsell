"""Signed-distance sculpting helpers. Units: 1.0 = 1 head-half-ish; character is ~6.5 tall.
Blender axes: +x = image right, -y = towards camera, +z = up."""
import numpy as np
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree

def V(*a): return np.array(a, float)
def length(a): return np.sqrt((a * a).sum(-1))
def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)
def rbox(p, c, half, r):
    q = np.abs(p - V(*c)) - (V(*half) - r)
    return length(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - r
def ellipsoid(p, c, r):
    q = p - V(*c); r = V(*r)
    k0 = length(q / r); k1 = length(q / (r * r)) + 1e-9
    return k0 * (k0 - 1) / k1
def capsule(p, a, b, ra, rb=None):
    rb = ra if rb is None else rb
    a, b = V(*a), V(*b); ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return length(p - a - t[:, None] * ab) - (ra + (rb - ra) * t)
def rrect2(x, z, cx, cz, hx, hz, r):
    qx, qz = np.abs(x - cx) - hx + r, np.abs(z - cz) - hz + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - r
def poly2(x, z, pts):
    """signed distance to a polygon in the xz plane"""
    P = np.array(pts, float); d = np.full(x.shape, 1e9); s = np.ones(x.shape)
    for i in range(len(P)):
        a, b = P[i], P[i - 1]; ex, ez = b - a
        wx, wz = x - a[0], z - a[1]
        t = np.clip((wx * ex + wz * ez) / (ex * ex + ez * ez), 0, 1)
        d = np.minimum(d, (wx - ex * t) ** 2 + (wz - ez * t) ** 2)
        c1, c2, c3 = z >= a[1], z < b[1], ex * wz > ez * wx
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
    return s * np.sqrt(d)
def groove(d, dist, depth=.018, w=.016):
    return d + depth * np.exp(-(dist / w) ** 2)
def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

class Wool:
    """bumpy shearling: spheres of fleece scattered through space"""
    def __init__(s, lo, hi, cell, seed=1):
        rng = np.random.default_rng(seed)
        g = np.stack(np.meshgrid(*[np.arange(l, h, cell) for l, h in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
        s.t = cKDTree(g + rng.uniform(-.42, .42, g.shape) * cell); s.c = cell
    def __call__(s, p): return np.clip(1 - s.t.query(p, workers=-1)[0] / (s.c * .85), 0, 1)

def grad(f, p, e=.004):
    g = np.stack([f(p + np.eye(3)[i] * e) - f(p - np.eye(3)[i] * e) for i in range(3)], -1)
    return g / (length(g)[:, None] + 1e-9)
def project(f, p, n=12):
    p = np.array(p, float)
    for _ in range(n): p -= grad(f, p) * f(p)[:, None]
    return p
def march_front(f, x, z, y0=-2., n=80):
    """first hit travelling from the camera into the scene"""
    p = np.stack([np.asarray(x, float), np.full(len(x), y0), np.asarray(z, float)], -1)
    for _ in range(n): p[:, 1] += f(p) * .8
    return p

def mesh(f, lo, hi, res):
    """coarse pass finds the surface band, fine pass only samples there"""
    lo, hi = V(*lo), V(*hi); K = 6
    n = (np.ceil((hi - lo) / (res * K)).astype(int)) * K + 1
    ax = [lo[i] + np.arange(n[i]) * res for i in range(3)]
    ca = [a[::K] for a in ax]
    cg = np.stack(np.meshgrid(*ca, indexing='ij'), -1)
    cv = f(cg.reshape(-1, 3)).reshape(cg.shape[:3])
    vol = np.repeat(np.repeat(np.repeat(cv, K, 0), K, 1), K, 2)[:n[0], :n[1], :n[2]].copy()
    m = np.abs(vol) < res * K * 2.2
    idx = np.argwhere(m); pts = lo + idx * res
    out = np.empty(len(pts))
    for i in range(0, len(pts), 400000): out[i:i + 400000] = f(pts[i:i + 400000])
    vol[m] = out
    v, t, _, _ = marching_cubes(vol, 0, spacing=(res,) * 3)
    return v + lo, t

def catmull(P, n):
    P = np.array(P, float); P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for u in np.linspace(0, len(P) - 3 - 1e-6, n):
        i = int(u); t = u - i; a, b, c, d = P[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)
def sweep(C, N, W, H, seg=14):
    """tube along C; W = half width, H = half thickness (along N). Rounded, closed ends."""
    n = len(C); T = np.gradient(C, axis=0); T /= length(T)[:, None]
    N = N - (N * T).sum(-1)[:, None] * T; N /= length(N)[:, None]; B = np.cross(T, N)
    a = np.arange(seg) / seg * 2 * np.pi
    v = (C[:, None] + B[:, None] * (np.cos(a)[None, :, None] * W[:, None, None])
         + N[:, None] * (np.sin(a)[None, :, None] * H[:, None, None])).reshape(-1, 3)
    f = []
    for i in range(n - 1):
        for j in range(seg):
            k = (j + 1) % seg
            f.append((i * seg + j, (i + 1) * seg + j, (i + 1) * seg + k, i * seg + k))
    v = np.vstack([v, C[:1], C[-1:]]); A, Z = len(v) - 2, len(v) - 1
    for j in range(seg):
        k = (j + 1) % seg
        f += [(A, j, k), (Z, (n - 1) * seg + k, (n - 1) * seg + j)]
    return v, f
