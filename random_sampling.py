import math
import random
import argparse
from typing import Tuple, List
import numpy as np
import matplotlib.pyplot as plt

Vector = Tuple[float, float, float]


def dot(a: Vector, b: Vector) -> float:
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def norm(a: Vector) -> float:
    return math.sqrt(dot(a, a))


def add(a: Vector, b: Vector) -> Vector:
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])


def sub(a: Vector, b: Vector) -> Vector:
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def mul(a: Vector, s: float) -> Vector:
    return (a[0]*s, a[1]*s, a[2]*s)


def cross(a: Vector, b: Vector) -> Vector:
    return (
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0],
    )


def normalize(a: Vector) -> Vector:
    n = norm(a)
    if n == 0:
        return (0.0, 0.0, 0.0)
    return (a[0]/n, a[1]/n, a[2]/n)


def inside_cube(p: Vector, L: float) -> bool:
    return 0.0 <= p[0] <= L and 0.0 <= p[1] <= L and 0.0 <= p[2] <= L


def orthonormal_basis(axis: Vector) -> Tuple[Vector, Vector, Vector]:
    # Returns (u, v, w) where w is axis_unit, and u,v are orthonormal perpendicular basis.
    w = normalize(axis)
    # pick a reference vector not parallel to w
    ref: Vector = (0.0, 0.0, 1.0)
    if abs(dot(w, ref)) > 0.9:  # too aligned with z, pick x
        ref = (1.0, 0.0, 0.0)
    u = cross(w, ref)
    u = normalize(u)
    v = cross(w, u)
    # v is already orthonormal to u and w
    return u, v, w


def sample_cone_points(apex: Vector, axis: Vector, h: float, r: float,
                        surface_slices: int, angles: int, base_rings: int) -> List[Vector]:
    # axis assumed not zero; sampling lateral surface + base disc interior
    u, v, w = orthonormal_basis(axis)
    pts: List[Vector] = []
    base_center = add(apex, mul(w, h))

    # Sample base disc interior
    for k in range(base_rings):
        frac = 0.0 if base_rings == 1 else k / (base_rings - 1)
        rr = r * frac
        for j in range(angles):
            phi = 2.0 * math.pi * (j / angles)
            p = add(base_center, add(mul(u, rr * math.cos(phi)), mul(v, rr * math.sin(phi))))
            pts.append(p)

    # Sample lateral surface along height
    for i in range(1, surface_slices + 1):
        t = h * (i / (surface_slices + 1))  # avoid exactly apex, focus on side
        rt = r * (t / h)
        center_t = add(apex, mul(w, t))
        for j in range(angles):
            phi = 2.0 * math.pi * (j / angles)
            p = add(center_t, add(mul(u, rt * math.cos(phi)), mul(v, rt * math.sin(phi))))
            pts.append(p)

    # Include apex
    pts.append(apex)
    return pts


def feasible(apex: Vector, axis: Vector, h: float, r: float, L: float,
             surface_slices: int, angles: int, base_rings: int) -> bool:
    if h <= 0 or r <= 0:
        return False
    # Quick axis segment check (apex -> base_center in cube)
    w = normalize(axis)
    base_center = add(apex, mul(w, h))
    if not inside_cube(apex, L) or not inside_cube(base_center, L):
        return False
    # Sampling-based check
    pts = sample_cone_points(apex, axis, h, r, surface_slices, angles, base_rings)
    return all(inside_cube(p, L) for p in pts)


def random_unit_vector() -> Vector:
    # Sample from normal distribution and normalize
    ax = random.gauss(0, 1)
    ay = random.gauss(0, 1)
    az = random.gauss(0, 1)
    v = normalize((ax, ay, az))
    # Guard against zero vector due to rare degenerate sampling
    if v == (0.0, 0.0, 0.0):
        return (0.0, 0.0, 1.0)
    return v


def max_line_h(apex: Vector, axis: Vector, L: float) -> float:
    # Compute maximum h such that apex + axis_unit * h remains inside cube on all coords
    w = normalize(axis)
    h_max = float('inf')
    for i, wi in enumerate(w):
        ai = apex[i]
        if wi > 0:
            h_i = (L - ai) / wi
        elif wi < 0:
            h_i = (0.0 - ai) / wi
        else:
            h_i = float('inf')
        if h_i < h_max:
            h_max = h_i
    # Prevent negative/degenerate
    return max(0.0, h_max)


def volume(h: float, r: float) -> float:
    return (math.pi * r * r * h) / 3.0


def random_candidate(L: float, vertical: bool = False) -> Tuple[Vector, Vector, float, float]:
    apex = (random.random() * L, random.random() * L, random.random() * L)
    if vertical:
        # Axis must be along z-direction (up or down)
        axis = (0.0, 0.0, 1.0) if random.random() < 0.5 else (0.0, 0.0, -1.0)
    else:
        axis = random_unit_vector()
    hmax = max_line_h(apex, axis, L)
    if hmax <= 0:
        return apex, axis, 0.0, 0.0
    # Height: prioritize larger values to get bigger cones, but randomize
    h = random.random() ** 0.5 * hmax  # bias toward larger heights
    # Radius: start generous, feasibility check will filter
    r = random.random() * L
    return apex, axis, h, r


def refine_candidate(apex: Vector, axis: Vector, h: float, r: float, L: float,
                     surface_slices: int, angles: int, base_rings: int,
                     steps: int = 500, scale: float = 0.05) -> Tuple[Vector, Vector, float, float]:
    best = (apex, axis, h, r)
    best_vol = volume(h, r) if feasible(apex, axis, h, r, L, surface_slices, angles, base_rings) else -1.0
    # Check if axis is vertical (z-only)
    is_vertical = abs(axis[0]) < 1e-6 and abs(axis[1]) < 1e-6
    for _ in range(steps):
        a2 = (
            min(max(apex[0] + (random.random()-0.5) * scale * L, 0.0), L),
            min(max(apex[1] + (random.random()-0.5) * scale * L, 0.0), L),
            min(max(apex[2] + (random.random()-0.5) * scale * L, 0.0), L),
        )
        # small axis perturbation only if not vertical
        if is_vertical:
            w2 = axis  # Keep vertical
        else:
            delta = (random.random()-0.5, random.random()-0.5, random.random()-0.5)
            w2 = normalize(add(axis, mul(delta, scale)))
        hmax2 = max_line_h(a2, w2, L)
        if hmax2 <= 0:
            continue
        h2 = min(max(h + (random.random()-0.5) * scale * hmax2, 0.01), hmax2)
        r2 = min(max(r + (random.random()-0.5) * scale * L, 0.01), L)
        if feasible(a2, w2, h2, r2, L, surface_slices, angles, base_rings):
            v2 = volume(h2, r2)
            if v2 > best_vol:
                best = (a2, w2, h2, r2)
                best_vol = v2
    return best


def search(L: float, iters: int, surface_slices: int, angles: int, base_rings: int,
           do_refine: bool, vertical: bool = False) -> Tuple[Vector, Vector, float, float, float]:
    best_apex = (0.0, 0.0, 0.0)
    best_axis = (0.0, 0.0, 1.0)
    best_h = 0.0
    best_r = 0.0
    best_vol = -1.0

    for _ in range(iters):
        apex, axis, h, r = random_candidate(L, vertical=vertical)
        if h <= 0 or r <= 0:
            continue
        if feasible(apex, axis, h, r, L, surface_slices, angles, base_rings):
            v = volume(h, r)
            if v > best_vol:
                best_vol = v
                best_apex, best_axis, best_h, best_r = apex, axis, h, r

    if do_refine and best_vol > 0:
        best_apex, best_axis, best_h, best_r = refine_candidate(
            best_apex, best_axis, best_h, best_r, L, surface_slices, angles, base_rings,
            steps=max(200, iters // 10), scale=0.05
        )
        best_vol = volume(best_h, best_r) if feasible(best_apex, best_axis, best_h, best_r, L, surface_slices, angles, base_rings) else best_vol

    return best_apex, best_axis, best_h, best_r, best_vol


def r_max_bisect(apex: Vector, axis: Vector, h: float, L: float,
                 surface_slices: int, angles: int, base_rings: int,
                 eps: float = 1e-4, max_iter: int = 30) -> float:
    if h <= 0:
        return 0.0
    lo, hi = 0.0, min(L, 2.0 * math.sqrt(L * L))  # reasonable upper bound
    # Quick check if even small r works
    if not feasible(apex, axis, h, eps, L, surface_slices, angles, base_rings):
        return 0.0
    # Bisection
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if feasible(apex, axis, h, mid, L, surface_slices, angles, base_rings):
            lo = mid
        else:
            hi = mid
        if hi - lo < eps:
            break
    return max(0.0, lo)


def best_h_r_for(apex: Vector, axis: Vector, L: float,
                  surface_slices: int, angles: int, base_rings: int) -> Tuple[float, float, float]:
    hmax = max_line_h(apex, axis, L)
    if hmax <= 0:
        return 0.0, 0.0, -1.0
    # Sample h fractions biased toward larger heights
    fractions = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.97, 1.0]
    best_h, best_r, best_v = 0.0, 0.0, -1.0
    for f in fractions:
        h = max(0.01, f * hmax)
        r = r_max_bisect(apex, axis, h, L, surface_slices, angles, base_rings)
        if r <= 0:
            continue
        v = volume(h, r)
        if v > best_v:
            best_h, best_r, best_v = h, r, v
    # Local refine around best h
    if best_v > 0:
        for df in [ -0.05, 0.05, -0.02, 0.02 ]:
            h2 = min(max(best_h + df * hmax, 0.01), hmax)
            r2 = r_max_bisect(apex, axis, h2, L, surface_slices, angles, base_rings)
            v2 = volume(h2, r2)
            if v2 > best_v:
                best_h, best_r, best_v = h2, r2, v2
    return best_h, best_r, best_v


def generate_seeds(L: float, random_seeds: int = 100, vertical: bool = False) -> List[Tuple[Vector, Vector]]:
    seeds: List[Tuple[Vector, Vector]] = []
    # Cube center
    C = (L/2.0, L/2.0, L/2.0)
    # Corners
    corners = [(x, y, z) for x in (0.0, L) for y in (0.0, L) for z in (0.0, L)]
    # Face centers
    faces = [
        (L/2, L/2, 0.0), (L/2, L/2, L),
        (L/2, 0.0, L/2), (L/2, L, L/2),
        (0.0, L/2, L/2), (L, L/2, L/2)
    ]
    # Edge centers (optional subset to keep seeds modest)
    edges = []
    for x in (0.0, L):
        for y in (0.0, L):
            edges.append((x, y, L/2))
    for x in (0.0, L):
        for z in (0.0, L):
            edges.append((x, L/2, z))
    for y in (0.0, L):
        for z in (0.0, L):
            edges.append((L/2, y, z))

    apex_candidates = corners + faces + edges + [C]

    if vertical:
        # Only use vertical axes (up and down)
        axes = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
        for apex in apex_candidates:
            for ax in axes:
                seeds.append((apex, ax))
        # Additional random apex positions, vertical axes only
        for _ in range(random_seeds):
            apex = (random.random() * L, random.random() * L, random.random() * L)
            axis = (0.0, 0.0, 1.0) if random.random() < 0.5 else (0.0, 0.0, -1.0)
            seeds.append((apex, axis))
    else:
        for apex in apex_candidates:
            # Direction toward center
            axis1 = normalize(sub(C, apex))
            # Direction toward opposite corner(s)
            opp = (L - apex[0], L - apex[1], L - apex[2])
            axis2 = normalize(opp)
            # If degenerate, fallback to a random inside-point direction
            axis3 = random_unit_vector()
            for ax in [axis1, axis2, axis3]:
                if norm(ax) > 0:
                    seeds.append((apex, ax))
        # Additional random seeds
        for _ in range(random_seeds):
            apex = (random.random() * L, random.random() * L, random.random() * L)
            axis = random_unit_vector()
            seeds.append((apex, axis))

    return seeds


def search_smart(L: float, surface_slices: int, angles: int, base_rings: int,
                 seed_count: int = 150, do_refine: bool = True, vertical: bool = False) -> Tuple[Vector, Vector, float, float, float]:
    best_apex = (0.0, 0.0, 0.0)
    best_axis = (0.0, 0.0, 1.0)
    best_h = 0.0
    best_r = 0.0
    best_vol = -1.0

    # Generate seeds
    seeds = generate_seeds(L, random_seeds=max(0, seed_count - 40), vertical=vertical)

    for apex, axis in seeds:
        h, r, v = best_h_r_for(apex, axis, L, surface_slices, angles, base_rings)
        if v > best_vol and feasible(apex, axis, h, r, L, surface_slices, angles, base_rings):
            best_apex, best_axis, best_h, best_r, best_vol = apex, axis, h, r, v

    if do_refine and best_vol > 0:
        best_apex, best_axis, best_h, best_r = refine_candidate(
            best_apex, best_axis, best_h, best_r, L, surface_slices, angles, base_rings,
            steps=300, scale=0.05
        )
        best_vol = volume(best_h, best_r) if feasible(best_apex, best_axis, best_h, best_r, L, surface_slices, angles, base_rings) else best_vol

    return best_apex, best_axis, best_h, best_r, best_vol


def main():
    parser = argparse.ArgumentParser(description="Max-volume cone inside a cube via heuristic search")
    parser.add_argument("--cube", type=float, default=1.0, help="Cube side length")
    parser.add_argument("--iters", type=int, default=5000, help="Iterations for random candidates (naive search)")
    parser.add_argument("--surface-slices", type=int, default=6, help="Lateral surface sampling along height")
    parser.add_argument("--angles", type=int, default=24, help="Angular resolution for sampling")
    parser.add_argument("--base-rings", type=int, default=6, help="Radial rings sampling on base disc")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--refine", action="store_true", help="Refine around best candidate")
    parser.add_argument("--show", action="store_true", help="Display the discovered cone with matplotlib")
    parser.add_argument("--smart", action="store_true", help="Use smart search (deterministic seeds + bisection r_max)")
    parser.add_argument("--seed-count", type=int, default=150, help="Number of seeds for smart search")
    parser.add_argument("--vertical", action="store_true", help="Constrain cone axis to be vertical (z-direction)")

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    if args.smart:
        apex, axis, h, r, vol = search_smart(
            L=args.cube,
            surface_slices=args.surface_slices,
            angles=args.angles,
            base_rings=args.base_rings,
            seed_count=args.seed_count,
            do_refine=args.refine,
            vertical=args.vertical
        )
    else:
        apex, axis, h, r, vol = search(
            L=args.cube,
            iters=args.iters,
            surface_slices=args.surface_slices,
            angles=args.angles,
            base_rings=args.base_rings,
            do_refine=args.refine,
            vertical=args.vertical
        )

    print("Best cone found:")
    print(f"  Apex: ({apex[0]:.6f}, {apex[1]:.6f}, {apex[2]:.6f})")
    print(f"  Axis: ({axis[0]:.6f}, {axis[1]:.6f}, {axis[2]:.6f})  (unit)")
    print(f"  Height h: {h:.6f}")
    print(f"  Base radius r: {r:.6f}")
    print(f"  Volume: {vol:.6f}")

    if args.show and vol > 0:
        plot_cone_and_cube(apex, axis, h, r, L=args.cube)


def plot_cone_and_cube(apex: Vector, axis: Vector, h: float, r: float, L: float) -> None:
    u, v, w = orthonormal_basis(axis)
    a = np.array(apex)
    u = np.array(u)
    v = np.array(v)
    w = np.array(w)

    base_center = a + w * h

    # Parameters for surface
    T = np.linspace(0.0, h, 50)
    PHI = np.linspace(0.0, 2.0 * math.pi, 60)
    TT, PP = np.meshgrid(T, PHI, indexing='ij')  # shapes: (len(T), len(PHI))
    RT = r * (TT / h)
    # Axis line points at each (t, phi) share the same t-dependent center along axis
    X0 = apex[0] + w[0] * TT
    Y0 = apex[1] + w[1] * TT
    Z0 = apex[2] + w[2] * TT
    # Lateral surface
    X = X0 + u[0] * RT * np.cos(PP) + v[0] * RT * np.sin(PP)
    Y = Y0 + u[1] * RT * np.cos(PP) + v[1] * RT * np.sin(PP)
    Z = Z0 + u[2] * RT * np.cos(PP) + v[2] * RT * np.sin(PP)

    # Base disc
    S = np.linspace(0.0, r, 40)
    PHI2 = np.linspace(0.0, 2.0 * math.pi, 60)
    SS, PP2 = np.meshgrid(S, PHI2)
    XB = base_center[0] + u[0] * SS * np.cos(PP2) + v[0] * SS * np.sin(PP2)
    YB = base_center[1] + u[1] * SS * np.cos(PP2) + v[1] * SS * np.sin(PP2)
    ZB = base_center[2] + u[2] * SS * np.cos(PP2) + v[2] * SS * np.sin(PP2)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot cone surface and base
    ax.plot_surface(X, Y, Z, alpha=0.6, color='orange', rstride=1, cstride=1, linewidth=0)
    ax.plot_surface(XB, YB, ZB, alpha=0.8, color='orange', rstride=1, cstride=1, linewidth=0)

    # Plot apex and axis line
    ax.scatter([apex[0]], [apex[1]], [apex[2]], color='red', s=50, label='Apex')
    ax.plot([apex[0], base_center[0]], [apex[1], base_center[1]], [apex[2], base_center[2]],
            color='red', linewidth=2, label='Axis')

    # Plot cube as wireframe
    draw_cube_wireframe(ax, L)

    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_zlim(0, L)
    set_axes_equal(ax)
    ax.set_title(f"Cone inside cube L={L}")
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.show()


def draw_cube_wireframe(ax, L: float) -> None:
    # 12 edges of the cube
    corners = [
        (0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0),
        (0, 0, L), (L, 0, L), (L, L, L), (0, L, L)
    ]
    # Bottom square
    plot_edge_chain(ax, [(0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0), (0, 0, 0)])
    # Top square
    plot_edge_chain(ax, [(0, 0, L), (L, 0, L), (L, L, L), (0, L, L), (0, 0, L)])
    # Vertical edges
    plot_edge(ax, (0, 0, 0), (0, 0, L))
    plot_edge(ax, (L, 0, 0), (L, 0, L))
    plot_edge(ax, (L, L, 0), (L, L, L))
    plot_edge(ax, (0, L, 0), (0, L, L))


def plot_edge(ax, p0, p1) -> None:
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color='black', linewidth=1)


def plot_edge_chain(ax, pts) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    ax.plot(xs, ys, zs, color='black', linewidth=1)


def set_axes_equal(ax) -> None:
    # Set equal scale on all axes
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    max_range = max([x_range, y_range, z_range])

    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)

    ax.set_xlim3d([x_middle - max_range/2, x_middle + max_range/2])
    ax.set_ylim3d([y_middle - max_range/2, y_middle + max_range/2])
    ax.set_zlim3d([z_middle - max_range/2, z_middle + max_range/2])


if __name__ == "__main__":
    main()
