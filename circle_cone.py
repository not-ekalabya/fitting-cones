import math
import random
import argparse
from typing import Tuple, List, Optional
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
    w = normalize(axis)
    ref: Vector = (0.0, 0.0, 1.0)
    if abs(dot(w, ref)) > 0.9:
        ref = (1.0, 0.0, 0.0)
    u = cross(w, ref)
    u = normalize(u)
    v = cross(w, u)
    return u, v, w


def sample_circle_points(center: Vector, normal: Vector, radius: float, num_points: int = 36) -> List[Vector]:
    """Sample points on a circle in 3D space."""
    u, v, _ = orthonormal_basis(normal)
    points = []
    for i in range(num_points):
        theta = 2.0 * math.pi * i / num_points
        p = add(center, add(mul(u, radius * math.cos(theta)), mul(v, radius * math.sin(theta))))
        points.append(p)
    return points


def circle_fits_in_cube(center: Vector, normal: Vector, radius: float, L: float, num_samples: int = 36) -> bool:
    """Check if a circle fits entirely inside the cube."""
    if not inside_cube(center, L):
        return False
    points = sample_circle_points(center, normal, radius, num_samples)
    return all(inside_cube(p, L) for p in points)


def max_radius_for_circle(center: Vector, normal: Vector, L: float, num_samples: int = 36, 
                          eps: float = 1e-4, max_iter: int = 40) -> float:
    """Find maximum radius for a circle at given center and orientation."""
    if not inside_cube(center, L):
        return 0.0
    
    # Binary search for max radius
    lo, hi = 0.0, 2.0 * math.sqrt(L * L)
    
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if circle_fits_in_cube(center, normal, mid, L, num_samples):
            lo = mid
        else:
            hi = mid
        if hi - lo < eps:
            break
    
    return max(0.0, lo)


def find_largest_circle(L: float, num_samples: int = 36, seed_count: int = 200) -> Tuple[Vector, Vector, float]:
    """Find the largest circle that fits in the cube."""
    best_center = (L/2, L/2, L/2)
    best_normal = (0.0, 0.0, 1.0)
    best_radius = 0.0
    
    # Try systematic positions and orientations
    # Corners
    corners = [(x, y, z) for x in (0.0, L) for y in (0.0, L) for z in (0.0, L)]
    # Face centers
    faces = [
        (L/2, L/2, 0.0), (L/2, L/2, L),
        (L/2, 0.0, L/2), (L/2, L, L/2),
        (0.0, L/2, L/2), (L, L/2, L/2)
    ]
    # Edge centers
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
    
    # Cube center
    centers_to_try = [
        (L/2, L/2, L/2),
        (L/4, L/2, L/2), (3*L/4, L/2, L/2),
        (L/2, L/4, L/2), (L/2, 3*L/4, L/2),
        (L/2, L/2, L/4), (L/2, L/2, 3*L/4),
    ] + corners + faces + edges
    
    # Orientations to try
    normals_to_try = [
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        normalize((1.0, 1.0, 0.0)), normalize((1.0, 0.0, 1.0)), normalize((0.0, 1.0, 1.0)),
        normalize((1.0, 1.0, 1.0)), normalize((1.0, -1.0, 0.0)), normalize((1.0, 0.0, -1.0)),
        normalize((1.0, 1.0, -1.0)), normalize((1.0, -1.0, 1.0)), normalize((-1.0, 1.0, 1.0)),
    ]
    
    # Systematic search
    for center in centers_to_try:
        for normal in normals_to_try:
            r = max_radius_for_circle(center, normal, L, num_samples)
            if r > best_radius:
                best_center = center
                best_normal = normal
                best_radius = r
    
    # Random search for additional coverage
    for _ in range(seed_count):
        center = (random.random() * L, random.random() * L, random.random() * L)
        # Random normal
        nx = random.gauss(0, 1)
        ny = random.gauss(0, 1)
        nz = random.gauss(0, 1)
        normal = normalize((nx, ny, nz))
        
        r = max_radius_for_circle(center, normal, L, num_samples)
        if r > best_radius:
            best_center = center
            best_normal = normal
            best_radius = r
    
    return best_center, best_normal, best_radius


def sample_cone_surface(apex: Vector, base_center: Vector, base_normal: Vector, 
                       base_radius: float, num_angles: int = 36, num_slices: int = 20) -> List[Vector]:
    """Sample points on cone surface for feasibility checking."""
    u, v, w = orthonormal_basis(base_normal)
    height_vec = sub(base_center, apex)
    h = norm(height_vec)
    if h <= 0:
        return []
    
    points = [apex]
    
    # Sample lateral surface
    for i in range(1, num_slices):
        t = i / num_slices
        current_center = add(apex, mul(height_vec, t))
        current_radius = base_radius * t
        
        for j in range(num_angles):
            theta = 2.0 * math.pi * j / num_angles
            p = add(current_center, add(mul(u, current_radius * math.cos(theta)), 
                                        mul(v, current_radius * math.sin(theta))))
            points.append(p)
    
    # Sample base disc
    for i in range(num_slices):
        frac = i / (num_slices - 1) if num_slices > 1 else 0.0
        r = base_radius * frac
        for j in range(num_angles):
            theta = 2.0 * math.pi * j / num_angles
            p = add(base_center, add(mul(u, r * math.cos(theta)), mul(v, r * math.sin(theta))))
            points.append(p)
    
    return points


def cone_fits_in_cube(apex: Vector, base_center: Vector, base_normal: Vector, 
                     base_radius: float, L: float, num_angles: int = 36, num_slices: int = 20) -> bool:
    """Check if cone fits entirely inside cube."""
    if not inside_cube(apex, L) or not inside_cube(base_center, L):
        return False
    
    points = sample_cone_surface(apex, base_center, base_normal, base_radius, num_angles, num_slices)
    return all(inside_cube(p, L) for p in points)


def find_best_apex(base_center: Vector, base_normal: Vector, base_radius: float, 
                   L: float, num_samples: int = 100) -> Tuple[Vector, float]:
    """Find the apex position that maximizes cone volume for a given base circle.
    
    For a right circular cone, the apex must lie along the base normal direction:
    apex = base_center ± h * normalize(base_normal)
    
    This ensures the cone axis is perpendicular to the base plane.
    """
    best_apex = base_center
    best_volume = 0.0
    
    # Normalize the base normal to get unit direction
    normal_unit = normalize(base_normal)
    
    # Try systematic heights along the normal direction (both forward and backward)
    # Use fine-grained sampling for better accuracy
    height_fractions = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                       0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
                       1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0,
                       2.2, 2.5, 3.0]
    
    for h_frac in height_fractions:
        h = h_frac * L
        # Try apex in both directions along the normal
        apex_forward = add(base_center, mul(normal_unit, h))
        apex_backward = add(base_center, mul(normal_unit, -h))
        
        for apex in [apex_forward, apex_backward]:
            if cone_fits_in_cube(apex, base_center, base_normal, base_radius, L):
                height = norm(sub(base_center, apex))
                volume = (math.pi * base_radius * base_radius * height) / 3.0
                if volume > best_volume:
                    best_apex = apex
                    best_volume = volume
    
    # Additional random sampling along the normal line for coverage
    for _ in range(num_samples):
        # Random height along normal direction
        h = random.uniform(-3.0 * L, 3.0 * L)
        apex = add(base_center, mul(normal_unit, h))
        
        if cone_fits_in_cube(apex, base_center, base_normal, base_radius, L):
            height = norm(sub(base_center, apex))
            volume = (math.pi * base_radius * base_radius * height) / 3.0
            if volume > best_volume:
                best_apex = apex
                best_volume = volume
    
    return best_apex, best_volume


def plot_cone_and_cube(apex: Vector, base_center: Vector, base_normal: Vector, 
                      base_radius: float, L: float) -> None:
    """Visualize the cone and cube."""
    u, v, w = orthonormal_basis(base_normal)
    a = np.array(apex)
    bc = np.array(base_center)
    u = np.array(u)
    v = np.array(v)
    w = np.array(w)
    
    height_vec = bc - a
    h = np.linalg.norm(height_vec)
    
    # Cone surface
    T = np.linspace(0.0, 1.0, 50)
    PHI = np.linspace(0.0, 2.0 * math.pi, 60)
    TT, PP = np.meshgrid(T, PHI, indexing='ij')
    
    # Parametric cone surface
    RT = base_radius * TT
    X0 = apex[0] + height_vec[0] * TT
    Y0 = apex[1] + height_vec[1] * TT
    Z0 = apex[2] + height_vec[2] * TT
    
    X = X0 + u[0] * RT * np.cos(PP) + v[0] * RT * np.sin(PP)
    Y = Y0 + u[1] * RT * np.cos(PP) + v[1] * RT * np.sin(PP)
    Z = Z0 + u[2] * RT * np.cos(PP) + v[2] * RT * np.sin(PP)
    
    # Base disc
    S = np.linspace(0.0, base_radius, 40)
    PHI2 = np.linspace(0.0, 2.0 * math.pi, 60)
    SS, PP2 = np.meshgrid(S, PHI2)
    XB = base_center[0] + u[0] * SS * np.cos(PP2) + v[0] * SS * np.sin(PP2)
    YB = base_center[1] + u[1] * SS * np.cos(PP2) + v[1] * SS * np.sin(PP2)
    ZB = base_center[2] + u[2] * SS * np.cos(PP2) + v[2] * SS * np.sin(PP2)
    
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot cone
    ax.plot_surface(X, Y, Z, alpha=0.6, color='orange', rstride=1, cstride=1, linewidth=0)
    ax.plot_surface(XB, YB, ZB, alpha=0.8, color='darkorange', rstride=1, cstride=1, linewidth=0)
    
    # Plot base circle edge
    circle_pts = sample_circle_points(base_center, base_normal, base_radius, 60)
    cx = [p[0] for p in circle_pts] + [circle_pts[0][0]]
    cy = [p[1] for p in circle_pts] + [circle_pts[0][1]]
    cz = [p[2] for p in circle_pts] + [circle_pts[0][2]]
    ax.plot(cx, cy, cz, color='red', linewidth=2, label='Base circle')
    
    # Plot apex and center
    ax.scatter([apex[0]], [apex[1]], [apex[2]], color='red', s=100, marker='^', label='Apex')
    ax.scatter([base_center[0]], [base_center[1]], [base_center[2]], color='blue', s=100, marker='o', label='Base center')
    
    # Plot axis
    ax.plot([apex[0], base_center[0]], [apex[1], base_center[1]], [apex[2], base_center[2]],
            color='darkred', linewidth=2, linestyle='--', label='Axis')
    
    # Plot cube wireframe
    draw_cube_wireframe(ax, L)
    
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_zlim(0, L)
    set_axes_equal(ax)
    ax.set_title(f"Cone from largest inscribed circle (L={L})")
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.show()


def draw_cube_wireframe(ax, L: float) -> None:
    plot_edge_chain(ax, [(0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0), (0, 0, 0)])
    plot_edge_chain(ax, [(0, 0, L), (L, 0, L), (L, L, L), (0, L, L), (0, 0, L)])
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


def main():
    parser = argparse.ArgumentParser(
        description="Form a cone using the largest circle that fits in a cube"
    )
    parser.add_argument("--cube", type=float, default=1.0, help="Cube side length")
    parser.add_argument("--circle-samples", type=int, default=36, help="Sampling resolution for circle")
    parser.add_argument("--circle-seeds", type=int, default=200, help="Random seeds for circle search")
    parser.add_argument("--apex-samples", type=int, default=150, help="Random samples for apex search")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--show", action="store_true", help="Display visualization")
    
    args = parser.parse_args()
    
    if args.seed is not None:
        random.seed(args.seed)
    
    print(f"Finding largest circle in cube (L={args.cube})...")
    base_center, base_normal, base_radius = find_largest_circle(
        L=args.cube,
        num_samples=args.circle_samples,
        seed_count=args.circle_seeds
    )
    
    print(f"\nLargest circle found:")
    print(f"  Center: ({base_center[0]:.6f}, {base_center[1]:.6f}, {base_center[2]:.6f})")
    print(f"  Normal: ({base_normal[0]:.6f}, {base_normal[1]:.6f}, {base_normal[2]:.6f})")
    print(f"  Radius: {base_radius:.6f}")
    print(f"  Circle area: {math.pi * base_radius * base_radius:.6f}")
    
    print(f"\nFinding optimal apex for cone...")
    apex, volume = find_best_apex(
        base_center, base_normal, base_radius,
        L=args.cube,
        num_samples=args.apex_samples
    )
    
    height = norm(sub(base_center, apex))
    
    print(f"\nBest cone found:")
    print(f"  Apex: ({apex[0]:.6f}, {apex[1]:.6f}, {apex[2]:.6f})")
    print(f"  Base center: ({base_center[0]:.6f}, {base_center[1]:.6f}, {base_center[2]:.6f})")
    print(f"  Base normal: ({base_normal[0]:.6f}, {base_normal[1]:.6f}, {base_normal[2]:.6f})")
    print(f"  Base radius: {base_radius:.6f}")
    print(f"  Height: {height:.6f}")
    print(f"  Volume: {volume:.6f}")
    
    if args.show:
        plot_cone_and_cube(apex, base_center, base_normal, base_radius, L=args.cube)


if __name__ == "__main__":
    main()
