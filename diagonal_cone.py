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
    w = normalize(axis)
    ref: Vector = (0.0, 0.0, 1.0)
    if abs(dot(w, ref)) > 0.9:
        ref = (1.0, 0.0, 0.0)
    u = cross(w, ref)
    u = normalize(u)
    v = cross(w, u)
    return u, v, w


def sample_circle_points(center: Vector, normal: Vector, radius: float, num_points: int = 36) -> List[Vector]:
    """Sample points on a circle in 3D."""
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


def max_radius_at_point(center: Vector, normal: Vector, L: float, num_samples: int = 36,
                       eps: float = 1e-4, max_iter: int = 40) -> float:
    """Find max radius for a circle at given center and orientation using bisection."""
    if not inside_cube(center, L):
        return 0.0
    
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


def sample_cone_surface(apex: Vector, base_center: Vector, base_normal: Vector, 
                       base_radius: float, num_angles: int = 36, num_slices: int = 20) -> List[Vector]:
    """Sample points on cone surface."""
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
    """Check if cone fits inside cube."""
    if not inside_cube(apex, L) or not inside_cube(base_center, L):
        return False
    
    points = sample_cone_surface(apex, base_center, base_normal, base_radius, num_angles, num_slices)
    return all(inside_cube(p, L) for p in points)


def search_diagonal_cones(L: float, num_steps: int = 100, num_samples: int = 36) -> Tuple[List[float], List[float], int]:
    """
    Traverse along space diagonal from one vertex to opposite corner.
    At each point, find max radius and compute cone volume.
    Returns: heights, volumes, index of max volume
    """
    # Start at corner (0,0,0), end at opposite corner (L,L,L)
    apex = (0.0, 0.0, 0.0)
    opposite = (L, L, L)
    diagonal = sub(opposite, apex)
    diagonal_length = norm(diagonal)
    diagonal_unit = normalize(diagonal)
    
    heights = []
    volumes = []
    max_volume = -1.0
    max_idx = 0
    
    for i in range(1, num_steps + 1):
        # Parameter along diagonal (0 = apex, 1 = opposite corner)
        t = i / num_steps
        base_center = add(apex, mul(diagonal, t))
        
        # Height from apex to this point
        h = t * diagonal_length
        
        # Find max radius at this position along the diagonal
        # The base normal is along the diagonal direction
        r = max_radius_at_point(base_center, diagonal_unit, L, num_samples)
        
        if r > 0:
            # Verify the cone actually fits
            if cone_fits_in_cube(apex, base_center, diagonal_unit, r, L):
                volume = (math.pi * r * r * h) / 3.0
                heights.append(h)
                volumes.append(volume)
                
                if volume > max_volume:
                    max_volume = volume
                    max_idx = len(volumes) - 1
            else:
                heights.append(h)
                volumes.append(0.0)
        else:
            heights.append(h)
            volumes.append(0.0)
    
    return heights, volumes, max_idx


def plot_volume_profile(heights: List[float], volumes: List[float], max_idx: int, L: float) -> None:
    """Plot the volume vs height along the diagonal."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(heights, volumes, 'b-', linewidth=2, label='Cone volume along diagonal')
    ax.scatter([heights[max_idx]], [volumes[max_idx]], color='red', s=150, zorder=5, 
               label=f'Max volume = {volumes[max_idx]:.6f}')
    
    ax.set_xlabel('Height from apex (along space diagonal)', fontsize=12)
    ax.set_ylabel('Cone volume', fontsize=12)
    ax.set_title(f'Cone Volume vs Height Along Space Diagonal (L={L})', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_cone_and_cube(apex: Vector, base_center: Vector, base_normal: Vector, 
                      base_radius: float, L: float) -> None:
    """Visualize the optimal cone."""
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
    
    # Plot apex and base center
    ax.scatter([apex[0]], [apex[1]], [apex[2]], color='red', s=100, marker='^', label='Apex (vertex)')
    ax.scatter([base_center[0]], [base_center[1]], [base_center[2]], color='blue', s=100, marker='o', label='Base center')
    
    # Plot axis (space diagonal segment)
    ax.plot([apex[0], base_center[0]], [apex[1], base_center[1]], [apex[2], base_center[2]],
            color='darkred', linewidth=2, linestyle='--', label='Cone axis')
    
    # Plot cube wireframe
    draw_cube_wireframe(ax, L)
    
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_zlim(0, L)
    set_axes_equal(ax)
    ax.set_title(f"Optimal cone along space diagonal (L={L})")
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
        description="Find optimal cone by traversing space diagonal with max cross-section radius"
    )
    parser.add_argument("--cube", type=float, default=1.0, help="Cube side length")
    parser.add_argument("--steps", type=int, default=100, help="Number of steps along diagonal")
    parser.add_argument("--samples", type=int, default=36, help="Sampling resolution for circles")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--show", action="store_true", help="Display visualizations")
    parser.add_argument("--plot-profile", action="store_true", help="Plot volume vs height profile")
    
    args = parser.parse_args()
    
    if args.seed is not None:
        random.seed(args.seed)
    
    print(f"Searching for optimal cone along space diagonal (L={args.cube})...")
    heights, volumes, max_idx = search_diagonal_cones(
        L=args.cube,
        num_steps=args.steps,
        num_samples=args.samples
    )
    
    print(f"\nResults from {len(volumes)} positions along diagonal:")
    print(f"  Max volume: {volumes[max_idx]:.6f}")
    print(f"  At height: {heights[max_idx]:.6f}")
    print(f"  Position parameter t: {(max_idx + 1) / args.steps:.6f}")
    
    # Calculate apex and base center for the optimal cone
    apex = (0.0, 0.0, 0.0)
    opposite = (args.cube, args.cube, args.cube)
    diagonal = sub(opposite, apex)
    t_opt = (max_idx + 1) / args.steps
    base_center = add(apex, mul(diagonal, t_opt))
    diagonal_unit = normalize(diagonal)
    base_radius = max_radius_at_point(base_center, diagonal_unit, args.cube, args.samples)
    
    print(f"\nOptimal cone parameters:")
    print(f"  Apex: ({apex[0]:.6f}, {apex[1]:.6f}, {apex[2]:.6f})")
    print(f"  Base center: ({base_center[0]:.6f}, {base_center[1]:.6f}, {base_center[2]:.6f})")
    print(f"  Base normal: ({diagonal_unit[0]:.6f}, {diagonal_unit[1]:.6f}, {diagonal_unit[2]:.6f})")
    print(f"  Base radius: {base_radius:.6f}")
    print(f"  Height: {heights[max_idx]:.6f}")
    print(f"  Volume: {volumes[max_idx]:.6f}")
    
    if args.plot_profile:
        plot_volume_profile(heights, volumes, max_idx, args.cube)
    
    if args.show:
        plot_cone_and_cube(apex, base_center, diagonal_unit, base_radius, L=args.cube)


if __name__ == "__main__":
    main()
