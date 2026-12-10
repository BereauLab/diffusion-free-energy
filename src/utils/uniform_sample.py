import matplotlib.pyplot as plt
import numpy as np

def polygon_area_signed(vertices):
    x = vertices[:,0]
    y = vertices[:,1]
    return 0.5 * np.sum(x*np.roll(y,-1) - y*np.roll(x,-1))

def triangulate_polygon(vertices):
    """
    Ear-clipping triangulation for a simple polygon (can be concave).
    vertices: (N,2) array in order (CW or CCW).
    Returns: (M,3,2) array of triangle vertices.
    """
    V = np.asarray(vertices, dtype=float)
    N = len(V)
    if N < 3:
        return np.empty((0,3,2))
    # Ensure CCW ordering (positive signed area)
    if polygon_area_signed(V) < 0:
        V = V[::-1]

    idx = list(range(len(V)))
    triangles = []

    def is_convex(a, b, c):
        return np.cross(b - a, c - b) > 1e-12

    def point_in_triangle(pt, a, b, c):
        # Barycentric technique (robust for strict inside)
        v0 = c - a
        v1 = b - a
        v2 = pt - a
        den = v0[0]*v1[1] - v1[0]*v0[1]
        if abs(den) < 1e-15:
            return False
        u = (v2[0]*v1[1] - v1[0]*v2[1]) / den
        v = (v0[0]*v2[1] - v2[0]*v0[1]) / den
        return (u > 1e-12) and (v > 1e-12) and (u + v < 1 - 1e-12)

    # Main ear-clipping loop
    guard = 0
    while len(idx) > 3 and guard < 5 * N:
        guard += 1
        ear_found = False
        for i in range(len(idx)):
            i_prev = idx[(i - 1) % len(idx)]
            i_curr = idx[i]
            i_next = idx[(i + 1) % len(idx)]
            a = V[i_prev]; b = V[i_curr]; c = V[i_next]
            if not is_convex(a, b, c):
                continue
            # check that no other vertex lies inside triangle abc
            other_indices = [j for j in idx if j not in (i_prev, i_curr, i_next)]
            any_inside = False
            for oi in other_indices:
                if point_in_triangle(V[oi], a, b, c):
                    any_inside = True
                    break
            if any_inside:
                continue
            # found an ear
            triangles.append([a, b, c])
            idx.pop(i)
            ear_found = True
            break
        if not ear_found:
            # polygon may be degenerate or numerical issues; break to avoid infinite loop
            break

    # remaining triangle
    if len(idx) == 3:
        a, b, c = V[idx[0]], V[idx[1]], V[idx[2]]
        triangles.append([a, b, c])

    return np.array(triangles)

def triangle_area(a, b, c):
    return 0.5 * abs(np.cross(b - a, c - a))

def triangle_areas(tris):
    return np.array([triangle_area(t[0], t[1], t[2]) for t in tris])

def random_points_in_triangle(a, b, c, n):
    # Vectorized barycentric sampling
    u = np.random.rand(n)
    v = np.random.rand(n)
    over = u + v > 1.0
    u[over] = 1 - u[over]
    v[over] = 1 - v[over]
    pts = a + np.outer(u, b - a) + np.outer(v, c - a)
    return pts

def uniform_sample_polygon_2d(vertices, n_samples):
    tris = triangulate_polygon(vertices)
    if len(tris) == 0:
        return np.empty((0,2))
    areas = triangle_areas(tris)
    probs = areas / areas.sum()
    counts = np.random.multinomial(n_samples, probs)
    samples = []
    for tri, cnt in zip(tris, counts):
        if cnt > 0:
            pts = random_points_in_triangle(tri[0], tri[1], tri[2], cnt)
            samples.append(pts)
    if samples:
        return np.vstack(samples)
    else:
        return np.empty((0,2))

def triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute area of triangle given by three 2D points."""
    return 0.5 * abs(np.cross(b - a, c - a))


def triangle_areas(tris: np.ndarray) -> np.ndarray:
    """Compute areas of multiple triangles."""
    return np.array([triangle_area(t[0], t[1], t[2]) for t in tris])


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    # Define a convex polygon (order matters — must go around the shape)
    polygon = np.array([[0, 0], [4, 0], [4, 3], [2, 5], [0, 3]])

    # Generate samples
    N = 2000
    samples = uniform_sample_polygon_2d(polygon, N)

    # Plot result
    plt.figure(figsize=(6, 6))
    plt.fill(polygon[:, 0], polygon[:, 1], edgecolor="black", fill=False, linewidth=2)
    plt.scatter(samples[:, 0], samples[:, 1], s=3, alpha=0.6)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title(f"Uniform Samples inside Polygon ({N} points)")
    plt.show()
