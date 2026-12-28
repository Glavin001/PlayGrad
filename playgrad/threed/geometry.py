"""XZ swept disks on the authored layouts. Boxes are [cx,cz,width,depth]."""

import itertools
from functools import lru_cache
from math import ceil, dist

from .core import nearest


def inside(p, b, radius):
    return (
        max(0, abs(p[0] - b[0]) - b[2] / 2) ** 2
        + max(0, abs(p[1] - b[1]) - b[3] / 2) ** 2
        < radius**2
    )


def segment_box(a, b, box, dx=0.0, dz=0.0):
    lo, hi = 0.0, 1.0
    for axis, r in enumerate((box[2] / 2 + dx, box[3] / 2 + dz)):
        delta, origin = b[axis] - a[axis], a[axis] - box[axis]
        if not delta:
            if abs(origin) >= r:
                return False
            continue
        first, last = (-r - origin) / delta, (r - origin) / delta
        lo, hi = max(lo, min(first, last)), min(hi, max(first, last))
        if lo >= hi:
            return False
    return True


def corners(box, offset):
    x, z, w, d = box[:4]
    return [
        (x + a * (w / 2 + offset), z + b * (d / 2 + offset))
        for a in (-1, 1)
        for b in (-1, 1)
    ]


def clear(a, b, boxes, radius, nav=False):
    for box in boxes:
        if not segment_box(a, b, box, radius + 0.1, radius + 0.1):
            continue
        if segment_box(a, b, box, radius, 0) or segment_box(a, b, box, 0, radius):
            return False
        if any(dist(p, nearest(p, a, b)) < radius for p in corners(box, 0)):
            return False
        if nav:
            n = max(1, ceil(dist(a, b) / 0.1))
            x, z = a
            for k in range(1, n + 1):
                u, v = a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n
                if inside((u, z), box, radius) or inside((x, v), box, radius):
                    return False
                x, z = u, v
    return True


@lru_cache(maxsize=16)
def floor_centers(regions):
    """Centers of maximal horizontal runs, merged through consecutive rows."""
    xs, zs = (
        sorted({p[axis] + side * p[axis + 2] / 2 for p in regions for side in (-1, 1)})
        for axis in (0, 1)
    )
    patches = []
    previous = {}
    for low, high in itertools.pairwise(zs):
        z = (low + high) / 2

        def owner(span, z=z):
            x = sum(span) / 2
            return next(
                (
                    i
                    for i in reversed(range(len(regions)))
                    if abs(x - regions[i][0]) <= regions[i][2] / 2 + 1e-7
                    and abs(z - regions[i][1]) <= regions[i][3] / 2 + 1e-7
                ),
                None,
            )

        current = {}
        for index, segments in itertools.groupby(itertools.pairwise(xs), owner):
            spans = list(segments)
            if index is None:
                continue
            left, right = spans[0][0], spans[-1][1]
            key = (index, left, right)
            if key in previous:
                patch = previous[key]
                patch[2] = high
            else:
                patch = [(left + right) / 2, low, high]
                patches.append(patch)
            current[key] = patch
        previous = current
    return tuple((x, (low + high) / 2) for x, low, high in patches)


@lru_cache(maxsize=16)
def _visibility_graph(options, boxes, radius):
    """Reuse the immutable part of each layout's navigation graph."""
    edges = {p: [] for p in options}
    for a, b in itertools.combinations(options, 2):
        if clear(a, b, boxes, radius, True):
            edges[a].append(b)
            edges[b].append(a)
    return {k: tuple(v) for k, v in edges.items()}


def path(a, b, boxes, radius, anchors, valid, regions=()):
    if not valid(a, radius) or not valid(b, radius):
        return []
    if clear(a, b, boxes, radius, True):
        return [a, b]
    points = set(anchors)
    if regions:
        points.update(floor_centers(tuple(tuple(r) for r in regions)))
    for box in boxes:
        points.update(corners(box, radius + 0.1))
    options = sorted(p for p in points if valid(p, radius))
    graph = _visibility_graph(
        tuple(options), tuple(tuple(box) for box in boxes), radius
    )
    points = [*options, a, b]
    best = {a: (0.0, [a])}
    visited = set()
    while True:
        reachable = [p for p in points if p in best and p not in visited]
        if not reachable:
            return []
        p = min(reachable, key=lambda k: best[k][0])
        cost, route = best[p]
        if p == b:
            return route
        visited.add(p)
        for q in options if p == a else [*graph[p], b]:
            new = cost + dist(p, q)
            if q in visited or q in best and new >= best[q][0] - 1e-7:
                continue
            if (p == a and clear(q, p, boxes, radius, True)) or (
                p != a and (q != b or clear(p, q, boxes, radius, True))
            ):
                best[q] = new, route + [q]


def along(route, fraction):
    lengths = [dist(a, b) for a, b in itertools.pairwise(route)]
    left = fraction * sum(lengths)
    for a, b, d in zip(route, route[1:], lengths):
        if left <= d:
            return [x + (y - x) * left / (d or 1) for x, y in zip(a, b)]
        left -= d
    return list(route[-1])


def move(pos, delta, radius, boxes, bounds, others=()):
    """Ordered axis sweeps. An overlapping circle can move outward."""
    x, z = pos
    xmin, xmax, zmin, zmax = bounds

    def blocked(p):
        if not (
            xmin + radius <= p[0] <= xmax - radius
            and zmin + radius <= p[1] <= zmax - radius
        ):
            return True
        if any(inside(p, b, radius) for b in boxes):
            return True
        for cx, cz, r in others:
            d2 = (p[0] - cx) ** 2 + (p[1] - cz) ** 2
            if d2 < (r + radius) ** 2 and d2 <= (x - cx) ** 2 + (z - cz) ** 2 + 1e-12:
                return True
        return False

    bx = blocked((x + delta[0], z))
    if not bx:
        x += delta[0]
    bz = blocked((x, z + delta[1]))
    if not bz:
        z += delta[1]
    return x, z, bx, bz


def ray_box(p, v, box, pad=0):
    """First distance on a 3D ray to an expanded vertical box."""
    from math import inf

    x, z, w, d, h = box
    near, far = 0, inf
    for u, speed, r in zip(
        (x - p[0], h / 2 - p[1], z - p[2]), v, (w / 2 + pad, h / 2 + pad, d / 2 + pad)
    ):
        if abs(speed) < 1e-12:
            if abs(u) > r:
                return inf
            continue
        lo, hi = (u - r) / speed, (u + r) / speed
        near, far = max(near, min(lo, hi)), min(far, max(lo, hi))
        if near > far:
            return inf
    return near


def ray_ball(p, v, center, radius):
    from math import inf, sqrt

    a = tuple(c - x for x, c in zip(p, center))
    b = sum(x * y for x, y in zip(a, v))
    c = sum(x * x for x in a) - radius**2
    if c <= 0:
        return 0.0
    if b < 0 or b * b < c:
        return inf
    return b - sqrt(b * b - c)


def look(s):
    from math import cos, sin

    a, b = s["yaw"], s["pitch"]
    return cos(a) * cos(b), sin(b), sin(a) * cos(b)


def visible(p, q, boxes):
    length = dist(p, q)
    if length <= 0.08:
        return True
    v = [(b - a) / length for a, b in zip(p, q)]
    return all(ray_box(p, v, b, 0.02) >= length - 0.08 for b in boxes)
