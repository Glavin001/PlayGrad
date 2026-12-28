"""Rectilinear union walls and scaled Player-1 floor templates. See notices/Player-1.txt."""

from itertools import pairwise


def walls(regions, thickness, height):
    """Return merged outside walls for a union of (x, z, width, depth) rooms."""
    xs = sorted({x + sign * w / 2 for x, z, w, d in regions for sign in (-1, 1)})
    zs = sorted({z + sign * d / 2 for x, z, w, d in regions for sign in (-1, 1)})
    cells = {
        (i, j)
        for i, (left, right) in enumerate(pairwise(xs))
        for j, (top, bottom) in enumerate(pairwise(zs))
        if any(
            abs((left + right) / 2 - x) <= w / 2
            and abs((top + bottom) / 2 - z) <= d / 2
            for x, z, w, d in regions
        )
    }
    edges = []
    for i, j in cells:
        for step in (-1, 1):
            if (i + step, j) not in cells:
                edges.append((0, xs[i + (step > 0)], step, zs[j], zs[j + 1]))
            if (i, j + step) not in cells:
                edges.append((1, zs[j + (step > 0)], step, xs[i], xs[i + 1]))
    merged = []
    for axis, at, sign, start, end in sorted(edges):
        if (
            merged
            and merged[-1][:3] == [axis, at, sign]
            and abs(merged[-1][4] - start) < 1e-6
        ):
            merged[-1][-1] = end
        else:
            merged.append([axis, at, sign, start, end])
    result = []
    for axis, at, sign, start, end in merged:
        edge = at + sign * thickness / 2
        mid = (start + end) / 2
        if axis:
            result.append([mid, edge, end - start, thickness, height])
        else:
            result.append([edge, mid, thickness, end - start, height])
    return result


ARCADE = [
    [[0, 0, 1040, 210], [-350, -15, 250, 550], [0, 0, 260, 570], [350, 15, 250, 550]],
    [
        [-375, 0, 250, 580],
        [375, 0, 250, 580],
        [0, -180, 920, 220],
        [0, 180, 920, 220],
        [0, 0, 220, 450],
    ],
    [
        [0, 0, 1040, 200],
        [-350, -120, 290, 350],
        [310, 120, 340, 350],
        [25, -155, 240, 270],
        [-40, 185, 250, 220],
    ],
    [
        [0, 0, 1030, 240],
        [-345, -190, 300, 200],
        [280, 190, 380, 200],
        [-360, -95, 190, 210],
        [340, 105, 190, 200],
    ],
]
HANGARS = [
    [[-305, 0, 420, 510], [325, 0, 350, 460], [5, -30, 480, 180]],
    [
        [0, 20, 1000, 210],
        [-305, -155, 370, 270],
        [325, 145, 360, 280],
        [295, -180, 280, 230],
    ],
    [
        [-415, 0, 230, 550],
        [415, 0, 230, 550],
        [0, -190, 950, 170],
        [0, 190, 950, 170],
        [0, 0, 190, 510],
    ],
    [
        [-350, -65, 340, 450],
        [0, 100, 320, 360],
        [355, -75, 320, 430],
        [-180, 80, 290, 180],
        [180, -55, 300, 180],
    ],
]


def floor(seed, perturbed=True, arena=False):
    index = (seed + int(perturbed)) % 4
    sx = [0.84, 0.92, 1][(seed >> (9 if arena else 8)) % 3]
    sy = [0.9 if arena else 0.88, 1][(seed >> 13) % 2]
    thickness = 16 if arena else 12
    rooms = [
        [569 + x * sx, 320 + y * sy, w * sx, h * sy]
        for x, y, w, h in (HANGARS if arena else ARCADE)[index]
    ]

    def bounds(boxes):
        return [
            [x - w / 2, y - h / 2, x + w / 2, y + h / 2] for x, y, w, h, *_ in boxes
        ]

    return {
        "regions": bounds(rooms),
        "walls": bounds(walls(rooms, thickness, thickness)),
    }


def arena(s, r):
    """Rebuild colliders, bounds and navigation anchors from the same sampled rooms."""
    from .threed.encounters import connected

    combat = s["game"].endswith("combat_arena")
    if s["game"].endswith(("duel", "precision")):
        return duel(s, r)
    staggered = r.random() >= 0.5
    shift = r.uniform(-1.2, 1.2)
    if combat:
        door, cover = r.uniform(3.4, 4.4), r.uniform(-0.45, 0.45)
        rooms = [
            [0, -2, 14, 12],
            [-13 - shift, -15 if staggered else -12, 11 if staggered else 10, 14],
            [13 + shift, -9 if staggered else -12, 10, 14 if staggered else 10],
            [3 if staggered else 0, -24, 14 if staggered else 16, 12],
        ]
        links = [
            (0, 1, 1),
            (0, 2, 1),
            (1, 3, 0),
            (2, 3, 0),
            (0, 3, 1) if staggered else (1, 2, 1),
        ]
        s["rooms"] = rooms
        s["patrol"] = [[0, -5.8], [-1.4, -6.6], [1.6, -6.9], [0.6, -4.9]] + [
            [x, z + d] for x, z, *_ in rooms[1:] for d in (-1.7, 1.7)
        ]
        blockers = [
            [-3.8 + cover, -4.5, 1.7, 1.0, 0.85],
            [3.8 - cover, -5.8, 1.8, 1.0, 1.05],
        ]
        relative = [
            (1, -2.3, -2.9, 2.0, 1.65, 2.25),
            (1, 2.2, 3.1, 1.85, 1.6, 2.1),
            (2, -2.4, -2.2, 1.8, 1.6, 1.6),
            (2, 2.5, 2.2, 1.8, 1.6, 1.4),
            (3, -3.4, -1.8, 2.1, 1.1, 1.05),
            (3, 3.2, 2.8, 2.1, 1.1, 0.92),
        ]
        thickness, height = 0.28, 3.8
    else:
        door = r.uniform(3.8, 4.8)
        rooms = [
            [0, 0, 18, 18],
            [-16 - shift, -6 if staggered else -2, 11, 12],
            [15 + shift, 2 if staggered else -4, 10, 13],
            [3 if staggered else 0, -17, 16, 10],
        ]
        links = [(0, 1, 1), (0, 2, 1), (0, 3, 0), (1, 3, 0)]
        if staggered:
            links.append((2, 3, 0))
        s["anchors"] = [[x + d, z - d] for x, z, *_ in rooms for d in (0, -1.8, 1.8)]
        blockers = [[-5.3, -4.8, 2.1, 1.2, 0.88], [4.8, -3.7, 1.7, 1.1, 0.82]]
        relative = [
            (1, -3.2, -3.5, 1.5, 1.2, 0.75),
            (1, 3.2, 3.5, 1.5, 1.2, 0.75),
            (2, -2.5, -3.8, 1.8, 1.8, 0.78),
            (2, 2.5, 3.8, 1.8, 1.8, 0.78),
            (3, 0, -3, 4.4, 1.6, 0.9),
        ]
        thickness, height = 0.36, 2.8
    blockers += [
        [rooms[i][0] + x, rooms[i][1] + z, *size] for i, x, z, *size in relative
    ]
    regions = [list(p) for p in connected(rooms, links, door)]
    s["regions"] = regions
    s["boxes"] = walls(regions, thickness, height) + blockers
    s["bounds"] = [
        min(x - w / 2 for x, z, w, d in regions),
        max(x + w / 2 for x, z, w, d in regions),
        min(z - d / 2 for x, z, w, d in regions),
        max(z + d / 2 for x, z, w, d in regions),
    ]


def duel(s, r):
    limit = 1.4 if s["spear"] else 1.2
    west, east = [r.uniform(-limit, limit) for _ in range(2)]
    if s["spear"]:
        regions = [[0, 0, 14, 22], [-9, west, 6, 12], [9, east, 6, 12]]
        north, south = -7.7 + r.uniform(-0.6, 0.6), 7.7 + r.uniform(-0.6, 0.6)
        blockers = [
            [-4.8, west, 1.25, r.uniform(4.5, 6.2), 2.4],
            [4.8, east, 1.25, r.uniform(4.5, 6.2), 2.4],
            [-3.5, north, 1.9, 1.1, 0.68],
            [3.5, south, 1.9, 1.1, 0.68],
        ]
        height = 3.2
    else:
        regions = [[0, 0, 14, 20], [-10, west, 6.5, 9], [10, east, 6.5, 9]]
        blockers = [
            [side * 6.6, z + end * 3.5, 0.42, 2, 3.6]
            for side, z in ((-1, west), (1, east))
            for end in (-1, 1)
        ]
        blockers.extend(
            [
                [-3.7, r.uniform(-2.6, -1.0), 1.35, 1, 0.7],
                [3.7, r.uniform(1.0, 2.6), 1.35, 1, 0.7],
            ]
        )
        height = 5.3
    s.update(regions=regions, boxes=walls(regions, 0.32, height) + blockers)
