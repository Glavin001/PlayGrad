"""Discrete Player-1 crafting rules at the slot-action boundary.

The default scene uses the browser's gameplay stream. Material IDs and order,
recipe patterns and score rules follow base_2d_ui_crafting (notices/Player-1.txt).
Only the fixed-shape recipe matcher is JAX. No derivatives through clicks.
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from math import ceil

import jax
import jax.numpy as jnp

from .player_clock import command_ticks

MATERIALS = ("oak_log oak_planks stick coal cobblestone iron_ingot gold_ingot "
             "leather string wheat redstone feather").split()
CELLS = dict(zip("LPSKCIGHTWRF", MATERIALS), **{".": None})
# Insertion order affects seeded reset and the list of decoys.
RECIPES = {
    "oak_planks": "L", "stick": "P/P", "torch": "K/S", "crafting_table": "PP/PP",
    "wooden_pickaxe": "PPP/.S./.S.", "stone_pickaxe": "CCC/.S./.S.",
    "wooden_sword": "P/P/S", "stone_sword": "C/C/S",
    "wooden_axe": "PP/PS/.S", "stone_axe": "CC/CS/.S",
    "wooden_shovel": "P/S/S", "stone_shovel": "C/S/S",
    "iron_pickaxe": "III/.S./.S.", "iron_sword": "I/I/S", "iron_axe": "II/IS/.S",
    "furnace": "CCC/C.C/CCC", "chest": "PPP/P.P/PPP", "shield": "PIP/PPP/.P.",
    "iron_helmet": "III/I.I", "bread": "WWW", "bucket": "I.I/.I.",
}
PATTERNS = {k: [[CELLS[c] for c in row] for row in v.split("/")] for k, v in RECIPES.items()}
SMELT = {"iron_ore": "iron_ingot", "cactus": "green_dye", "potato": "baked_potato",
         "nether_gold_ore": "gold_ingot", "clay_ball": "brick", "beef": "cooked_beef",
         "birch_wood": "charcoal", "stone": "smooth_stone"}
FURNACE = {"smelt_"+output: source for source, output in SMELT.items()}
EQUIP = {metal+"_"+piece: i for metal in ("wooden", "iron")
         for i, piece in enumerate(("helmet", "chestplate", "leggings", "boots"))}
EQUIP["shield"] = 4


class Stream:
    """Unsigned Mulberry32 with JS-style bounded draws and Fisher-Yates order."""
    def __init__(self, seed):
        self.state = seed

    def random(self):
        self.state = (self.state + 0x6d2b79f5) & 0xffffffff
        x = self.state
        x = ((x ^ (x >> 15)) * (x | 1)) & 0xffffffff
        x ^= (x + (x ^ (x >> 7)) * (x | 61)) & 0xffffffff
        return (x ^ (x >> 14)) / 4294967296

    def pick(self, items, exclude):
        keys = [k for k in items if k != exclude]
        return keys[int(self.random()*len(keys))]

    def shuffle(self, items):
        result = list(items)
        for i in reversed(range(1, len(result))):
            j = int(self.random()*(i+1))
            result[i], result[j] = result[j], result[i]
        return result


def _stack(item, count=1):
    return {"item": item, "count": count} if count else None


def _max(item):
    if item in EQUIP or item.endswith(("_pickaxe", "_shovel", "_sword", "_axe")):
        return 1
    return 16 if item == "bucket" else 64


def _required(pattern):
    return Counter(c for row in pattern for c in row if c)


def _fits(pattern, n):
    return max(len(pattern), len(pattern[0])) <= n


def _round(s):
    count_decoys = 1 + int(1.5 * (ceil(s.get("difficulty", 1)) - 1))
    rng = Stream(s["rng"])
    selector = rng.pick(RECIPES, s["selector"])
    n = 0
    pool, candidates = [], []
    if rng.random() < .2:
        mode = "equipment"
        item = rng.pick(EQUIP, s["last_equip"])
        s["last_equip"] = item
        target = "equip_" + item
        pattern = [[item]]
        decoys = [x for x in rng.shuffle(EQUIP) if x != item]
        stacks = [_stack(item), *(_stack(x) for x in decoys[:count_decoys])]
    elif selector in ("torch", "stone_shovel", "bread"):
        mode = "furnace"
        target = rng.pick(FURNACE, s["last_smelt"])
        s["last_smelt"] = target
        pattern = [[FURNACE[target]]]
        candidates = list(FURNACE)
        stacks = [_stack(FURNACE[target]), _stack("coal", 4+int(rng.random()*4))]
        pool = [x for x in [*MATERIALS, *SMELT] if x not in (FURNACE[target], "coal")]
    else:
        target = selector
        n = 2 if target in ("oak_planks", "stick", "torch", "crafting_table") else 3
        mode = "inventory" if n == 2 else "workbench"
        pattern = PATTERNS[target]
        required = _required(pattern)
        stacks = [_stack(k, count+int(2*rng.random())) for k, count in required.items()]
        pool = [x for x in MATERIALS if x not in required]
        candidates = [k for k, rows in PATTERNS.items() if _fits(rows, n)]
    if pool:
        # Even discarded decoys consume a draw.
        decoys = [_stack(x, 1+int(rng.random()*3)) for x in rng.shuffle(pool)]
        stacks.extend(decoys[:count_decoys])
    inventory = [None]*36
    for i, stack in zip(rng.shuffle(range(36)), stacks):
        inventory[i] = stack
    book = []
    if candidates:
        others = [x for x in rng.shuffle(candidates) if x != target]
        book = rng.shuffle([target, *others[:14]])
    s.update(mode=mode, request=target, pattern=deepcopy(pattern), round=s["round"]+1,
             grid_size=n, inventory=inventory, grid=[None]*(n*n), cursor=None, book=book,
             selector=selector, book_open=False, category=0, book_rewarded=False, placements=0,
             equipment=[None]*5, selected=False, output=None, rng=rng.state,
             furnace_input=None, furnace_fuel=None, progress=0, burn=0)


def reset(seed=42, difficulty=1):
    s = dict(rng=(seed & 0xffffffff) or 0x6d2b79f5, round=0, selector=None, last_equip=None,
             last_smelt=None, completed=0, invalid=0, score=0., reward=0., terminated=False,
             ticks=0, reason=None, wrong=0, pointer=[640., 360.], truncated=False)
    if difficulty != 1:
        s["difficulty"] = difficulty
    _round(s)
    return s


def _placed(pattern, n, y, x, flip=False):
    board = [None]*(n*n)
    for r, row in enumerate(pattern):
        for c, item in enumerate(row[::-1] if flip else row):
            board[(r+y)*n+c+x] = item
    return board


def _encode(board):
    ids = {x: i for i, x in enumerate(MATERIALS, 1)}
    return [ids.get(x, -1) if x else 0 for x in board]


@lru_cache(maxsize=2)
def _bank(n):
    rows, owners = [], []
    for i, pat in enumerate(PATTERNS.values()):
        for y in range(n+1-len(pat)):
            for x in range(n+1-len(pat[0])):
                for flip in (False, True):
                    rows.append(_encode(_placed(pat, n, y, x, flip)))
                    owners.append(i)
    return jnp.asarray(rows), jnp.asarray(owners)


@jax.jit
def match(board, rows, owners, target):
    """All legal translations and reflections, exact output and partial score."""
    same = rows == board
    count = jnp.sum((rows != 0) & same, axis=1)
    best = jnp.max(jnp.where(owners == target, count, 0))
    exact = jnp.min(jnp.where(jnp.all(same, axis=1), owners, len(RECIPES)))
    return exact, best


def _measure(s):
    if s["mode"] == "furnace":
        count = sum(bool(s[k]) and s[k]["item"] == item for k, item in
                    (("furnace_input", FURNACE[s["request"]]), ("furnace_fuel", "coal")))
        unit = 1.
    elif s["grid_size"]:
        keys = list(RECIPES)
        board = _encode([x and x["item"] for x in s["grid"]])
        index, count = match(jnp.asarray(board), *_bank(s["grid_size"]), keys.index(s["request"]))
        count = int(count)
        unit = 2/sum(_required(s["pattern"]).values())
        s["output"] = None
        if int(index) < len(keys):
            item = keys[int(index)]
            s["output"] = _stack(item, 4 if item in ("oak_planks", "stick", "torch") else 1)
    else:
        return
    if count > s["placements"]:
        s["score"] += (count-s["placements"])*unit
        s["placements"] = count


def _reject(s, reason):
    s["invalid"] += 1
    s["reason"] = reason


def _complete(s, reward):
    s["score"] += reward
    s["completed"] += 1
    _round(s)


def _consume(value, n=1):
    return _stack(value["item"], value["count"]-n) if value else None


def _autofill(s, recipe):
    furnace = s["mode"] == "furnace"
    pat = [[FURNACE[recipe]]] if furnace else PATTERNS[recipe]
    previous = [s["furnace_input"]] if furnace else s["grid"]
    inv = deepcopy(s["inventory"])
    for value in previous:
        if not value:
            continue
        item, left = value["item"], value["count"]
        for stack in inv:
            if stack and stack["item"] == item:
                qty = min(left, _max(item)-stack["count"])
                stack["count"] += qty
                left -= qty
        if left:
            if None not in inv:
                return _reject(s, "inventory_full")
            inv[inv.index(None)] = _stack(item, left)
    size = s["grid_size"] or 1
    rows = _placed(pat, size, (size-len(pat))//2, (size-len(pat[0]))//2)
    for item in rows:
        if not item:
            continue
        for i, stack in enumerate(inv):
            if stack and stack["item"] == item:
                inv[i] = _consume(stack)
                break
        else:
            return _reject(s, "recipe_unavailable")
    s["inventory"] = inv
    if furnace:
        s.update(furnace_input=_stack(rows[0]), progress=0)
    else:
        s["grid"] = [_stack(x) if x else None for x in rows]
    _measure(s)


def _output(s):
    out, hand = s["output"], s["cursor"]
    if not out:
        return _reject(s, "output_unavailable")
    if hand and (hand["item"] != out["item"] or hand["count"]+out["count"] > _max(out["item"])):
        return _reject(s, "cursor_full")
    if out["item"] == s["request"].removeprefix("smelt_"):
        return _complete(s, 3.)
    s["wrong"] += 1
    s["cursor"] = _stack(out["item"], out["count"]+(hand["count"] if hand else 0))
    s["output"] = None
    s["grid"] = [_consume(x) for x in s["grid"]]
    _measure(s)


def _slot(s, kind, i, right):
    furnace = kind in ("furnace_input", "furnace_fuel")
    if ((kind == "equipment" and s["mode"] != "equipment")
            or (furnace and s["mode"] != "furnace")):
        return _reject(s, "outside_slot")
    slots = [s[kind]] if furnace else {"inventory": s["inventory"], "craft": s["grid"],
                                       "equipment": s["equipment"]}.get(kind, [])
    if not 0 <= i < len(slots):
        return _reject(s, "outside_slot")
    hand, dest = s["cursor"], slots[i]
    if not hand:
        if not dest:
            return _reject(s, "empty_slot")
        taken = (dest["count"]+1)//2 if right else dest["count"]
        s["cursor"], slots[i] = _stack(dest["item"], taken), _consume(dest, taken)
        if (kind == "inventory" and s["mode"] == "equipment" and not s["selected"]
                and s["request"] == "equip_"+dest["item"]):
            s["score"] += 1.
            s["selected"] = True
    else:
        item = hand["item"]
        if ((kind == "equipment" and EQUIP.get(item) != i)
                or (kind == "furnace_input" and item not in SMELT)
                or (kind == "furnace_fuel" and item != "coal")):
            return _reject(s, "slot_rejects_item")
        if dest and dest["item"] != item:
            if right:
                return _reject(s, "different_stack")
            slots[i], s["cursor"] = hand, dest
        else:
            prev = dest["count"] if dest else 0
            moved = min(_max(item)-prev, 1 if right else hand["count"])
            if not moved:
                return _reject(s, "stack_full")
            slots[i], s["cursor"] = _stack(item, prev+moved), _consume(hand, moved)
        if kind == "equipment" and s["request"] == "equip_"+item:
            return _complete(s, 2.)
    if furnace:
        s[kind] = slots[i]
    _measure(s)


def _heat(s, ticks=12):
    for _ in range(ticks):
        source, fuel, out = s["furnace_input"], s["furnace_fuel"], s["output"]
        item = source and SMELT[source["item"]]
        can_heat = item and (not out or out["item"] == item and out["count"] < _max(item))
        if can_heat and not s["burn"] and fuel:
            s["burn"] = 8000
            s["furnace_fuel"] = _consume(fuel)
        powered = min(1000/60, s["burn"])
        s["burn"] = max(0., s["burn"]-1000/60)
        if not item:
            s["progress"] = 0
        if can_heat:
            s["progress"] += powered
            if s["progress"] >= 1199.999:
                s["furnace_input"] = _consume(source)
                s["output"] = _stack(item, 1 + (out["count"] if out else 0))
                s["progress"] = 0


def _visible(s):
    category = s["category"]
    if category == 0:
        return s["book"]
    if s["mode"] == "furnace":
        food = ("smelt_baked_potato", "smelt_cooked_beef")
        return [x for x in s["book"] if (x in food) == (category == 2)]
    return [x for x in s["book"] if _max(x) == 1 and (category == 2 or x != "iron_helmet")]


def regions(s):
    template = s.get("template", "bench_left")
    for kind, i, x, y, size in _base_regions(s):
        if kind in ("book_category", "book_entry"):
            x += 660 if template == "book_right" else 0
        else:
            if s["book_open"]:
                x -= 504 if template == "book_right" else 0
            elif template != "bench_left":
                x += 235 if template == "bench_right" else 101
            if template == "inventory_upper":
                y += -280 if kind == "inventory" else 308
        yield kind, i, x, y, size


def _base_regions(s):
    """Default bench_left layout on the 1280 by 720 logical canvas, in draw order."""
    x = 595 if s["book_open"] else 237
    n = s["grid_size"]
    if s["mode"] == "equipment":
        for i in range(4):
            yield "equipment", i, x, 110+67*i, 67
        yield "equipment", 4, x+274, 312, 67
    else:
        yield "book_toggle", 0, x+(364 if n == 2 else 0), 301 if n == 2 else 206, 67
        yield "output", 0, x+(538 if n == 2 else 428), 172 if n == 2 else 206, 67
    if s["mode"] == "furnace":
        yield "furnace_input", 0, x+154, 144, 67
        yield "furnace_fuel", 0, x+154, 245, 67
    for i in range(n*n):
        yield "craft", i, x+(288 if n == 2 else 87)+67*(i % n), 138+67*(i//n), 67
    for i in range(36):
        yield "inventory", i, x+67*(i % 9), 603 if i >= 27 else 390+67*(i//9), 67
    if s["book_open"]:
        for i in range(3):
            yield "book_category", i, 64, 144+54*i, 48
        for i in range(len(_visible(s))):
            yield "book_entry", i, 140+82*(i % 5), 206+82*(i//5), 74


def _pointer_action(s, action):
    if action.get("id") not in ("control", "wait"):
        raise ValueError("expected a control or wait action")
    mouse = action.get("mouse", {})
    if mouse.get("mode", "relative") != "relative":
        raise ValueError("crafting requires relative pointer input")
    for i, (field, extent) in enumerate((("dx", 1280), ("dy", 720))):
        delta = mouse.get(field, 0)
        if not -1000 <= delta <= 1000:
            raise ValueError("relative movement outside [-1000,1000]")
        s["pointer"][i] = max(0, min(extent, s["pointer"][i]+delta*extent/1000/s.get("zoom", 1.)))
    if not action.get("mouse_click"):
        return dict(kind="wait")
    return _hit(s, s["pointer"], action["mouse_click"]["button"])


def _hit(s, point, button):
    px, py = point
    for kind, index, x, y, size in reversed(list(regions(s))):
        if x <= px <= x+size and y <= py <= y+size:
            return dict(kind=kind, index=index, button=button)
    return dict(kind="outside")


def gesture(state, point, button, start=None):
    """Native mouseup before the next timed action. Both slot operations share a tick."""
    s = deepcopy(state)
    s["pointer"] = list(point)
    if button == "left" and start is not None and not s["cursor"]:
        source = _hit(s, start, button)
        if source["kind"] not in ("inventory", "craft", "equipment", "furnace_input", "furnace_fuel"):
            _reject(s, "outside_slot")
            return s
        _activate(s, source)
        if not s["cursor"]:
            return s
    _activate(s, _hit(s, point, button))
    return s


def _activate(s, action):
    kind = action["kind"]
    i = action.get("index", 0)
    if type(i) is not int or action.get("button", "left") not in ("left", "right"):
        raise ValueError("expected an integer slot index and left or right button")
    right = action.get("button", "left") == "right"
    if kind == "book_toggle" and s["book"]:
        if right:
            _reject(s, "book_right_click")
        else:
            s["book_open"] = not s["book_open"]
            if s["book_open"] and not s["book_rewarded"]:
                s["book_rewarded"] = True
                s["score"] += 1.
    elif kind == "book_category" and s["book_open"] and 0 <= i < 3:
        if right:
            _reject(s, "category_right_click")
        else:
            s["category"] = i
    elif kind == "book_entry" and s["book_open"] and 0 <= i < len(_visible(s)):
        if right:
            _reject(s, "recipe_right_click")
        else:
            _autofill(s, _visible(s)[i])
    elif kind == "output" and s["mode"] != "equipment":
        _output(s)
    elif kind != "wait":
        _slot(s, kind, i, right)


def step(state, action):
    """Apply one slot action and return an independent, replayable state."""
    ticks = command_ticks(action)
    s = deepcopy(state)
    s["reason"] = None
    if action.get("type") == "game_step_action":
        action = _pointer_action(s, action)
    _activate(s, action)
    if s["mode"] == "furnace":
        _heat(s, ticks)
    s["ticks"] += ticks
    s["reward"] = s["score"] - state["score"]
    return s
