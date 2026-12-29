"""20 programs that the framework can't convert into steps: the test set for item 5 of the roadmap, "Clear report".
What bg.report and bg.teach do with them, and how the set was picked: docs/research/clear-report.md. Run from the repository root:

    export JAX_PLATFORMS=cpu PYTHONPATH=.
    python reports/behaviorgrad/unconvertible.py list                # every program with its line and reason
    python reports/behaviorgrad/unconvertible.py check               # both versions give the same results, and only the second can be converted
    python reports/behaviorgrad/unconvertible.py today OUT.jsonl     # what bg.report and bg.teach do with both versions

Every program comes twice. The first version is written as an author might write it. The second, whose name ends in _steps, gives the same results and can be converted.
"""
import heapq
import inspect
import itertools
import json
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
import os
import random
import re
import subprocess
import sys
import time
import traceback
from typing import NamedTuple
import warnings

import behaviorgrad as bg

HERE = os.path.basename(__file__)
CASES = []


class Case(NamedTuple):
    name: str
    original: object
    written: object   # the same calculation, written so that it can be converted
    line: str         # the line of the original that can't be converted, as it stands in the code
    also: tuple       # other lines that a report may name just as well, such as the `if` around a `break`
    why: str
    write: str        # what the author should write instead, in short
    best: object      # for hidden choices: which of the results counts, min or max
    helpers: tuple    # functions outside of the rule in which a line may lie

    def number(self, line):
        """The number of a line in this file"""
        found = [n + i for f in (self.original, *self.helpers) for lines, n in [inspect.getsourcelines(inspect.unwrap(f))] for i, text in enumerate(lines) if text.strip() == line]
        if len(found) != 1:
            raise ValueError(f"{self.name}: {line!r} stands in the code {len(found)} times")
        return found[0]


def case(original, line, why, write, also=(), best=None, helpers=()):
    """Goes above the second version"""
    def add(written):
        CASES.append(Case(original.__name__, original, written, line, also, why, write, best, helpers))
        return written
    return add


# 1. How many months until a loan is paid back?

@bg.rule
def loan(debt: bg.Real(100, 900, "dollars"), interest: bg.Real(0, .03, "per month"), pay: bg.Real(100, 300, "dollars")):
    months = 0
    while debt > 0:
        debt = debt * (1 + interest) - pay
        months += 1
    return months


@case(loan, "while debt > 0:",
      why="The inputs decide how many rounds there are, so there is no fixed list of steps.",
      write="a `for` loop with the largest possible number of rounds, in which a round after the end adds 0")
@bg.rule
def loan_steps(debt: bg.Real(100, 900, "dollars"), interest: bg.Real(0, .03, "per month"), pay: bg.Real(100, 300, "dollars")):
    left, months = bg.table(), bg.table()
    left[0], months[0] = debt, 0
    for i in range(12):  # 900 dollars at 3% are paid back after 11 months at the latest
        months[i + 1] = months[i] + bg.where(left[i] > 0, 1, 0)
        left[i + 1] = left[i] * (1 + interest) - pay  # stays below 0 once it is there
    return months[12]


# 2. A bakery serves its queue until an order is larger than what is left. How many loaves are left over after four days?

QUEUE = [(day, place) for day in range(4) for place in range(5)]


@bg.rule
def bakery(loaves: bg.Count(10, 25, "a day"), orders: bg.Many(bg.Count(1, 9), over=QUEUE)):
    left_over = 0
    for day in range(4):
        left = loaves
        for place in range(5):
            if orders[day, place] > left:
                break
            left -= orders[day, place]
        left_over += left
    return left_over


@case(bakery, "break", also=("if orders[day, place] > left:",),
      why="The inputs decide in which round the loop ends, so the rounds after it are steps in some runs and not in others.",
      write="let the loop run to its end, and carry along whether the shop is still open")
@bg.rule
def bakery_steps(loaves: bg.Count(10, 25, "a day"), orders: bg.Many(bg.Count(1, 9), over=QUEUE)):
    left, closed, left_over = bg.table(), bg.table(), bg.table({-1: 0})
    for day in range(4):
        left[day, -1], closed[day, -1] = loaves, 0
        for place in range(5):
            closed[day, place] = bg.where(orders[day, place] > left[day, place - 1], 1, closed[day, place - 1])
            left[day, place] = bg.where(closed[day, place] == 1, left[day, place - 1], left[day, place - 1] - orders[day, place])
        left_over[day] = left_over[day - 1] + left[day, 4]
    return left_over[3]


# 3. The first amount on a bank statement that was already paid before, or 0

@bg.rule
def paid_twice(amounts: bg.Many(bg.Count(1, 60, "dollars"), 8)):
    for later in range(8):
        for earlier in range(later):
            if amounts[later] == amounts[earlier]:
                return amounts[later]
    return 0


@case(paid_twice, "return amounts[later]", also=("if amounts[later] == amounts[earlier]:",),
      why="The inputs decide in which round the function ends, and which number it returns.",
      write="let the loops run to their end, and keep the first amount found in a variable")
@bg.rule
def paid_twice_steps(amounts: bg.Many(bg.Count(1, 60, "dollars"), 8)):
    again, first = bg.table({(i, -1): 0 for i in range(8)}), bg.table({-1: 0})
    for later in range(8):
        for earlier in range(later):
            again[later, earlier] = bg.where(amounts[later] == amounts[earlier], amounts[later], again[later, earlier - 1])
        first[later] = bg.where(first[later - 1] > 0, first[later - 1], again[later, later - 1])
    return first[7]


# 4. What does a taxi trip cost, with one price for every started zone of 5 km?

ZONES = 4, 7, 9, 14, 15, 21


@bg.rule
def taxi(km: bg.Real(0, 29, "km"), bags: bg.Count(0, 3)):
    fare = ZONES[int(km / 5)]
    return fare + 1.5 * bags


@case(taxi, "fare = ZONES[int(km / 5)]",
      why="The place that is read depends on the inputs, and `int` cuts a real number off, which leaves no trace of where it came from.",
      write="go through all places and keep the last one whose border is reached")
@bg.rule
def taxi_steps(km: bg.Real(0, 29, "km"), bags: bg.Count(0, 3)):
    fare = bg.table()
    fare[0] = 4
    for zone in range(1, 6):
        fare[zone] = bg.where(km / 5 >= zone, ZONES[zone], fare[zone - 1])
    return fare[5] + 1.5 * bags


# 5. How many votes does the winner get?

@bg.rule
def election(votes: bg.Many(bg.Count(0, 3, "candidate"), 9)):
    counts = [0, 0, 0, 0]
    for vote in votes:
        counts[vote] += 1
    return max(counts)


@case(election, "counts[vote] += 1",
      why="The place that is written depends on the inputs.",
      write="go through all candidates, and add 1 where the vote is for this one")
@bg.rule
def election_steps(votes: bg.Many(bg.Count(0, 3, "candidate"), 9)):
    counts = bg.table({(who, -1): 0 for who in range(4)})
    for who in range(4):
        for i in range(9):
            counts[who, i] = counts[who, i - 1] + bg.where(votes[i] == who, 1, 0)
    return bg.max({who: counts[who, 8] for who in range(4)})


# 6. How many metres does a hike go up, if readings of 90 and more are errors of the sensor?

@bg.rule
def hike(heights: bg.Many(bg.Real(0, 100, "m"), 10)):
    good = []
    for h in heights:
        if h < 90:
            good.append(h)
    climb = 0
    for before, after in zip(good, good[1:]):
        climb += max(after - before, 0)
    return climb


@case(hike, "good.append(h)", also=("if h < 90:",),
      why="The inputs decide how long the list gets and which reading stands where.",
      write="keep the last good reading in a variable, in place of a list of all")
@bg.rule
def hike_steps(heights: bg.Many(bg.Real(0, 100, "m"), 10)):
    last, climb = bg.table(), bg.table()
    last[-1], climb[-1] = 90, 0  # 90 is above every good reading, so the first one is no climb
    for i in range(10):
        up = bg.max(heights[i] - last[i - 1], 0)
        climb[i] = climb[i - 1] + bg.where(heights[i] < 90, up, 0)
        last[i] = bg.where(heights[i] < 90, heights[i], last[i - 1])
    return climb[9]


# 7. The largest poster that fits on a row of house fronts

@bg.rule
def poster(fronts: bg.Many(bg.Real(1, 9, "m"), 7)):
    best, rising = 0, []
    for i, height in enumerate([*fronts, 0]):
        start = i
        while rising and rising[-1][1] >= height:
            start, low = rising.pop()
            best = max(best, low * (i - start))
        rising.append((start, height))
    return best


@case(poster, "start, low = rising.pop()", also=("while rising and rising[-1][1] >= height:",),
      why="The inputs decide how much is taken off the list, so nobody knows beforehand what lies on top.",
      write="go through every stretch from one front to another, with its lowest front")
@bg.rule
def poster_steps(fronts: bg.Many(bg.Real(1, 9, "m"), 7)):
    low = bg.table()
    for last in range(7):  # low[last, first]: the lowest front from first to last
        low[last, last] = fronts[last]
        for first in range(last):
            low[last, first] = bg.min(low[last - 1, first], fronts[last])
    return bg.max({(last, first): low[last, first] * (last - first + 1) for last in range(7) for first in range(last + 1)})


# 8. For how many hours is a room taken, if bookings can overlap?

@bg.rule
def room(start: bg.Many(bg.Count(0, 9, "o'clock"), 4), hours: bg.Many(bg.Count(1, 3, "h"), 4)):
    taken = [0] * 12
    for s, h in zip(start, hours):
        taken[s:s + h] = [1] * h
    return sum(taken)


@case(room, "taken[s:s + h] = [1] * h",
      why="Which places are written, and how many, depends on the inputs.",
      write="go through all hours, and ask for each whether it lies inside of a booking")
@bg.rule
def room_steps(start: bg.Many(bg.Count(0, 9, "o'clock"), 4), hours: bg.Many(bg.Count(1, 3, "h"), 4)):
    taken, total = bg.table({(hour, -1): 0 for hour in range(12)}), bg.table({-1: 0})
    for hour in range(12):
        for i in range(4):
            begun = bg.where(start[i] <= hour, 1, 0)
            taken[hour, i] = bg.where(hour < start[i] + hours[i], bg.max(taken[hour, i - 1], begun), taken[hour, i - 1])
        total[hour] = total[hour - 1] + taken[hour, 3]
    return total[11]


# 9. The middle one of seven response times

@bg.rule
def middle(times: bg.Many(bg.Real(1, 50, "ms"), 7)):
    return sorted(times)[3]


@case(middle, "return sorted(times)[3]",
      why="The inputs decide the order, and there are 5,040 orders of seven numbers.",
      write="move the largest number to the end with `bg.max` and `bg.min`, four times")
@bg.rule
def middle_steps(times: bg.Many(bg.Real(1, 50, "ms"), 7)):
    row, top = bg.table({(0, i): t for i, t in enumerate(times)}), bg.table()
    for r in range(4):
        top[r, 0] = row[r, 0]
        for i in range(1, 7 - r):
            top[r, i] = bg.max(top[r, i - 1], row[r, i])
            row[r + 1, i - 1] = bg.min(top[r, i - 1], row[r, i])
    return top[3, 3]


# 10. On how many days was it hotter than on average?

@bg.rule
def hot_days(degrees: bg.Many(bg.Real(10, 35, "C"), 10)):
    average = sum(degrees) / 10
    return sum(1 for d in degrees if d > average)


@case(hot_days, "return sum(1 for d in degrees if d > average)",
      why="The inputs decide which days are in the sum, so its formula changes from run to run.",
      write="add up all days, each with 1 or 0")
@bg.rule
def hot_days_steps(degrees: bg.Many(bg.Real(10, 35, "C"), 10)):
    average, count = bg.table(), bg.table({-1: 0})
    average[0] = sum(degrees) / 10
    for i in range(10):
        count[i] = count[i - 1] + bg.where(degrees[i] > average[0], 1, 0)
    return count[9]


# 11. In how many hours did at least one of three machines run too hot?

MACHINES = [(hour, machine) for hour in range(6) for machine in range(3)]


@bg.rule
def alarms(heat: bg.Many(bg.Real(20, 100, "C"), over=MACHINES)):
    count = 0
    for hour in range(6):
        if any(heat[hour, machine] > 80 for machine in range(3)):
            count += 1
    return count


@case(alarms, "if any(heat[hour, machine] > 80 for machine in range(3)):",
      why="`any` stops at the first hot machine, so the inputs decide how many are looked at.",
      write="compare the largest of the three with 80")
@bg.rule
def alarms_steps(heat: bg.Many(bg.Real(20, 100, "C"), over=MACHINES)):
    count = bg.table({-1: 0})
    for hour in range(6):
        hottest = bg.max({machine: heat[hour, machine] for machine in range(3)})
        count[hour] = count[hour - 1] + bg.where(hottest > 80, 1, 0)
    return count[5]


# 12. Postage for seven parcels, with a price function that the author already had

def postage(kg):
    if kg <= 2:
        return 5
    if kg <= 10:
        return 9 + .5 * (kg - 2)
    return 17 + kg


@bg.rule
def shipment(parcels: bg.Many(bg.Real(.1, 30, "kg"), 7)):
    return sum(postage(kg) for kg in parcels)


@case(shipment, "return sum(postage(kg) for kg in parcels)", also=("if kg <= 2:", "if kg <= 10:"), helpers=(postage,),
      why="The decisions are in a function outside of the rule, so they don't stand in the code that is converted.",
      write="move the function into the rule, with `bg.where` in place of its `if`s")
@bg.rule
def shipment_steps(parcels: bg.Many(bg.Real(.1, 30, "kg"), 7)):
    total = bg.table({-1: 0})
    for i, kg in enumerate(parcels):
        heavy = bg.where(kg <= 10, 9 + .5 * (kg - 2), 17 + kg)
        total[i] = total[i - 1] + bg.where(kg <= 2, 5, heavy)
    return total[6]


# 13. How long is the way to the shop that is cheapest, if a kilometre costs 2?

@bg.rule
def shop(price: bg.Many(bg.Real(20, 40, "dollars"), 6), km: bg.Many(bg.Real(0, 9, "km"), 6)):
    best = min(range(6), key=lambda i: price[i] + 2 * km[i])
    return km[best]


@case(shop, "best = min(range(6), key=lambda i: price[i] + 2 * km[i])",
      why="The result of `min` is a number of a shop, not a price. It depends on the inputs and is used as a place in the next line.",
      write="go through the shops, and carry along the lowest cost and the way that belongs to it")
@bg.rule
def shop_steps(price: bg.Many(bg.Real(20, 40, "dollars"), 6), km: bg.Many(bg.Real(0, 9, "km"), 6)):
    cost, way = bg.table(), bg.table()
    cost[0], way[0] = price[0] + 2 * km[0], km[0]
    for i in range(1, 6):
        here = price[i] + 2 * km[i]
        way[i] = bg.where(here < cost[i - 1], km[i], way[i - 1])
        cost[i] = bg.min(cost[i - 1], here)
    return way[5]


# 14. When are all jobs done, if each goes to the first of three workers who is free?

@bg.rule
def workers(jobs: bg.Many(bg.Real(1, 9, "h"), 8)):
    free = [0, 0, 0]
    for job in jobs:
        heapq.heapreplace(free, free[0] + job)
    return max(free)


@case(workers, "heapq.heapreplace(free, free[0] + job)",
      why="The library compares and moves numbers in compiled code, which has no lines that could be converted.",
      write="keep the three times in order with `bg.min` and `bg.max`")
@bg.rule
def workers_steps(jobs: bg.Many(bg.Real(1, 9, "h"), 8)):
    first, second, third = bg.table({-1: 0}), bg.table({-1: 0}), bg.table({-1: 0})
    for i, job in enumerate(jobs):
        first[i] = bg.min(first[i - 1] + job, second[i - 1])
        rest = bg.max(first[i - 1] + job, second[i - 1])
        second[i] = bg.min(rest, third[i - 1])
        third[i] = bg.max(rest, third[i - 1])
    return third[7]


# 15. How many eggs are left over, if all boxes are filled?

@bg.rule
def eggs(eggs: bg.Count(0, 999), box: bg.Count(4, 30)):
    return eggs % box


@case(eggs, "return eggs % box",
      why="Both numbers change, and the box can fit in 0 to 249 times. Every number of times is an option of its own.",
      write="take away 128 boxes if they fit, then 64, 32 and so on down to 1")
@bg.rule
def eggs_steps(eggs: bg.Count(0, 999), box: bg.Count(4, 30)):
    left = bg.table({-1: eggs})
    for i in range(8):
        boxes = 2 ** (7 - i) * box
        left[i] = bg.where(left[i - 1] >= boxes, left[i - 1] - boxes, left[i - 1])
    return left[7]


# 16. What does a trip cost, if the student has to pick the cheapest way to travel?

@bg.rule
def travel(km: bg.Real(5, 400, "km"), people: bg.Count(1, 5), *, by: bg.Choice("car", "train", "bus")):
    if by == "car":
        return 20 + .3 * km
    if by == "train":
        return .15 * km * people
    return 6 * people + .06 * km * people


@case(travel, 'def travel(km: bg.Real(5, 400, "km"), people: bg.Count(1, 5), *, by: bg.Choice("car", "train", "bus")):', best=min,
      why="The result depends on a choice that is not an input, and the rule does not say which choice is the best one.",
      write="calculate every choice, and take the smallest with `bg.min`")
@bg.rule
def travel_steps(km: bg.Real(5, 400, "km"), people: bg.Count(1, 5)):
    return bg.min(car=20 + .3 * km, train=.15 * km * people, bus=6 * people + .06 * km * people)


# 17. The check digit of a member number

@bg.rule
def check_digit(member: bg.Count(0, 999)):
    return sum(int(digit) for digit in str(member)) % 10


@case(check_digit, "return sum(int(digit) for digit in str(member)) % 10",
      why="The number becomes text, and text has no numbers that a step could read.",
      write="get the digits with `//` and `%`")
@bg.rule
def check_digit_steps(member: bg.Count(0, 999)):
    below = member % 100
    return (member // 100 + below // 10 + below % 10) % 10


# 18. How many different numbers come up in seven throws of a die?

@bg.rule
def throws(dice: bg.Many(bg.Count(1, 6), 7)):
    return len(set(dice))


@case(throws, "return len(set(dice))",
      why="The inputs decide how many numbers the set holds, and a set does not say which ones were equal.",
      write="compare every throw with those before it, and count it if none is equal")
@bg.rule
def throws_steps(dice: bg.Many(bg.Count(1, 6), 7)):
    again, count = bg.table({(i, -1): 0 for i in range(7)}), bg.table({-1: 0})
    for i in range(7):
        for j in range(i):
            again[i, j] = bg.where(dice[i] == dice[j], 1, again[i, j - 1])
        count[i] = count[i - 1] + 1 - again[i, i - 1]
    return count[6]


# 19. The average order of a day, on which there may be no order at all

@bg.rule
def average_order(sales: bg.Real(0, 500, "dollars"), orders: bg.Count(0, 9)):
    try:
        return sales / orders
    except ZeroDivisionError:
        return 0


@case(average_order, "return sales / orders", also=("except ZeroDivisionError:", "try:"),
      why="Whether the error comes up depends on the inputs, and no comparison in the code says when.",
      write="ask for 0 orders with `bg.where`, and never divide by 0")
@bg.rule
def average_order_steps(sales: bg.Real(0, 500, "dollars"), orders: bg.Count(0, 9)):
    return bg.where(orders == 0, 0, sales / bg.max(orders, 1))


# 20. What is in three savings accounts together, if each runs for its own number of years and small balances get a bonus?

@bg.rule
def savings(start: bg.Many(bg.Real(0, 50, "dollars"), 3), years: bg.Many(bg.Count(1, 9), 3)):
    total = 0
    for money, long in zip(start, years):
        for _ in range(long):
            money += max(5 - money / 10, 1)
        total += money
    return total


@case(savings, "for _ in range(long):",
      why="An input decides how many rounds there are, so there is no fixed list of steps.",
      write="always run the largest number of rounds, and change nothing in a round after the last year")
@bg.rule
def savings_steps(start: bg.Many(bg.Real(0, 50, "dollars"), 3), years: bg.Many(bg.Count(1, 9), 3)):
    money, total = bg.table(), bg.table({-1: 0})
    for account in range(3):
        money[account, 0] = start[account]
        for year in range(9):
            bonus = bg.max(5 - money[account, year] / 10, 1)
            money[account, year + 1] = money[account, year] + bg.where(year < years[account], bonus, 0)
        total[account] = total[account - 1] + money[account, 9]
    return total[2]


# Is the named line really what stands in the way? These programs also hold `max` or `if`, which the framework will follow by itself later.
# Here that is already written with bg.max, bg.where and bg.table, and only the named line is left as it was. They must not be convertible either.

def alone(f):
    ALONE[f.__name__] = bg.rule(f)


ALONE = {}


@alone
def bakery(loaves: bg.Count(10, 25), orders: bg.Many(bg.Count(1, 9), over=QUEUE)):
    left, left_over = bg.table(), bg.table({-1: 0})
    for day in range(4):
        left[day, -1], last = loaves, -1
        for place in range(5):
            if orders[day, place] > left[day, place - 1]:
                break
            left[day, place], last = left[day, place - 1] - orders[day, place], place
        left_over[day] = left_over[day - 1] + left[day, last]
    return left_over[3]


@alone
def paid_twice(amounts: bg.Many(bg.Count(1, 60), 8)):
    same = bg.table()
    for later in range(8):
        for earlier in range(later):
            same[later, earlier] = bg.where(amounts[later] == amounts[earlier], 1, 0)
            if same[later, earlier] == 1:
                return amounts[later]
    return 0


@alone
def election(votes: bg.Many(bg.Count(0, 3), 9)):
    counts = [0, 0, 0, 0]
    for vote in votes:
        counts[vote] += 1
    return bg.max(counts)


@alone
def hike(heights: bg.Many(bg.Real(0, 100), 10)):
    good, climb = [], bg.table({0: 0})
    for h in heights:
        if h < 90:
            good.append(h)
    for i in range(1, len(good)):
        climb[i] = climb[i - 1] + bg.max(good[i] - good[i - 1], 0)
    return climb[max(len(good) - 1, 0)]


@alone
def poster(fronts: bg.Many(bg.Real(1, 9), 7)):
    best, rising = 0, []
    for i, height in enumerate([*fronts, 0]):
        start = i
        while rising and rising[-1][1] >= height:
            start, low = rising.pop()
            best = bg.max(best, low * (i - start))
        rising.append((start, height))
    return best


@alone
def alarms(heat: bg.Many(bg.Real(20, 100), over=MACHINES)):
    count = bg.table({-1: 0})
    for hour in range(6):
        count[hour] = count[hour - 1] + bg.where(any(heat[hour, machine] > 80 for machine in range(3)), 1, 0)
    return count[5]


@alone
def workers(jobs: bg.Many(bg.Real(1, 9), 8)):
    free = [0, 0, 0]
    for job in jobs:
        heapq.heapreplace(free, free[0] + job)
    return bg.max(free)


@alone
def savings(start: bg.Many(bg.Real(0, 50), 3), years: bg.Many(bg.Count(1, 9), 3)):
    money, total = bg.table(), bg.table({-1: 0})
    for account in range(3):
        money[account, 0] = start[account]
        for year in range(years[account]):
            money[account, year + 1] = money[account, year] + bg.max(5 - money[account, year] / 10, 1)
        total[account] = total[account - 1] + money[account, year + 1]
    return total[2]


# Do both versions give the same results?

def numbers(kind, rng, edge):
    """One value of an input. edge: only its ends, its middle and round numbers between, so that ties and borders come up often"""
    if isinstance(kind, bg.Many):
        some = [numbers(kind.kind, rng, edge) for _ in range(kind.n)]
        return [some[0]] * kind.n if edge and rng.random() < .1 else some
    if isinstance(kind, bg.Choice):
        return rng.choice(kind.options)
    if kind.whole:
        return rng.choice([kind.low, kind.low + 1, (kind.low + kind.high) // 2, kind.high - 1, kind.high]) if edge else rng.randint(kind.low, kind.high)
    round_ones = [x for x in range(int(kind.low), int(kind.high) + 1) if kind.low <= x <= kind.high]
    return rng.choice([kind.low, kind.high, (kind.low + kind.high) / 2, rng.choice(round_ones or [kind.low]), rng.choice(round_ones or [kind.low])]) if edge else rng.uniform(kind.low, kind.high)


def result(c, given):
    """What the original gives. With hidden choices: the best over all of them"""
    if not c.original.hidden:
        return c.original(**given)
    options = [[(k, o) for o in c.original.kinds[k].options] for k in c.original.hidden]
    return c.best(c.original(**given, **dict(way)) for way in itertools.product(*options))


def same(c, random_ones=1000, edges=2000, seed=0):
    """(inputs tried, the first one with two different results or None)"""
    rng = random.Random(seed)
    for n in range(random_ones + edges):
        given = {k: numbers(c.original.kinds[k], rng, n >= random_ones) for k in c.original.seen}
        def fresh(): return {k: list(v) if isinstance(v, list) else v for k, v in given.items()}  # a program may change its lists
        a, b = result(c, fresh()), c.written(**fresh())
        if not abs(a - b) <= 1e-9 * max(1, abs(a)):
            return n + 1, (given, a, b)
    return random_ones + edges, None


def check(i):
    """One program: (inputs tried, the first difference, whether the first version with only the named line left is refused, what stands in the way of the second)"""
    from behaviorgrad.steps import obstacles
    c = CASES[i]
    [c.number(l) for l in (c.line, *c.also)]
    first = ALONE.get(c.name, c.original)
    n, differs = same(c)
    if first is not c.original and not differs:
        _, differs = same(c._replace(written=first), 300, 300)
    try:
        said = " ".join(obstacles(first))
        agrees = "a choice is missing" if first.hidden else "no decision found" if "no decision" in said else "refused" if said else "CAN BE CONVERTED"
    except Exception as e:
        agrees = f"stops ({type(e).__name__})"
    return n, differs, agrees, obstacles(c.written)


# What happens today?

def ask(f, runs):
    """What bg.report and bg.teach say about one program, without judging it"""
    out = {}
    for what in ("report", "teach"):
        began = time.time()
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            try:
                if what == "report":
                    said = bg.report(f)
                    out[what] = dict(problems=said["problems"], steps=said.get("steps"))
                else:
                    said = bg.teach(f, budget=runs)
                    out[what] = dict(by=said.teacher, error=said.error / said.spread, says=str(said))
            except Exception as e:
                where = [t.lineno for t in traceback.extract_tb(e.__traceback__) if os.path.basename(t.filename) == HERE and t.name not in ("ask", "main")]
                out[what] = dict(stops=f"{type(e).__name__}: {e}", traceback=where)
        out[what] |= dict(warnings=[str(w.message) for w in heard], seconds=round(time.time() - began, 1))
    return out


def named(c, text):
    """Does the text name a line that is right, another line of this file, or none?"""
    lines = {int(n) for n in re.findall(re.escape(HERE) + r":(\d+)", text)}
    return "right" if lines & {c.number(l) for l in (c.line, *c.also)} else "other" if lines else "none"


def today(path, runs=50, at_once=int(os.environ.get("AT_ONCE", os.cpu_count()))):
    """One process for each version of each program. Writes every message to the file."""
    def one(job):
        c, which = job
        done = subprocess.run([sys.executable, __file__, "one", c.name, which, str(runs)], stdout=subprocess.PIPE, text=True)
        said = json.loads(done.stdout.splitlines()[-1]) if done.returncode == 0 else dict(failed=done.returncode)
        return dict(program=c.name, version=which, line=c.number(c.line), named=named(c, json.dumps(said.get("report", "")))) | said
    with open(path, "w") as out, ThreadPool(at_once) as pool:
        for row in pool.imap_unordered(one, [(c, which) for which in ("original", "written") for c in CASES]):
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{row['program']:<14} {row['version']:<9} line named: {row['named']}", flush=True)


def main(how="list", *rest):
    if how == "list":
        for i, c in enumerate(CASES, 1):
            print(f"{i:>2}. {c.name}   {HERE}:{c.number(c.line)}   {c.line}\n    {c.why}\n    Write: {c.write}")
    elif how == "check":
        with Pool() as pool:
            found = pool.map(check, range(len(CASES)))
        for c, (n, differs, agrees, reads) in zip(CASES, found):
            print(f"{c.name:<14} {n:>6,} inputs  " + ("same results" if differs is None else f"DIFFERS: {differs}") + f"   second version: {reads or 'can be converted'}   named line alone: {agrees}")
        sys.exit(any(differs or reads or agrees == "CAN BE CONVERTED" for _, differs, agrees, reads in found))
    elif how == "one":
        c = next(c for c in CASES if c.name == rest[0])
        print(json.dumps(ask(getattr(c, rest[1]), int(rest[2]))))
    elif how == "today":
        today(*rest)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
