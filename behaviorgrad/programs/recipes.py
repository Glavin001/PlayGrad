"""A new recipe book every game. Each thing is made from the one before it, sometimes also from the one before that. There is just enough raw material,
so making too much of anything can lose the game long before the end. The books can be longer than any the student has seen."""
import behaviorgrad as bg

LONGEST = 6


class Book(bg.Game):
    length = bg.Count(2, LONGEST, start=(2, 4))
    wanted = bg.Count(1, 3, start=(1, 3))
    spare = bg.Count(0, 1, start=(0, 1))
    first = bg.Many(bg.Count(0, 2, start=(1, 2)), LONGEST)   # pieces of the thing before
    second = bg.Many(bg.Count(0, 2, start=(0, 2)), LONGEST)  # pieces of the one before that
    gives = bg.Many(bg.Count(0, 2, start=(1, 2)), LONGEST)
    have = bg.Many(bg.Count(), LONGEST + 1)                  # have[0] is raw material

    def setup(s):
        for row in (s.first, s.second, s.gives): row[s.length:] = [0] * (LONGEST - s.length)
        s.second[0] = 0
        want = [0] * s.length + [s.wanted] + [0]
        for i in reversed(range(s.length)):
            times = -(-want[i + 1] // s.gives[i])
            want[i] += times * s.first[i]
            want[i - 1] += times * s.second[i]
        s.have[0] = want[0] + s.spare

    @bg.action
    def make(s, thing: bg.Count(1, LONGEST)):
        i = thing - 1
        bg.need(s.length >= thing and s.have[i] >= s.first[i] and (i == 0 or s.have[i - 1] >= s.second[i]))
        s.have[i] -= s.first[i]
        if i: s.have[i - 1] -= s.second[i]
        s.have[thing] += s.gives[i]

    def goal(s): return any(s.length == n and s.have[n] >= s.wanted for n in range(2, LONGEST + 1))
