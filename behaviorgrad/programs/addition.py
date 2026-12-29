"""Add two numbers one column at a time, writing a digit and what to carry. A student sees one column, never the whole sum."""
import behaviorgrad as bg

COLUMNS = 2


class Adder(bg.Game):
    a = b = bg.Many(bg.Count(0, 9, start=(0, 9)), COLUMNS)  # units first
    carry = bg.Flag()
    left = bg.Count(0, COLUMNS, start=COLUMNS)
    right = bg.Flag(start=True)

    @bg.action
    def write(s, digit: bg.Count(0, 9), carry: bg.Flag()):
        s.right = 10 * carry + digit == s.a[0] + s.b[0] + s.carry
        s.a, s.b, s.carry = s.a[1:] + [0], s.b[1:] + [0], carry
        s.left -= 1

    def see(s): return s.a[0], s.b[0], s.carry
    def goal(s): return s.left == 0 and s.right
    def lost(s): return not s.right
