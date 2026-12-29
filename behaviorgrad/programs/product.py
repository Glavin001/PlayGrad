"""Multiplication. The gradient of a * b is b for a and a for b: every run of the program tells the other number."""
import behaviorgrad as bg


@bg.rule
def product(a: bg.Real(-9, 9), b: bg.Real(-9, 9)): return a * b
