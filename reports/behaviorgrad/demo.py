"""A first look for someone new: one program, what the framework writes down about it, and what a student learns from 50 runs. About a minute on a laptop CPU.

    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/demo.py

One training each with seed 0. The studies with ten trainings are in docs/research. Start with docs/overview.md
"""
import inspect
import time

import numpy as np

import behaviorgrad as bg
from behaviorgrad import steps
from behaviorgrad.calculation import compiled
from behaviorgrad.programs.natural import matrices

import longer  # the script of the study on longer inputs, next to this one


def title(text): print(f"\n=== {text}\n", flush=True)


def main():
    title("1. A program in ordinary Python: the cheapest order to multiply n matrices")
    print(inspect.getsource(matrices))
    f = matrices(3)
    size = np.random.default_rng(0).uniform(1, 5, 4).round(1)

    title("2. One run with 3 matrices. Every option of every step, the numbers it read, and the slope for each of them in brackets")
    print(bg.gradient(f, size=size.tolist()))

    title("3. Two students practise on the same 50 runs with 4 matrices. Error on new inputs, 0 is perfect, a constant answer gets about 0.8")
    f = matrices(4)
    lessons = compiled(f).draw(np.random.default_rng(0), 50)
    print(f"{'':24}{'4 matrices':>12}{'20 matrices':>13}{'seconds':>9}")
    for name, shown in ("with the gradient", steps.SHOW), ("without the gradient", steps.SHOW[:3]):
        start = time.time()
        student = steps.teach(f, lessons, 0, show=shown)
        errors = [off / spread for off, spread in (student.error(), student.error(matrices(20), tests=200))]
        print(f"{name:24}{errors[0]:12.4f}{errors[1]:13.4f}{time.time() - start:9.0f}", flush=True)

    title("4. Written addition: practised on 50 sums of 5-digit numbers. Share of 200 new problems with every digit right")
    for digits, right in longer.ours(0, "with the gradient", (10, 100)).items():
        print(f"{digits:4} digits: {right:.1%}")


if __name__ == "__main__":
    main()
