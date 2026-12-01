# Generates tiny random inputs (at most 6 items and about 2500 possible schedules) in the instructor's format, so that
# the tests can brute force every schedule and compare the implementation with referenceChecker on all of them.
# Unlike instanceGenerator.py (large, solvable instances) these are small and often have no valid schedule at all.
# The same seed always gives the same text. Features mixed in at random: LEC 9 evening sections, 5XX courses,
# active learning, shared tutorials, CPSC 351 (adds the CPSC 851 booking), notcompatible, unwanted, preferences,
# pairs and one partial assignment.

import random

LECTURE_POOL = [("MO", "8:00"), ("MO", "9:00"), ("MO", "18:00"), ("TU", "9:30"), ("TU", "11:00"), ("TU", "17:00"),
                ("TU", "18:30")]
TUTORIAL_POOL = [("MO", "8:00"), ("MO", "9:00"), ("TU", "10:00"), ("TU", "18:00"), ("FR", "8:00"), ("FR", "10:00"),
                 ("FR", "18:00")]
COURSE_POOL = ["CPSC 231", "DATA 201", "SENG 300", "CPSC 501", "SENG 511"]

def slotRow(rng: random.Random, day: str, time: str) -> str:
    maxCap = rng.randint(1, 3)
    return f"{day}, {time}, {maxCap}, {rng.randint(0, maxCap)}, {rng.randint(0, min(1, maxCap))}"

def buildOnce(rng: random.Random, maxItems: int):
    """One attempt: returns (text, number of unconstrained schedules)."""
    lectureSlots = rng.sample(LECTURE_POOL, rng.randint(2, 4))
    tutorialSlots = rng.sample(TUTORIAL_POOL, rng.randint(2, 4))
    use351 = rng.random() < 0.25
    if use351 and ("TU", "18:00") not in tutorialSlots:
        tutorialSlots[0] = ("TU", "18:00")

    codes = rng.sample(COURSE_POOL, rng.randint(1, 3)) + (["CPSC 351"] if use351 else [])
    lectures, tutorials = [], []
    for code in codes:
        sections = rng.choice([["01"], ["01"], ["01", "02"], ["91"]])
        for section in sections:
            lectures.append((f"{code} LEC {section}", rng.random() < 0.15))
            if rng.random() < 0.5:
                tutorials.append((f"{code} LEC {section} TUT {section}", rng.random() < 0.15))
        if rng.random() < 0.2:
            tutorials.append((f"{code} TUT 05", False))

    itemCount = len(lectures) + len(tutorials) + (1 if use351 else 0)
    if itemCount > maxItems:
        return None, 0
    combinations = len(lectureSlots) ** len(lectures) * len(tutorialSlots) ** (len(tutorials) + (1 if use351 else 0))

    lectureNames = [name for name, _ in lectures]
    tutorialNames = [name for name, _ in tutorials]
    items = lectureNames + tutorialNames
    def slotsOf(name):
        return tutorialSlots if name in tutorialNames else lectureSlots

    lines = ["Name:", "Fuzz", "Lecture slots:"] + [slotRow(rng, *slot) for slot in lectureSlots]
    lines += ["Tutorial slots:"] + [slotRow(rng, *slot) for slot in tutorialSlots]
    lines += ["Lectures:"] + [f"{name}, {'true' if al else 'false'}" for name, al in lectures]
    lines += ["Tutorials:"] + [f"{name}, {'true' if al else 'false'}" for name, al in tutorials]

    lines.append("Not compatible:")
    for _ in range(rng.randint(0, 2)):
        if len(items) >= 2:
            a, b = rng.sample(items, 2)
            lines.append(f"{a}, {b}")
    lines.append("Unwanted:")
    for _ in range(rng.randint(0, 2)):
        name = rng.choice(items)
        day, time = rng.choice(slotsOf(name))
        lines.append(f"{name}, {day}, {time}")
    lines.append("Preferences:")
    for _ in range(rng.randint(0, 3)):
        name = rng.choice(items)
        day, time = rng.choice(slotsOf(name))
        lines.append(f"{day}, {time}, {name}, {rng.randint(1, 9)}")
    lines.append("Pair:")
    if rng.random() < 0.5 and len(lectureNames) >= 2:
        a, b = rng.sample(lectureNames, 2)
        lines.append(f"{a}, {b}")
    lines.append("Partial assignments:")
    if rng.random() < 0.4:
        name = rng.choice(items)
        day, time = rng.choice(slotsOf(name))
        lines.append(f"{name}, {day}, {time}")
    return "\n".join(lines) + "\n", combinations

def randomSmallInstance(seed: int, maxItems: int = 6, maxCombinations: int = 2500) -> str:
    """The text of a tiny random input file."""
    rng = random.Random(seed)
    while True:
        text, combinations = buildOnce(rng, maxItems)
        if text is not None and combinations <= maxCombinations:
            return text
