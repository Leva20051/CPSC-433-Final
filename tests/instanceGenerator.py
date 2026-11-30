# Generates random input files in the instructor's format, larger than the hand-made examples.
# Used to check that every individual the system builds or breeds is valid on instances with many
# courses, sections, shared tutorials, LEC 9 sections, 5XX courses, active learning and CPSC 351/851.

import random

LECTURE_TIMES = {
    "MO": ["8:00", "9:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00", "19:00", "20:00"],
    "TU": ["8:00", "9:30", "11:00", "12:30", "14:00", "15:30", "17:00", "18:30"],
}
TUTORIAL_TIMES = {
    "MO": LECTURE_TIMES["MO"],
    "TU": LECTURE_TIMES["MO"],
    "FR": ["8:00", "10:00", "12:00", "14:00", "16:00", "18:00"],
}

def generateInstanceText(seed: int, courseCount: int = 10, maxSections: int = 3, include351: bool = True) -> str:
    """Builds the text of a random input file. The same seed always gives the same file."""
    rng = random.Random(seed)
    lines = ["Name:", f"Generated{seed}", "", "Lecture slots:"]

    # Room counts grow with the number of courses, so that larger instances stay solvable
    scale = max(1, -(-courseCount // 12))
    lectureSlots, tutorialSlots = [], []
    for day, times in LECTURE_TIMES.items():
        for time in times:
            maxCap = rng.randint(2, 4) * scale
            lines.append(f"{day}, {time}, {maxCap}, {rng.randint(0, 1)}, {rng.randint(0, 2) * scale}")
            lectureSlots.append((day, time))
    lines += ["", "Tutorial slots:"]
    for day, times in TUTORIAL_TIMES.items():
        for time in times:
            maxCap = rng.randint(2, 5) * scale
            lines.append(f"{day}, {time}, {maxCap}, {rng.randint(0, 1)}, {rng.randint(0, 2) * scale}")
            tutorialSlots.append((day, time))

    # Courses, with CPSC 351 first so the CPSC 851 booking is triggered. Every 5XX lecture needs its own
    # non-overlapping lecture slot, so only two courses are 5XX
    codes = ["CPSC 351"] if include351 else []
    codes += [f"CPSC {rng.randint(500, 549)}", f"SENG {rng.randint(550, 599)}"]
    while len(codes) < courseCount:
        code = f"{rng.choice(['CPSC', 'SENG', 'DATA'])} {rng.randint(200, 499)}"
        if code not in codes and code not in ("CPSC 413", "CPSC 351"):
            codes.append(code)

    lectures, tutorials = [], []
    for code in codes:
        sectionCount = rng.randint(1, maxSections)
        sections = [f"{index + 1:02d}" for index in range(sectionCount)]
        if rng.random() < 0.2:
            sections[-1] = "90"
        for section in sections:
            lectures.append(f"{code} LEC {section}")
            for index in range(rng.randint(0, 2)):
                kind = rng.choice(["TUT", "LAB"])
                tutorials.append(f"{code} LEC {section} {kind} {section[0]}{index + 1}")
        if rng.random() < 0.3:
            tutorials.append(f"{code} TUT 0{rng.randint(5, 9)}")

    lines += ["", "Lectures:"] + [f"{name}, {'true' if rng.random() < 0.1 else 'false'}" for name in lectures]
    lines += ["", "Tutorials:"] + [f"{name}, {'true' if rng.random() < 0.1 else 'false'}" for name in tutorials]

    items = lectures + tutorials
    lines += ["", "Not compatible:"]
    for _ in range(courseCount):
        a, b = rng.sample(items, 2)
        lines.append(f"{a}, {b}")

    lines += ["", "Unwanted:"]
    for name in rng.sample(items, min(len(items), courseCount // 2)):
        day, time = rng.choice(lectureSlots if " TUT " not in name and " LAB " not in name else tutorialSlots)
        lines.append(f"{name}, {day}, {time}")

    lines += ["", "Preferences:"]
    for name in rng.sample(items, min(len(items), courseCount)):
        day, time = rng.choice(lectureSlots if " TUT " not in name and " LAB " not in name else tutorialSlots)
        lines.append(f"{day}, {time}, {name}, {rng.randint(1, 10)}")

    lines += ["", "Pair:"]
    for _ in range(courseCount // 3):
        a, b = rng.sample(lectures, 2)
        lines.append(f"{a}, {b}")

    lines += ["", "Partial assignments:"]
    daytimeLectures = [name for name in lectures if " LEC 9" not in name]
    if daytimeLectures:
        lines.append(f"{rng.choice(daytimeLectures)}, MO, 10:00")
    lines.append("")
    return "\n".join(lines)
