# Independent reference implementation of Constr and Eval, written directly from the problem description
# without the local/global split, genes or precomputed tables used by the implementation.
# The tests compare the implementation against it, and use it to brute force the optimum of small instances.

import itertools
from typing import Dict, Iterator, List, Optional

import testUtils
from parser import InputData, Item, Slot, Schedule

def realOverlap(slot1: Slot, slot2: Slot) -> bool:
    """Two slots overlap if they meet on a common day at intersecting times."""
    for day in slot1.days:
        if day in slot2.days and slot1.startTime < slot2.endTime and slot2.startTime < slot1.endTime:
            return True
    return False

def lecturesOfTutorial(tutorial: Item, data: InputData) -> List[Item]:
    """The lectures a tutorial must avoid: the one named in it, or every lecture of its course."""
    tokens = tutorial.name.split()
    course = " ".join(tokens[:2])
    if tokens[2] == "LEC":
        lectureName = " ".join(tokens[:4])
        return [lecture for lecture in data.lectures if lecture.name == lectureName]
    return [lecture for lecture in data.lectures if " ".join(lecture.name.split()[:2]) == course]

def courseOf(item: Item) -> str:
    return " ".join(item.name.split()[:2])

def is5XXName(item: Item) -> bool:
    number = item.name.split()[1]
    return number.isdigit() and 500 <= int(number) <= 599

def referenceConstr(assign: Schedule, data: InputData) -> bool:
    """Constr(assign) checked rule by rule from the problem description."""
    # Every item is placed in a slot of its own type
    for item in data.items:
        slot = assign.get(item)
        if slot is None or slot.slotType != item.itemType:
            return False

    # lecturemax, tutorialmax, ALlecturemax, ALtutorialmax
    for slot in data.slots:
        placed = [item for item in data.items if assign[item] is slot]
        if len(placed) > slot.maxCap:
            return False
        if len([item for item in placed if item.isAL]) > slot.alMax:
            return False

    for item in data.items:
        slot = assign[item]
        # activelearning(a) needs a slot with active learning rooms
        if item.isAL and slot.alMax <= 0:
            return False
        # partassign
        if item in data.partialAssignments and data.partialAssignments[item] is not slot:
            return False
        # unwanted
        if (item, slot) in data.unwanted:
            return False
        # LEC 9 sections and their tutorials in evening slots (18:00 or later)
        tokens = item.name.split()
        if tokens[2] == "LEC" and tokens[3].startswith("9") and slot.startTime < 18 * 60:
            return False
        # No lectures on TU 11:00
        if item.isLecture() and slot.day == "TU" and slot.startTime == 11 * 60:
            return False

    # A tutorial never overlaps its lecture(s)
    for tutorial in data.tutorials:
        for lecture in lecturesOfTutorial(tutorial, data):
            if realOverlap(assign[tutorial], assign[lecture]):
                return False

    # notcompatible
    for a, b in data.notCompatiblePairs:
        if realOverlap(assign[a], assign[b]):
            return False

    # All 5XX lectures in non-overlapping slots
    fiveXX = [lecture for lecture in data.lectures if is5XXName(lecture)]
    for a, b in itertools.combinations(fiveXX, 2):
        if realOverlap(assign[a], assign[b]):
            return False

    # CPSC 851 / 913 at TU 18:00, not overlapping any item of CPSC 351 / 413
    for lectureCourse, bookingName in [("CPSC 351", "CPSC 851 TUT 01"), ("CPSC 413", "CPSC 913 TUT 01")]:
        if not any(courseOf(lecture) == lectureCourse for lecture in data.lectures):
            continue
        booking = next(item for item in data.items if item.name == bookingName)
        if (assign[booking].day, assign[booking].startTime) != ("TU", 18 * 60):
            return False
        for item in data.items:
            if courseOf(item) == lectureCourse and realOverlap(assign[item], assign[booking]):
                return False
    return True

def referenceEval(assign: Schedule, data: InputData) -> int:
    """Eval(assign) computed term by term from the problem and input descriptions."""
    minFilled = 0
    for slot in data.slots:
        placed = len([item for item in data.items if assign[item] is slot])
        penalty = data.penaltyLectureMin if slot.isLectureSlot() else data.penaltyTutorialMin
        minFilled += max(0, slot.minCap - placed) * penalty

    pref = sum(value for (item, slot), value in data.preferences.items() if assign[item] is not slot)

    pair = sum(data.penaltyNotPaired for a, b in data.pairs if assign[a] is not assign[b])

    secDiff = 0
    for a, b in itertools.combinations(data.lectures, 2):
        if courseOf(a) == courseOf(b) and assign[a] is assign[b]:
            secDiff += data.penaltySection

    return (minFilled * data.weightMinFilled + pref * data.weightPref
            + pair * data.weightPair + secDiff * data.weightSecDiff)

def allSchedules(data: InputData) -> Iterator[Schedule]:
    """Every assignment of each item to any slot of its type (no constraints applied)."""
    choices = [data.lectureSlots if item.isLecture() else data.tutorialSlots for item in data.items]
    for combination in itertools.product(*choices):
        yield dict(zip(data.items, combination))

def validSchedules(data: InputData) -> List[Schedule]:
    """All schedules satisfying referenceConstr, by brute force. Only for small instances."""
    return [assign for assign in allSchedules(data) if referenceConstr(assign, data)]

def bruteForceOptimum(data: InputData) -> Optional[int]:
    """The lowest Eval of any valid schedule, or None if there is none."""
    evals = [referenceEval(assign, data) for assign in validSchedules(data)]
    return min(evals) if evals else None

def scheduleKey(assign: Schedule) -> frozenset:
    """Comparable form of a schedule: (item name, slot type, slot name) for every item."""
    return frozenset((item.name, slot.slotType, slot.name) for item, slot in assign.items())
