# Calculates Eval(assign) = Eval_minfilled + Eval_pref + Eval_pair + Eval_secdiff
# Tracks updates to slot counts and penalty scores

from typing import TYPE_CHECKING, List, Optional, Set, Tuple

from parser import Course, InputData, Item, Slot, Gene, Schedule
from constraints import SlotUsage

# Individual is only needed for type hints (population.py imports this module)
if TYPE_CHECKING:
    from population import Individual

# Positions of the four parts in an Eval parts list
MIN_FILLED, PREF, PAIR, SEC_DIFF = 0, 1, 2, 3

def slotMinFilledPenalty(slot: Slot, count: int, inputData: InputData) -> int:
    """Penalty of one slot holding count items: one pen_lecturemin (resp. pen_tutorialmin) per missing item."""
    penalty = inputData.penaltyLectureMin if slot.isLectureSlot() else inputData.penaltyTutorialMin
    return penalty * max(0, slot.minCap - count)

def evalMinFilled(usage: SlotUsage, inputData: InputData) -> int:
    """
    Eval_minfilled: for every slot, pen_lecturemin (resp. pen_tutorialmin) for each lecture (resp. tutorial)
    the slot is short of lecturemin(s) (resp. tutorialmin(s)). Slots with no items count too.
    """
    return sum(slotMinFilledPenalty(slot, usage.count(slot), inputData) for slot in inputData.slots)

def preferencePenalty(item: Item, slot: Slot, inputData: InputData) -> int:
    """prefpen(a, s): the preference values of item a for every slot other than s."""
    preferences = inputData.preferencesByItem.get(item)
    if not preferences:
        return 0
    return sum(value for preferredSlot, value in preferences.items() if preferredSlot is not slot)

def evalPref(assignDict: Schedule, inputData: InputData) -> int:
    """Eval_pref: the preference value of every preference(a, s) with assign(a) != s."""
    return sum(preferencePenalty(item, slot, inputData) for item, slot in assignDict.items())

def sameSlot(slot1: Slot, slot2: Slot) -> bool:
    """
    pair(a, b) is satisfied when assign(a) = assign(b). Lecture and tutorial slots are different slots,
    so a lecture and a tutorial are never in the same slot, even at the same day and time.
    """
    return slot1 is slot2

def isNotPaired(a: Item, b: Item, assignDict: Schedule) -> bool:
    return not sameSlot(assignDict[a], assignDict[b])

def evalPair(assignDict: Schedule, inputData: InputData) -> int:
    """Eval_pair: pen_notpaired for every pair(a, b) with assign(a) != assign(b), counted once per pair."""
    return inputData.penaltyNotPaired * sum(1 for a, b in inputData.pairs if isNotPaired(a, b, assignDict))

def courseSecDiff(course: Course, assignDict: Schedule, inputData: InputData) -> int:
    """pen_section for every two different lecture sections of the course placed in the same slot."""
    lecturesPerSlot = {}
    for lecture in course.getLectures():
        slot = assignDict[lecture]
        lecturesPerSlot[slot] = lecturesPerSlot.get(slot, 0) + 1
    # n sections in one slot form n * (n - 1) / 2 pairs
    pairs = sum(count * (count - 1) // 2 for count in lecturesPerSlot.values())
    return inputData.penaltySection * pairs

def evalSecDiff(assignDict: Schedule, inputData: InputData) -> int:
    """Eval_secdiff: pen_section for every two lecture sections of the same course in the same slot."""
    return sum(courseSecDiff(course, assignDict, inputData) for course in inputData.courses)

def weightedEval(parts: List[int], inputData: InputData) -> int:
    """Eval = Eval_minfilled * w_minfilled + Eval_pref * w_pref + Eval_pair * w_pair + Eval_secdiff * w_secdiff."""
    return (parts[MIN_FILLED] * inputData.weightMinFilled + parts[PREF] * inputData.weightPref
            + parts[PAIR] * inputData.weightPair + parts[SEC_DIFF] * inputData.weightSecDiff)

def evaluateParts(assignDict: Schedule, inputData: InputData, usage: Optional[SlotUsage] = None) -> List[int]:
    """The four unweighted Eval parts of a complete schedule."""
    if usage is None:
        usage = SlotUsage.fromSchedule(assignDict)
    return [evalMinFilled(usage, inputData), evalPref(assignDict, inputData),
            evalPair(assignDict, inputData), evalSecDiff(assignDict, inputData)]

def evaluateSchedule(assignDict: Schedule, inputData: InputData) -> int:
    """Eval(assign) of a complete schedule."""
    return weightedEval(evaluateParts(assignDict, inputData), inputData)

def evaluateIndividual(individual: 'Individual', inputData: InputData) -> int:
    """Computes Eval(I) once, stores it (and its parts) with the individual, and returns it."""
    individual.evalParts = evaluateParts(individual.fullSchedule, inputData, individual.usage)
    individual.evalScore = weightedEval(individual.evalParts, inputData)
    return individual.evalScore

def pairsOfCourse(course: Course, inputData: InputData) -> Set[Tuple[Item, Item]]:
    """All pair(a, b) statements with a or b in the course."""
    pairs = set()
    for item in course.getAllItems():
        for other in inputData.pairsByItem.get(item, ()):
            pairs.add((item, other) if item.name < other.name else (other, item))
    return pairs

def coursePenalty(individual: 'Individual', course: Course, inputData: InputData) -> int:
    """
    The weighted part of Eval(I) caused by one course: the preference penalties of its items, the pairs
    involving its items that are not paired, and its own section penalty. Eval_minfilled belongs to slots,
    not courses, so it is left out. An individual never changes, so the value is stored with it.
    """
    if course.code in individual.coursePenaltyCache:
        return individual.coursePenaltyCache[course.code]
    schedule = individual.fullSchedule
    pref = sum(preferencePenalty(item, schedule[item], inputData) for item in course.getAllItems())
    notPaired = sum(1 for a, b in pairsOfCourse(course, inputData) if isNotPaired(a, b, schedule))
    secDiff = courseSecDiff(course, schedule, inputData)
    penalty = (inputData.weightPref * pref + inputData.weightPair * inputData.penaltyNotPaired * notPaired
               + inputData.weightSecDiff * secDiff)
    individual.coursePenaltyCache[course.code] = penalty
    return penalty

def evaluateMutation(parent: 'Individual', child: 'Individual', course: Course, inputData: InputData) -> int:
    """
    Computes Eval of a child that differs from its parent only in the gene of one course. A mutation changes
    one course, so only the terms involving that course are recomputed:
    - Eval_minfilled for the slots the course left or moved into
    - Eval_pref for the items of the course
    - Eval_pair for the pairs involving an item of the course
    - Eval_secdiff for the course itself
    Stores the result with the child and returns it.
    """
    oldGene, newGene = parent.getGene(course), child.getGene(course)
    parts = list(parent.evalParts)

    for slot in set(oldGene.values()) | set(newGene.values()):
        parts[MIN_FILLED] += (slotMinFilledPenalty(slot, child.usage.count(slot), inputData)
                              - slotMinFilledPenalty(slot, parent.usage.count(slot), inputData))

    for item in course.getAllItems():
        parts[PREF] += preferencePenalty(item, newGene[item], inputData) - preferencePenalty(item, oldGene[item], inputData)

    for a, b in pairsOfCourse(course, inputData):
        parts[PAIR] += inputData.penaltyNotPaired * (isNotPaired(a, b, child.fullSchedule)
                                                     - isNotPaired(a, b, parent.fullSchedule))

    parts[SEC_DIFF] += (courseSecDiff(course, child.fullSchedule, inputData)
                        - courseSecDiff(course, parent.fullSchedule, inputData))

    child.evalParts = parts
    child.evalScore = weightedEval(parts, inputData)
    return child.evalScore
