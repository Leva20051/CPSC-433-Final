# Implements single item validity checks (allowed(a) for items that satisfy constraints H4 - H7 and active learning)
# Implements local validation to check individual course consistency (Constraint H2, incompatibility, 5XX courses)
# Implements global validation to check cross-course constraints (Constraint H1, cross-course constraints of H3, 5XX courses, and constraint H9)

from typing import Dict, List

# Import classes from parser.py
from parser import Slot, Item, Course, InputData, Gene, Schedule, SPECIAL_BOOKINGS, SPECIAL_BOOKING_DAY, SPECIAL_BOOKING_TIME

# No lectures can be scheduled in TU 11:00 (H7)
MEETING_DAY = 'TU'
MEETING_TIME = 11 * 60

class SlotUsage:
    """
    Running counts of the items placed in each slot, and of those that need active learning.
    Lecture slots only ever hold lectures and tutorial slots only hold tutorials, so one count per slot
    covers lecturemax(s) and tutorialmax(s), and one active learning count covers ALlecturemax(s) and ALtutorialmax(s).
    """

    def __init__(self):
        self.total: Dict[Slot, int] = {}
        self.activeLearning: Dict[Slot, int] = {}

    @classmethod
    def fromSchedule(cls, schedule: Schedule) -> 'SlotUsage':
        usage = cls()
        usage.addGene(schedule)
        return usage

    def add(self, item: Item, slot: Slot):
        self.total[slot] = self.total.get(slot, 0) + 1
        if item.requiresActiveLearning():
            self.activeLearning[slot] = self.activeLearning.get(slot, 0) + 1

    def remove(self, item: Item, slot: Slot):
        self.total[slot] -= 1
        if item.requiresActiveLearning():
            self.activeLearning[slot] -= 1

    def addGene(self, gene: Gene):
        for item, slot in gene.items():
            self.add(item, slot)

    def removeGene(self, gene: Gene):
        for item, slot in gene.items():
            self.remove(item, slot)

    def count(self, slot: Slot) -> int:
        return self.total.get(slot, 0)

    def alCount(self, slot: Slot) -> int:
        return self.activeLearning.get(slot, 0)

    def copy(self) -> 'SlotUsage':
        usage = SlotUsage()
        usage.total = dict(self.total)
        usage.activeLearning = dict(self.activeLearning)
        return usage

def computeAllowedSlots(item: Item, inputData: InputData) -> List[Slot]:
    """
    allowed(a): the slots item a may ever be placed in. A slot s is allowed if:
    - s is a lecture slot for a lecture, and a tutorial slot for a tutorial
    - (H4) s = partassign(a), if a is partially assigned
    - (H5) not unwanted(a, s)
    - (H6) s is an evening slot, if a is a LEC 9 section or a tutorial of one
    - (H7) s is not TU 11:00, if a is a lecture
    - (AL) s has active learning rooms of its type, if a needs active learning
    """
    candidates = inputData.lectureSlots if item.isLecture() else inputData.tutorialSlots
    partialSlot = inputData.partialAssignments.get(item)
    allowedSlots = []
    for slot in candidates:
        # H4: Partial assignments
        if partialSlot is not None and slot is not partialSlot:
            continue
        # H5: Unwanted slots
        if (item, slot) in inputData.unwanted:
            continue
        # H6: Evening sections
        if item.isEveningSection() and not slot.isEvening():
            continue
        # H7: Department meeting on Tuesdays 11:00-12:30
        if item.isLecture() and slot.day == MEETING_DAY and slot.startTime == MEETING_TIME:
            continue
        # Active learning rooms
        if item.requiresActiveLearning() and slot.alMax <= 0:
            continue
        allowedSlots.append(slot)
    return allowedSlots

def buildAllowedSlots(inputData: InputData):
    """Computes allowed(a) once for every item, before the search starts."""
    for item in inputData.items:
        inputData.allowed[item] = computeAllowedSlots(item, inputData)
        inputData.allowedSets[item] = set(inputData.allowed[item])

def checkLocalConstraints(course: Course, gene: Gene, inputData: InputData) -> bool:
    """
    Checks Constr_local(c, g):
    - All items should be mapped to allowed slots that satisfy unary rules (including constraints H4-H7 and AL requirements)
    - (H1) Course-level item counts do not exceed slot capacities
    - (H2) Tutorial-lectures should not overlap
    - (H3) Internal incompatibilities within each course
    - (H8) 5XX course constraints
    The gene may be partial (some items of the course not placed yet); only the placed items are checked.
    """
    # Track slot usage within the local course for the H1 check
    usage = SlotUsage()

    for item, slot in gene.items():
        # Unary check
        if slot not in inputData.allowedSets[item]:
            return False
        usage.add(item, slot)

    # H1: The course alone cannot exceed capacity of any single slot
    for slot, count in usage.total.items():
        if count > slot.maxCap or usage.alCount(slot) > slot.alMax:
            return False

    # H2: Check for overlapping lecture-tutorial pairs within the same course
    for lecture, tutorials in course.lectureToTutorials.items():
        lectureSlot = gene.get(lecture)
        if lectureSlot is None:
            continue
        for tutorial in tutorials:
            tutorialSlot = gene.get(tutorial)
            if tutorialSlot is not None and inputData.overlaps(lectureSlot, tutorialSlot):
                return False

    # H3: notcompatible pairs where both items belong to the same course
    for item, slot in gene.items():
        for other in inputData.notCompatibleByItem.get(item, ()):
            otherSlot = gene.get(other)
            if otherSlot is not None and inputData.overlaps(slot, otherSlot):
                return False

    # H8: 5XX course lectures in the same course
    if course.is5XX():
        lectures = [lecture for lecture in course.getLectures() if lecture in gene]
        for i in range(len(lectures)):
            for j in range(i + 1, len(lectures)):
                if inputData.overlaps(gene[lectures[i]], gene[lectures[j]]):
                    return False
    return True

def checkGlobalConstraints(assignDict: Schedule, inputData: InputData) -> bool:
    """
    Checks Constr_global(assign):
    - (H1) Total lectures/tutorials per slot do not exceed room capacities throughout all courses
    - (H3) cross-course notcompatible(a, b) pairs don't overlap
    - (H8) Lectures of different 5XX lectures do not overlap
    - (H9) CPSC 851/913 constraints are satisfied only if 351/413 are present
    The schedule may be partial; only the placed items are checked.
    """

    # H1: Total slot capacities throughout all courses
    usage = SlotUsage.fromSchedule(assignDict)
    for slot, count in usage.total.items():
        if count > slot.maxCap or usage.alCount(slot) > slot.alMax:
            return False

    # H3: All notcompatible pairs
    for (a, b) in inputData.notCompatiblePairs:
        if a in assignDict and b in assignDict:
            if inputData.overlaps(assignDict[a], assignDict[b]):
                return False

    # H8: Every two different 5XX lectures
    fiveXXLectures = [lecture for lecture in inputData.fiveXXLectures if lecture in assignDict]
    for i in range(len(fiveXXLectures)):
        for j in range(i + 1, len(fiveXXLectures)):
            if inputData.overlaps(assignDict[fiveXXLectures[i]], assignDict[fiveXXLectures[j]]):
                return False

    # H9: CPSC 851/913 special rules
    # Check that required 851/913 tutorials are placed at TU 18:00, and don't clash with 351/413
    if not checkH9Constraints(assignDict, inputData):
        return False

    return True

def checkH9Constraints(assignDict: Schedule, inputData: InputData) -> bool:
    """Helper for H9: CPSC 351 -> 851, CPSC 413 -> 913"""
    for lectureCourse, bookingCourse in SPECIAL_BOOKINGS.items():
        booking = inputData.getTutorial(f"{bookingCourse} TUT 01")
        if booking is None or booking not in assignDict or not inputData.hasCourse(lectureCourse):
            continue
        bookingSlot = assignDict[booking]
        # Must be TU 18:00
        if bookingSlot.day != SPECIAL_BOOKING_DAY or bookingSlot.startTime != SPECIAL_BOOKING_TIME:
            return False
        # Cannot overlap with any lecture/tutorial of the course it is booked for
        for item, slot in assignDict.items():
            if item.courseCode == lectureCourse and inputData.overlaps(slot, bookingSlot):
                return False
    return True

def checkCourseGlobalConstraints(course: Course, gene: Gene, assignDict: Schedule, usage: SlotUsage, inputData: InputData) -> bool:
    """
    Checks the part of Constr_global between the gene of one course and the schedule of the other courses,
    so Constr_global can be kept true one course at a time (start population) or after one course changes (mutation).
    - assignDict: the schedule of the other courses (items of this course in it are ignored)
    - usage: the slot counts of the other courses only
    If assignDict satisfies Constr_global, the result equals Constr_global of assignDict with the gene added.
    The gene may be partial.
    """
    # H1: Slot capacities, counting the other courses and this gene together
    geneUsage = SlotUsage.fromSchedule(gene)
    for slot, count in geneUsage.total.items():
        if usage.count(slot) + count > slot.maxCap:
            return False
        if usage.alCount(slot) + geneUsage.alCount(slot) > slot.alMax:
            return False

    # H3: notcompatible pairs between this course and another course
    for item, slot in gene.items():
        for other in inputData.notCompatibleByItem.get(item, ()):
            if other.courseCode == course.code:
                continue
            otherSlot = assignDict.get(other)
            if otherSlot is not None and inputData.overlaps(slot, otherSlot):
                return False

    # H8: Lectures of this 5XX course against the lectures of the other 5XX courses
    if course.is5XX():
        for lecture in course.getLectures():
            lectureSlot = gene.get(lecture)
            if lectureSlot is None:
                continue
            for other in inputData.fiveXXLectures:
                if other.courseCode == course.code:
                    continue
                otherSlot = assignDict.get(other)
                if otherSlot is not None and inputData.overlaps(lectureSlot, otherSlot):
                    return False

    # H9: The booking course against the course it is booked for, in both directions
    for lectureCourse, bookingCourse in SPECIAL_BOOKINGS.items():
        booking = inputData.getTutorial(f"{bookingCourse} TUT 01")
        if booking is None or not inputData.hasCourse(lectureCourse):
            continue
        if course.code == bookingCourse and booking in gene:
            bookingSlot = gene[booking]
            if bookingSlot.day != SPECIAL_BOOKING_DAY or bookingSlot.startTime != SPECIAL_BOOKING_TIME:
                return False
            for item, slot in assignDict.items():
                if item.courseCode == lectureCourse and inputData.overlaps(slot, bookingSlot):
                    return False
        elif course.code == lectureCourse and booking in assignDict:
            for item, slot in gene.items():
                if inputData.overlaps(slot, assignDict[booking]):
                    return False
    return True

def checkLocalPlacement(course: Course, gene: Gene, usage: SlotUsage, item: Item, slot: Slot, inputData: InputData) -> bool:
    """
    Checks Constr_local for gene + {item -> slot}, given that gene (without item) already satisfies Constr_local
    and usage holds its slot counts. Only the constraints involving the new item are checked, so building a gene
    item by item gives the same result as checkLocalConstraints on the full gene, at a fraction of the cost.
    """
    # Unary check
    if slot not in inputData.allowedSets[item]:
        return False

    # H1: The course alone cannot exceed capacity of the slot
    if usage.count(slot) + 1 > slot.maxCap:
        return False
    if item.requiresActiveLearning() and usage.alCount(slot) + 1 > slot.alMax:
        return False

    # H2: The new item against its lectures, resp. tutorials
    related = course.lectureToTutorials.get(item, ()) if item.isLecture() else course.tutorialToLectures.get(item, ())
    for other in related:
        otherSlot = gene.get(other)
        if otherSlot is not None and inputData.overlaps(slot, otherSlot):
            return False

    # H3: notcompatible pairs inside the course
    for other in inputData.notCompatibleByItem.get(item, ()):
        otherSlot = gene.get(other)
        if otherSlot is not None and inputData.overlaps(slot, otherSlot):
            return False

    # H8: The other lectures of a 5XX course
    if item.isLecture() and course.is5XX():
        for other in course.getLectures():
            otherSlot = gene.get(other)
            if other != item and otherSlot is not None and inputData.overlaps(slot, otherSlot):
                return False
    return True

def checkGlobalPlacement(course: Course, item: Item, slot: Slot, assignDict: Schedule, usage: SlotUsage, inputData: InputData) -> bool:
    """
    Checks the part of Constr_global between item -> slot and the other courses, given that the schedule of the
    other courses with the items of this course placed so far already satisfies Constr_global.
    - assignDict: the schedule of the other courses (items of this course in it are ignored)
    - usage: slot counts of the other courses plus the items of this course placed so far
    """
    # H1: Slot capacities across all courses
    if usage.count(slot) + 1 > slot.maxCap:
        return False
    if item.requiresActiveLearning() and usage.alCount(slot) + 1 > slot.alMax:
        return False

    # H3: notcompatible pairs with other courses
    for other in inputData.notCompatibleByItem.get(item, ()):
        if other.courseCode == course.code:
            continue
        otherSlot = assignDict.get(other)
        if otherSlot is not None and inputData.overlaps(slot, otherSlot):
            return False

    # H8: Lectures of different 5XX courses
    if item.isLecture() and course.is5XX():
        for other in inputData.fiveXXLectures:
            if other.courseCode == course.code:
                continue
            otherSlot = assignDict.get(other)
            if otherSlot is not None and inputData.overlaps(slot, otherSlot):
                return False

    # H9: The booking course against the course it is booked for, in both directions
    for lectureCourse, bookingCourse in SPECIAL_BOOKINGS.items():
        booking = inputData.getTutorial(f"{bookingCourse} TUT 01")
        bookedCourse = inputData.getCourse(lectureCourse)
        if booking is None or bookedCourse is None:
            continue
        if item == booking:
            if slot.day != SPECIAL_BOOKING_DAY or slot.startTime != SPECIAL_BOOKING_TIME:
                return False
            for other in bookedCourse.getAllItems():
                otherSlot = assignDict.get(other)
                if otherSlot is not None and inputData.overlaps(slot, otherSlot):
                    return False
        elif course.code == lectureCourse and booking in assignDict:
            if inputData.overlaps(slot, assignDict[booking]):
                return False
    return True

def courseGenes(assignDict: Schedule, inputData: InputData) -> Dict[str, Gene]:
    """Splits a schedule into one gene per course."""
    genes = {course.code: {} for course in inputData.courses}
    for item, slot in assignDict.items():
        genes[item.courseCode][item] = slot
    return genes

def checkConstr(assignDict: Schedule, inputData: InputData) -> bool:
    """
    Constr(assign): true if and only if assign places every item, Constr_local holds for every course's part
    of assign, and Constr_global(assign) holds.
    """
    if any(item not in assignDict for item in inputData.items):
        return False
    genes = courseGenes(assignDict, inputData)
    for course in inputData.courses:
        if not checkLocalConstraints(course, genes[course.code], inputData):
            return False
    return checkGlobalConstraints(assignDict, inputData)
