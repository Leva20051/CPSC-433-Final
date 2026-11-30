"""
Unit tests for constraints.py: allowed(a), Constr_local (tested by building genes), Constr_global,
the per-course global check, and Constr as a whole.

Test data: shortExample.txt and proposalExample.txt from tests/data, plus small inputs built inline,
each aimed at one group of hard constraints. Every check is cross-validated against
referenceChecker.referenceConstr, an independent implementation written from the problem description.

Edge cases covered:
- allowed(a): partial assignment (H4), unwanted (H5), LEC 9 sections and their tutorials only in evening
  slots (H6), no lectures in TU 11:00 while tutorials still may use TU 11:00 (H7), active learning items
  only in slots with ALlecturemax / ALtutorialmax > 0, and the CPSC 851 booking fixed to TU 18:00
- Constr_local on full and partial genes: slot not allowed, a tutorial overlapping its own lecture across
  the two time grids, a shared tutorial that must avoid every lecture of its course, notcompatible inside a
  course, two sections of a 5XX course, and one course alone exceeding a slot's capacity or AL capacity
- The exact gene sets F_c of the proposal example (4, 3 and 2 genes) and of the instructor's sample
- Constr_global: capacity and AL capacity reached by two different courses, notcompatible across
  courses, lectures of different 5XX courses, CPSC 851 against CPSC 351 lectures and tutorials, and
  partial schedules (only placed items are checked)
- checkCourseGlobalConstraints gives the same answer as Constr_global for every course and every
  combination of genes, and ignores the course's own items in the other-courses schedule
- checkLocalPlacement / checkGlobalPlacement (one new item at a time) give the same answer as the full
  Constr_local / Constr_global checks for every slot, along random placement orders
- Constr equals the reference checker on every possible schedule of six small instances
- SlotUsage add, remove, copy and counts
"""

import itertools
import random
import unittest

import testUtils
from testUtils import buildInputText, loadInput, parseText
from referenceChecker import allSchedules, referenceConstr
from parser import LECTURE, TUTORIAL, InputData
from constraints import (SlotUsage, buildAllowedSlots, checkConstr, checkCourseGlobalConstraints, checkGlobalConstraints,
                         checkGlobalPlacement, checkLocalConstraints, checkLocalPlacement, computeAllowedSlots, courseGenes)

# Small inputs, each focused on one group of hard constraints
FIVE_XX_INPUT = buildInputText(
    lectureSlots="MO, 8:00, 3, 0, 0\nMO, 9:00, 3, 0, 0\nTU, 8:00, 3, 0, 0",
    lectures="CPSC 501 LEC 01, false\nCPSC 501 LEC 02, false\nSENG 511 LEC 01, false\nCPSC 231 LEC 01, false")

SPECIAL_BOOKING_INPUT = buildInputText(
    lectureSlots="MO, 8:00, 2, 0, 0\nTU, 17:00, 2, 0, 0",
    tutorialSlots="TU, 18:00, 3, 0, 0\nMO, 8:00, 2, 0, 0\nFR, 10:00, 2, 0, 0",
    lectures="CPSC 351 LEC 01, false\nCPSC 413 LEC 01, false",
    tutorials="CPSC 351 TUT 01, false")

EVENING_INPUT = buildInputText(
    lectureSlots="MO, 8:00, 2, 0, 1\nMO, 18:00, 2, 0, 0\nTU, 11:00, 2, 0, 2",
    tutorialSlots="MO, 18:00, 2, 0, 1\nMO, 19:00, 2, 0, 1\nTU, 11:00, 2, 0, 0",
    lectures="CPSC 231 LEC 90, false\nCPSC 233 LEC 01, true",
    tutorials="CPSC 231 LEC 90 TUT 01, true\nCPSC 233 LEC 01 TUT 01, false")

CAPACITY_INPUT = buildInputText(
    lectureSlots="MO, 8:00, 2, 0, 1\nMO, 9:00, 1, 0, 1",
    lectures="CPSC 231 LEC 01, true\nCPSC 233 LEC 01, true\nSENG 300 LEC 01, false")

SHARED_TUTORIAL_INPUT = buildInputText(
    lectureSlots="MO, 8:00, 2, 0, 0\nTU, 9:30, 2, 0, 0",
    tutorialSlots="MO, 8:00, 2, 0, 0\nTU, 10:00, 2, 0, 0\nFR, 10:00, 1, 0, 0",
    lectures="SENG 300 LEC 01, false\nSENG 300 LEC 02, false",
    tutorials="SENG 300 TUT 01, false\nSENG 300 TUT 02, false",
    notCompatible="SENG 300 TUT 01, SENG 300 TUT 02")

def prepared(data: InputData) -> InputData:
    buildAllowedSlots(data)
    return data

def slotNames(slots) -> set:
    return {(slot.slotType, slot.name) for slot in slots}

def validGenes(course, data):
    """F_c by brute force: every combination of allowed slots that passes Constr_local."""
    items = course.getAllItems()
    genes = []
    for combination in itertools.product(*[data.allowed[item] for item in items]):
        gene = dict(zip(items, combination))
        if checkLocalConstraints(course, gene, data):
            genes.append(gene)
    return genes

def geneNames(gene) -> set:
    return {(item.name, slot.name) for item, slot in gene.items()}

class TestSlotUsage(unittest.TestCase):

    def testCounts(self):
        data = prepared(loadInput("shortExample.txt"))
        lecture1, data201 = data.getItem("CPSC 231 LEC 01"), data.getItem("DATA 201 LEC 01")
        slot = data.getSlot(LECTURE, "MO", 540)
        usage = SlotUsage()
        usage.add(lecture1, slot)
        usage.add(data201, slot)
        self.assertEqual((usage.count(slot), usage.alCount(slot)), (2, 1))
        copy = usage.copy()
        usage.remove(lecture1, slot)
        self.assertEqual((usage.count(slot), usage.alCount(slot)), (1, 0))
        self.assertEqual((copy.count(slot), copy.alCount(slot)), (2, 1))
        self.assertEqual(usage.count(data.getSlot(LECTURE, "MO", 480)), 0)

    def testGeneCounts(self):
        data = prepared(loadInput("shortExample.txt"))
        gene = {data.getItem("DATA 201 LEC 01"): data.getSlot(LECTURE, "MO", 480),
                data.getItem("DATA 201 LEC 01 LAB 01"): data.getSlot(TUTORIAL, "FR", 600)}
        usage = SlotUsage.fromSchedule(gene)
        self.assertEqual(sum(usage.total.values()), 2)
        usage.removeGene(gene)
        self.assertEqual(sum(usage.total.values()), 0)

class TestAllowedSlots(unittest.TestCase):

    def testShortExample(self):
        data = prepared(loadInput("shortExample.txt"))
        expected = {
            "CPSC 231 LEC 01": {(LECTURE, "MO 9:00"), (LECTURE, "TU 9:30")},                  # AL, unwanted MO 8:00
            "CPSC 231 LEC 02": {(LECTURE, "MO 9:00"), (LECTURE, "TU 9:30")},                  # AL
            "DATA 201 LEC 01": {(LECTURE, "MO 8:00")},                                         # partassign
            "SENG 300 LEC 01": {(LECTURE, "MO 8:00"), (LECTURE, "MO 9:00"), (LECTURE, "TU 9:30")},
            "CPSC 231 LEC 01 TUT 01": {(TUTORIAL, "MO 8:00"), (TUTORIAL, "TU 10:00")},        # AL excludes FR
            "CPSC 231 LEC 02 TUT 02": {(TUTORIAL, "MO 8:00"), (TUTORIAL, "TU 10:00")},
            "DATA 201 LEC 01 LAB 01": {(TUTORIAL, "FR 10:00")},                                # partassign
            "SENG 300 TUT 01": {(TUTORIAL, "MO 8:00"), (TUTORIAL, "TU 10:00"), (TUTORIAL, "FR 10:00")},
        }
        for name, slots in expected.items():
            self.assertEqual(slotNames(data.allowed[data.getItem(name)]), slots, name)
            self.assertEqual(data.allowedSets[data.getItem(name)], set(data.allowed[data.getItem(name)]))

    def testEveningMeetingAndActiveLearning(self):
        data = prepared(parseText(EVENING_INPUT))
        self.assertEqual(slotNames(data.allowed[data.getItem("CPSC 231 LEC 90")]), {(LECTURE, "MO 18:00")})
        # AL lecture: MO 18:00 has no AL rooms and TU 11:00 is the department meeting
        self.assertEqual(slotNames(data.allowed[data.getItem("CPSC 233 LEC 01")]), {(LECTURE, "MO 8:00")})
        # Evening AL tutorial
        self.assertEqual(slotNames(data.allowed[data.getItem("CPSC 231 LEC 90 TUT 01")]),
                         {(TUTORIAL, "MO 18:00"), (TUTORIAL, "MO 19:00")})
        # Tutorials may use TU 11:00
        self.assertIn((TUTORIAL, "TU 11:00"), slotNames(data.allowed[data.getItem("CPSC 233 LEC 01 TUT 01")]))

    def testSpecialBookingAndUnwanted(self):
        data = prepared(loadInput("specialCases.txt"))
        self.assertEqual(slotNames(data.allowed[data.getItem("CPSC 851 TUT 01")]), {(TUTORIAL, "TU 18:00")})
        allowed231 = slotNames(data.allowed[data.getItem("CPSC 231 LEC 01")])
        self.assertNotIn((LECTURE, "MO 18:00"), allowed231)
        self.assertNotIn((LECTURE, "TU 11:00"), allowed231)

    def testUnwantedPartialAssignmentLeavesNoSlot(self):
        data = prepared(parseText(buildInputText(lectureSlots="MO, 8:00, 2, 0, 0", lectures="CPSC 231 LEC 01, false",
                                                 unwanted="CPSC 231 LEC 01, MO, 8:00",
                                                 partialAssignments="CPSC 231 LEC 01, MO, 8:00")))
        self.assertEqual(computeAllowedSlots(data.getItem("CPSC 231 LEC 01"), data), [])

class TestLocalConstraints(unittest.TestCase):
    """Constr_local, tested by building genes."""

    def testProposalGeneSets(self):
        data = prepared(loadInput("proposalExample.txt"))
        genes = validGenes(data.getCourse("CPSC 231"), data)
        self.assertEqual({frozenset(geneNames(gene)) for gene in genes}, {
            frozenset({("CPSC 231 LEC 01", "MO 8:00"), ("CPSC 231 LEC 01 TUT 01", "TU 9:00")}),   # g1
            frozenset({("CPSC 231 LEC 01", "MO 9:00"), ("CPSC 231 LEC 01 TUT 01", "MO 8:00")}),   # g2
            frozenset({("CPSC 231 LEC 01", "MO 9:00"), ("CPSC 231 LEC 01 TUT 01", "TU 9:00")}),   # g3
            frozenset({("CPSC 231 LEC 01", "TU 8:00"), ("CPSC 231 LEC 01 TUT 01", "MO 8:00")}),   # g4
        })
        self.assertEqual(len(validGenes(data.getCourse("CPSC 251"), data)), 3)
        self.assertEqual(len(validGenes(data.getCourse("SENG 300"), data)), 2)

    def testShortExampleGeneSets(self):
        data = prepared(loadInput("shortExample.txt"))
        genes231 = validGenes(data.getCourse("CPSC 231"), data)
        # Both AL lectures can not share MO 9:00 (one AL room), the tutorials can not share a slot
        # (notcompatible), and a lecture in TU 9:30 forces its tutorial out of TU 10:00
        self.assertEqual({frozenset(geneNames(gene)) for gene in genes231}, {
            frozenset({("CPSC 231 LEC 01", "MO 9:00"), ("CPSC 231 LEC 02", "TU 9:30"),
                       ("CPSC 231 LEC 01 TUT 01", "TU 10:00"), ("CPSC 231 LEC 02 TUT 02", "MO 8:00")}),
            frozenset({("CPSC 231 LEC 01", "TU 9:30"), ("CPSC 231 LEC 02", "MO 9:00"),
                       ("CPSC 231 LEC 01 TUT 01", "MO 8:00"), ("CPSC 231 LEC 02 TUT 02", "TU 10:00")}),
        })
        self.assertEqual(len(validGenes(data.getCourse("DATA 201"), data)), 1)
        self.assertEqual(len(validGenes(data.getCourse("SENG 300"), data)), 7)

    def testViolations(self):
        data = prepared(loadInput("proposalExample.txt"))
        course = data.getCourse("CPSC 231")
        lecture, tutorial = data.getItem("CPSC 231 LEC 01"), data.getItem("CPSC 231 LEC 01 TUT 01")
        lectureTU8, lectureMO8 = data.getSlot(LECTURE, "TU", 480), data.getSlot(LECTURE, "MO", 480)
        tutorialTU9, tutorialMO8 = data.getSlot(TUTORIAL, "TU", 540), data.getSlot(TUTORIAL, "MO", 480)
        # H2 across grids: lecture TU 8:00-9:30 and tutorial TU 9:00-10:00
        self.assertFalse(checkLocalConstraints(course, {lecture: lectureTU8, tutorial: tutorialTU9}, data))
        self.assertFalse(checkLocalConstraints(course, {lecture: lectureMO8, tutorial: tutorialMO8}, data))
        # Slot of the wrong type is never allowed
        self.assertFalse(checkLocalConstraints(course, {lecture: tutorialMO8}, data))
        # Unwanted slot
        seng = data.getCourse("SENG 300")
        self.assertFalse(checkLocalConstraints(seng, {data.getItem("SENG 300 LEC 01"): lectureMO8}, data))

    def testPartialGenes(self):
        data = prepared(loadInput("proposalExample.txt"))
        course = data.getCourse("CPSC 231")
        lecture = data.getItem("CPSC 231 LEC 01")
        self.assertTrue(checkLocalConstraints(course, {}, data))
        self.assertTrue(checkLocalConstraints(course, {lecture: data.getSlot(LECTURE, "TU", 480)}, data))

    def test5XXSections(self):
        data = prepared(parseText(FIVE_XX_INPUT))
        course = data.getCourse("CPSC 501")
        lecture1, lecture2 = data.getItem("CPSC 501 LEC 01"), data.getItem("CPSC 501 LEC 02")
        mo8, mo9 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "MO", 540)
        self.assertFalse(checkLocalConstraints(course, {lecture1: mo8, lecture2: mo8}, data))
        self.assertTrue(checkLocalConstraints(course, {lecture1: mo8, lecture2: mo9}, data))
        # Not a 5XX course: two sections may share a slot (only a soft penalty)
        data2 = prepared(parseText(buildInputText(lectureSlots="MO, 8:00, 2, 0, 0",
                                                  lectures="CPSC 231 LEC 01, false\nCPSC 231 LEC 02, false")))
        mo8 = data2.getSlot(LECTURE, "MO", 480)
        self.assertTrue(checkLocalConstraints(data2.getCourse("CPSC 231"), {data2.getItem("CPSC 231 LEC 01"): mo8,
                                                                            data2.getItem("CPSC 231 LEC 02"): mo8}, data2))

    def testCapacityWithinCourse(self):
        data = prepared(parseText(buildInputText(lectureSlots="MO, 8:00, 1, 0, 1\nMO, 9:00, 2, 0, 1",
                                                 lectures="CPSC 231 LEC 01, true\nCPSC 231 LEC 02, true")))
        course = data.getCourse("CPSC 231")
        lecture1, lecture2 = data.getItem("CPSC 231 LEC 01"), data.getItem("CPSC 231 LEC 02")
        mo8, mo9 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "MO", 540)
        self.assertFalse(checkLocalConstraints(course, {lecture1: mo8, lecture2: mo8}, data))   # lecturemax 1
        self.assertFalse(checkLocalConstraints(course, {lecture1: mo9, lecture2: mo9}, data))   # ALlecturemax 1
        self.assertTrue(checkLocalConstraints(course, {lecture1: mo8, lecture2: mo9}, data))

    def testSharedTutorialAvoidsAllLectures(self):
        data = prepared(parseText(SHARED_TUTORIAL_INPUT))
        course = data.getCourse("SENG 300")
        lecture1, lecture2 = data.getItem("SENG 300 LEC 01"), data.getItem("SENG 300 LEC 02")
        tutorial1, tutorial2 = data.getItem("SENG 300 TUT 01"), data.getItem("SENG 300 TUT 02")
        mo8, tu930 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "TU", 570)
        tMO8, tTU10, tFR10 = (data.getSlot(TUTORIAL, "MO", 480), data.getSlot(TUTORIAL, "TU", 600),
                              data.getSlot(TUTORIAL, "FR", 600))
        # TUT 01 overlaps LEC 02 (not LEC 01), which still breaks the rule for a shared tutorial
        self.assertFalse(checkLocalConstraints(course, {lecture1: mo8, lecture2: tu930, tutorial1: tTU10}, data))
        # notcompatible inside the course
        self.assertFalse(checkLocalConstraints(course, {tutorial1: tFR10, tutorial2: tFR10}, data))
        self.assertTrue(checkLocalConstraints(course, {lecture1: mo8, lecture2: mo8, tutorial1: tFR10}, data))

class TestGlobalConstraints(unittest.TestCase):

    def testCapacityAcrossCourses(self):
        data = prepared(parseText(CAPACITY_INPUT))
        a, b, c = data.getItem("CPSC 231 LEC 01"), data.getItem("CPSC 233 LEC 01"), data.getItem("SENG 300 LEC 01")
        mo8, mo9 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "MO", 540)
        self.assertFalse(checkGlobalConstraints({a: mo8, b: mo8}, data))          # two AL lectures, one AL room
        self.assertFalse(checkGlobalConstraints({a: mo9, c: mo9}, data))          # lecturemax 1
        self.assertTrue(checkGlobalConstraints({a: mo8, b: mo9, c: mo8}, data))
        self.assertTrue(checkGlobalConstraints({a: mo8}, data))                   # partial schedule

    def testNotCompatibleAcrossCourses(self):
        data = prepared(loadInput("shortExample.txt"))
        seng, lecture1 = data.getItem("SENG 300 LEC 01"), data.getItem("CPSC 231 LEC 01")
        sengTutorial = data.getItem("SENG 300 TUT 01")
        tu930 = data.getSlot(LECTURE, "TU", 570)
        self.assertFalse(checkGlobalConstraints({seng: tu930, lecture1: tu930}, data))
        # Lecture TU 9:30-11:00 overlaps tutorial TU 10:00-11:00
        self.assertFalse(checkGlobalConstraints({lecture1: tu930, sengTutorial: data.getSlot(TUTORIAL, "TU", 600)}, data))
        self.assertTrue(checkGlobalConstraints({lecture1: tu930, sengTutorial: data.getSlot(TUTORIAL, "FR", 600)}, data))

    def test5XXAcrossCourses(self):
        data = prepared(parseText(FIVE_XX_INPUT))
        cpsc501, seng511 = data.getItem("CPSC 501 LEC 01"), data.getItem("SENG 511 LEC 01")
        cpsc231 = data.getItem("CPSC 231 LEC 01")
        mo8 = data.getSlot(LECTURE, "MO", 480)
        self.assertFalse(checkGlobalConstraints({cpsc501: mo8, seng511: mo8}, data))
        self.assertTrue(checkGlobalConstraints({cpsc501: mo8, cpsc231: mo8}, data))

    def testSpecialBooking(self):
        data = prepared(parseText(SPECIAL_BOOKING_INPUT))
        booking = data.getItem("CPSC 851 TUT 01")
        lecture351, tutorial351 = data.getItem("CPSC 351 LEC 01"), data.getItem("CPSC 351 TUT 01")
        lecture413 = data.getItem("CPSC 413 LEC 01")
        tu18, tu17 = data.getSlot(TUTORIAL, "TU", 1080), data.getSlot(LECTURE, "TU", 1020)
        self.assertFalse(checkGlobalConstraints({booking: tu18, lecture351: tu17}, data))
        self.assertFalse(checkGlobalConstraints({booking: tu18, tutorial351: tu18}, data))
        # CPSC 851 only has to avoid CPSC 351, CPSC 413 is handled by CPSC 913
        self.assertTrue(checkGlobalConstraints({booking: tu18, lecture413: tu17}, data))
        self.assertFalse(checkGlobalConstraints({data.getItem("CPSC 913 TUT 01"): tu18, lecture413: tu17}, data))
        # A booking outside TU 18:00
        self.assertFalse(checkGlobalConstraints({booking: data.getSlot(TUTORIAL, "MO", 480)}, data))

class TestCourseGlobalConstraints(unittest.TestCase):
    """checkCourseGlobalConstraints must agree with Constr_global when the other courses are valid."""

    def assertAgreesWithGlobal(self, data: InputData):
        genesByCourse = [validGenes(course, data) for course in data.courses]
        checked = 0
        for combination in itertools.product(*genesByCourse):
            schedule = {}
            for gene in combination:
                schedule.update(gene)
            for index, course in enumerate(data.courses):
                others = {item: slot for item, slot in schedule.items() if item.courseCode != course.code}
                if not checkGlobalConstraints(others, data):
                    continue
                usage = SlotUsage.fromSchedule(others)
                self.assertEqual(checkCourseGlobalConstraints(course, combination[index], others, usage, data),
                                 checkGlobalConstraints(schedule, data), course.code)
                # The course's own (old) items in the schedule are ignored
                self.assertEqual(checkCourseGlobalConstraints(course, combination[index], schedule, usage, data),
                                 checkGlobalConstraints(schedule, data), course.code)
                checked += 1
        self.assertGreater(checked, 0)

    def testDirectCases(self):
        data = prepared(parseText(CAPACITY_INPUT))
        a, b = data.getItem("CPSC 231 LEC 01"), data.getItem("CPSC 233 LEC 01")
        mo8 = data.getSlot(LECTURE, "MO", 480)
        # Room left in MO 8:00, but its only AL room is taken by the other course
        others = {a: mo8}
        self.assertFalse(checkCourseGlobalConstraints(data.getCourse("CPSC 233"), {b: mo8}, others,
                                                      SlotUsage.fromSchedule(others), data))
        # Partial gene of a 5XX course with one lecture not placed yet
        data5 = prepared(parseText(FIVE_XX_INPUT))
        lecture2, seng511 = data5.getItem("CPSC 501 LEC 02"), data5.getItem("SENG 511 LEC 01")
        mo9 = data5.getSlot(LECTURE, "MO", 540)
        others = {seng511: mo9}
        self.assertFalse(checkCourseGlobalConstraints(data5.getCourse("CPSC 501"), {lecture2: mo9}, others,
                                                      SlotUsage.fromSchedule(others), data5))
        self.assertTrue(checkCourseGlobalConstraints(data5.getCourse("CPSC 501"), {}, others,
                                                     SlotUsage.fromSchedule(others), data5))

    def testProposalExample(self):
        self.assertAgreesWithGlobal(prepared(loadInput("proposalExample.txt")))

    def testShortExample(self):
        self.assertAgreesWithGlobal(prepared(loadInput("shortExample.txt")))

    def testFocusedInputs(self):
        for text in [FIVE_XX_INPUT, SPECIAL_BOOKING_INPUT, CAPACITY_INPUT, EVENING_INPUT]:
            self.assertAgreesWithGlobal(prepared(parseText(text)))

class TestPlacementChecks(unittest.TestCase):
    """checkLocalPlacement / checkGlobalPlacement must agree with the full checks, item by item."""

    INPUTS = [FIVE_XX_INPUT, SPECIAL_BOOKING_INPUT, CAPACITY_INPUT, EVENING_INPUT, SHARED_TUTORIAL_INPUT]

    def allData(self):
        return [prepared(loadInput("proposalExample.txt")), prepared(loadInput("shortExample.txt"))] + \
               [prepared(parseText(text)) for text in self.INPUTS]

    def testLocalPlacement(self):
        rng = random.Random(7)
        for data in self.allData():
            for course in data.courses:
                for _ in range(30):
                    items = course.getAllItems()
                    rng.shuffle(items)
                    gene, usage = {}, SlotUsage()
                    for item in items:
                        slotsOfType = data.lectureSlots if item.isLecture() else data.tutorialSlots
                        for slot in slotsOfType:
                            extended = dict(gene)
                            extended[item] = slot
                            self.assertEqual(checkLocalPlacement(course, gene, usage, item, slot, data),
                                             checkLocalConstraints(course, extended, data))
                        valid = [slot for slot in slotsOfType if checkLocalPlacement(course, gene, usage, item, slot, data)]
                        if not valid:
                            break
                        gene[item] = rng.choice(valid)
                        usage.add(item, gene[item])

    def testGlobalPlacement(self):
        # The global placement check leaves pairs inside one course to the local check, so both are
        # compared together against the full checks on the partial schedule
        rng = random.Random(8)
        for data in self.allData():
            for _ in range(60):
                items = list(data.items)
                rng.shuffle(items)
                schedule, usage = {}, SlotUsage()
                genes = {course.code: {} for course in data.courses}
                localUsage = {course.code: SlotUsage() for course in data.courses}
                for item in items:
                    course = data.getCourse(item.courseCode)
                    gene = genes[course.code]

                    def placementValid(slot):
                        return (checkLocalPlacement(course, gene, localUsage[course.code], item, slot, data)
                                and checkGlobalPlacement(course, item, slot, schedule, usage, data))

                    for slot in data.allowed[item]:
                        extended, extendedGene = dict(schedule), dict(gene)
                        extended[item] = extendedGene[item] = slot
                        self.assertEqual(placementValid(slot), checkGlobalConstraints(extended, data)
                                         and checkLocalConstraints(course, extendedGene, data))
                    valid = [slot for slot in data.allowed[item] if placementValid(slot)]
                    if not valid:
                        break
                    slot = rng.choice(valid)
                    schedule[item] = gene[item] = slot
                    usage.add(item, slot)
                    localUsage[course.code].add(item, slot)

class TestConstrAgainstReference(unittest.TestCase):
    """Constr (local and global together) equals the reference checker on every possible schedule."""

    def assertMatchesReference(self, data: InputData, expectedValid: int):
        valid = 0
        for assign in allSchedules(data):
            expected = referenceConstr(assign, data)
            self.assertEqual(checkConstr(assign, data), expected)
            valid += expected
        self.assertEqual(valid, expectedValid)

    def testProposalExample(self):
        # The five valid individuals I1 to I5 of the proposal
        self.assertMatchesReference(prepared(loadInput("proposalExample.txt")), 5)

    def testShortExample(self):
        self.assertMatchesReference(prepared(loadInput("shortExample.txt")), 2)

    def testFiveXX(self):
        # Three 5XX lectures in three non-overlapping slots (3! orders), CPSC 231 anywhere (3)
        self.assertMatchesReference(prepared(parseText(FIVE_XX_INPUT)), 18)

    def testSpecialBooking(self):
        # CPSC 351 LEC 01 must avoid TU 17:00 (overlaps TU 18:00), its tutorial must avoid MO 8:00 (its
        # lecture) and TU 18:00 (the booking), and CPSC 413 LEC 01 must avoid TU 17:00
        self.assertMatchesReference(prepared(parseText(SPECIAL_BOOKING_INPUT)), 1)

    def testEveningAndActiveLearning(self):
        # LEC 90 only in MO 18:00, its AL tutorial in MO 19:00 (MO 18:00 overlaps the lecture),
        # CPSC 233 LEC 01 only in MO 8:00, and its tutorial anywhere except MO 18:00 and MO 19:00 is fine
        self.assertMatchesReference(prepared(parseText(EVENING_INPUT)), 3)

    def testCapacity(self):
        # AL lectures 231 and 233 in different slots, SENG 300 in MO 8:00 (MO 9:00 already holds one lecture)
        self.assertMatchesReference(prepared(parseText(CAPACITY_INPUT)), 2)

    def testIncompleteScheduleIsInvalid(self):
        data = prepared(loadInput("proposalExample.txt"))
        self.assertFalse(checkConstr({}, data))

    def testCourseGenes(self):
        data = prepared(loadInput("shortExample.txt"))
        schedule = {data.getItem("DATA 201 LEC 01"): data.getSlot(LECTURE, "MO", 480)}
        genes = courseGenes(schedule, data)
        self.assertEqual(set(genes), {"CPSC 231", "DATA 201", "SENG 300"})
        self.assertEqual(len(genes["DATA 201"]), 1)
        self.assertEqual(genes["SENG 300"], {})

if __name__ == "__main__":
    unittest.main()
