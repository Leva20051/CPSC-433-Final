"""
Hard constraint edge cases that testConstraints.py does not hit. Every instance is small enough to enumerate all
schedules, and the number of valid ones (worked out by hand, see each test) is compared with the reference checker.

Edge cases covered:
- Slot overlap at the boundaries of the two time grids: a lecture TU 17:00-18:30 against the tutorial TU 18:00, a
  lecture TU 18:30 against the same tutorial, FR 18:00-20:00 against MO and TU lectures, slots that only touch, and
  the overlap table of a full week of slots against the independent realOverlap (reflexive and symmetric)
- H6 evening sections: a LEC 91 lecture may not use TU 17:00 (it ends at 18:30 but starts before 18:00), its own
  tutorials must be evening, and a shared tutorial (no LEC in its name) is not restricted
- H8: 5XX is 500 to 599 only, partial assignments of two 5XX lectures to one slot leave no schedule, 5XX tutorials
  may share a slot
- H9: the booking only avoids slots that really overlap TU 18:00 (TU 18:30 does), both bookings need room in the TU
  18:00 slot, a booking listed explicitly is not added twice, a partial assignment of a booking elsewhere is invalid
- Active learning tutorials, an AL maximum above the slot maximum, and an item that is unwanted in every slot
"""

import itertools
import unittest

import testUtils
from testUtils import buildInputText, parseText
from instanceGenerator import LECTURE_TIMES, TUTORIAL_TIMES
from referenceChecker import allSchedules, realOverlap, referenceConstr, validSchedules
from parser import LECTURE, TUTORIAL, InputData, InputError, Item, parseTime
from constraints import buildAllowedSlots, checkConstr
from population import NoValidScheduleError, buildGenePools
from main import SearchSettings, runSearch

def prepared(data: InputData) -> InputData:
    buildAllowedSlots(data)
    return data

def build(**sections) -> InputData:
    return prepared(parseText(buildInputText(**sections)))

def validCount(data: InputData) -> int:
    """Number of valid schedules by brute force, after checking that Constr agrees with the reference on all."""
    count = 0
    for assign in allSchedules(data):
        expected = referenceConstr(assign, data)
        assert checkConstr(assign, data) == expected
        count += expected
    return count

def slotNames(slots) -> set:
    return {slot.name for slot in slots}

class TestSlotOverlapBoundaries(unittest.TestCase):

    def setUp(self):
        self.data = build(lectureSlots="MO, 18:00, 1, 0, 0\nTU, 17:00, 1, 0, 0\nTU, 18:30, 1, 0, 0\nMO, 11:00, 1, 0, 0\nMO, 12:00, 1, 0, 0",
                          tutorialSlots="TU, 18:00, 1, 0, 0\nTU, 19:00, 1, 0, 0\nFR, 10:00, 1, 0, 0\nFR, 18:00, 1, 0, 0\nMO, 18:00, 1, 0, 0")

    def overlap(self, lectureName, tutorialName) -> bool:
        lecture = next(s for s in self.data.lectureSlots if s.name == lectureName)
        tutorial = next(s for s in self.data.tutorialSlots if s.name == tutorialName)
        self.assertEqual(self.data.overlaps(lecture, tutorial), self.data.overlaps(tutorial, lecture))
        self.assertEqual(self.data.overlaps(lecture, tutorial), realOverlap(lecture, tutorial))
        return self.data.overlaps(lecture, tutorial)

    def testTuesdayGridAgainstTutorialGrid(self):
        self.assertTrue(self.overlap("TU 17:00", "TU 18:00"))     # 17:00-18:30 and 18:00-19:00
        self.assertTrue(self.overlap("TU 18:30", "TU 18:00"))     # 18:30-20:00 and 18:00-19:00
        self.assertFalse(self.overlap("TU 17:00", "TU 19:00"))    # 17:00-18:30 and 19:00-20:00
        self.assertTrue(self.overlap("TU 18:30", "TU 19:00"))

    def testFridayTutorialAgainstLinkedLectures(self):
        self.assertTrue(self.overlap("MO 18:00", "FR 18:00"))     # the lecture also meets on Friday 18:00-19:00
        self.assertFalse(self.overlap("TU 18:30", "FR 18:00"))    # Tuesday lectures never meet on Friday
        self.assertTrue(self.overlap("MO 11:00", "FR 10:00"))     # F 10:00-12:00 and F 11:00-12:00
        self.assertFalse(self.overlap("MO 12:00", "FR 10:00"))    # the slots only touch

    def testMondayTutorialAgainstTuesdayLecture(self):
        self.assertFalse(self.overlap("TU 18:30", "MO 18:00"))

    def testSlotOverlapsItself(self):
        for slot in self.data.slots:
            self.assertTrue(self.data.overlaps(slot, slot))

    def testFullWeekOfSlots(self):
        lectureRows = "\n".join(f"{day}, {time}, 1, 0, 0" for day, times in LECTURE_TIMES.items() for time in times)
        tutorialRows = "\n".join(f"{day}, {time}, 1, 0, 0" for day, times in TUTORIAL_TIMES.items() for time in times)
        data = parseText(buildInputText(lectureSlots=lectureRows, tutorialSlots=tutorialRows))
        self.assertEqual(len(data.slots), len(data.lectureSlots) + len(data.tutorialSlots))
        for a, b in itertools.product(data.slots, repeat=2):
            self.assertEqual(data.overlaps(a, b), realOverlap(a, b))
            self.assertEqual(data.overlaps(a, b), data.overlaps(b, a))

class TestEveningSections(unittest.TestCase):

    LECTURES = "MO, 17:00, 2, 0, 0\nMO, 18:00, 2, 0, 0\nTU, 17:00, 2, 0, 0\nTU, 18:30, 2, 0, 0"
    TUTORIALS = "MO, 17:00, 2, 0, 0\nMO, 18:00, 2, 0, 0\nTU, 18:00, 2, 0, 0\nFR, 16:00, 2, 0, 0\nFR, 18:00, 2, 0, 0"

    def setUp(self):
        self.data = build(lectureSlots=self.LECTURES, tutorialSlots=self.TUTORIALS,
                          lectures="CPSC 231 LEC 91, false",
                          tutorials="CPSC 231 LEC 91 TUT 91, false\nCPSC 231 TUT 95, false")

    def testAllowedSlots(self):
        data = self.data
        # TU 17:00 starts before 18:00, so it is not an evening slot although it ends at 18:30
        self.assertEqual(slotNames(data.allowed[data.getItem("CPSC 231 LEC 91")]), {"MO 18:00", "TU 18:30"})
        self.assertEqual(slotNames(data.allowed[data.getItem("CPSC 231 LEC 91 TUT 91")]), {"MO 18:00", "TU 18:00", "FR 18:00"})
        # A tutorial shared by all lectures has no lecture number, so the evening rule does not apply to it
        self.assertEqual(len(data.allowed[data.getItem("CPSC 231 TUT 95")]), 5)

    def testNumberOfValidSchedules(self):
        # LEC 91 in MO 18:00: TUT 91 only in TU 18:00 (MO 18:00 and FR 18:00 overlap it), TUT 95 in 3 slots
        # LEC 91 in TU 18:30: TUT 91 in MO 18:00 or FR 18:00 (TU 18:00 overlaps it), TUT 95 in 4 slots
        self.assertEqual(validCount(self.data), 1 * 3 + 2 * 4)

    def testSectionNumberOnlyMattersAtTheStart(self):
        # LEC 19 and LEC 09 do not start with 9 as a section number prefix... LEC 09 starts with 0, LEC 19 with 1
        data = build(lectureSlots="MO, 8:00, 2, 0, 0", lectures="CPSC 231 LEC 19, false\nCPSC 233 LEC 09, false")
        self.assertFalse(data.getItem("CPSC 231 LEC 19").isEveningSection())
        self.assertFalse(data.getItem("CPSC 233 LEC 09").isEveningSection())
        self.assertEqual(validCount(data), 1)

    def testEveningLectureWithoutEveningSlot(self):
        data = build(lectureSlots="MO, 17:00, 2, 0, 0\nTU, 17:00, 2, 0, 0", lectures="CPSC 231 LEC 91, false")
        self.assertEqual(validCount(data), 0)
        with self.assertRaises(NoValidScheduleError):
            buildGenePools(data, __import__("random").Random(1))

class TestFiveXX(unittest.TestCase):

    def testCourseNumberBoundaries(self):
        flags = {code: Item(f"{code} LEC 01", code, LECTURE).is5XX()
                 for code in ["CPSC 499", "CPSC 500", "CPSC 599", "CPSC 600", "CPSC 5XX", "CPSC 51"]}
        self.assertEqual(flags, {"CPSC 499": False, "CPSC 500": True, "CPSC 599": True, "CPSC 600": False,
                                 "CPSC 5XX": False, "CPSC 51": False})

    def testTwoPartialAssignmentsInOneSlotLeaveNothing(self):
        text = dict(lectureSlots="MO, 8:00, 2, 0, 0\nMO, 9:00, 2, 0, 0", lectures="CPSC 501 LEC 01, false\nSENG 511 LEC 01, false")
        self.assertEqual(validCount(build(partialAssignments="CPSC 501 LEC 01, MO, 8:00\nSENG 511 LEC 01, MO, 8:00", **text)), 0)
        self.assertEqual(validCount(build(partialAssignments="CPSC 501 LEC 01, MO, 8:00\nSENG 511 LEC 01, MO, 9:00", **text)), 1)

    def testNonFiveXXLecturesMayShare(self):
        text = dict(lectureSlots="MO, 8:00, 2, 0, 0", lectures="CPSC 401 LEC 01, false\nSENG 499 LEC 01, false\nCPSC 600 LEC 01, false")
        # Three lectures, one slot of capacity 2: none of them is 5XX, so only capacity limits them
        self.assertEqual(validCount(build(**text)), 0)
        text["lectureSlots"] = "MO, 8:00, 3, 0, 0"
        self.assertEqual(validCount(build(**text)), 1)

    def testFiveXXTutorialsMayShareASlot(self):
        data = build(lectureSlots="MO, 8:00, 1, 0, 0\nMO, 9:00, 1, 0, 0\nTU, 9:30, 1, 0, 0",
                     tutorialSlots="FR, 10:00, 2, 0, 0",
                     lectures="CPSC 501 LEC 01, false\nSENG 511 LEC 01, false",
                     tutorials="CPSC 501 LEC 01 TUT 01, false\nSENG 511 LEC 01 TUT 01, false")
        # The lectures take two different slots (3 * 2 orders), the tutorials both go to FR 10:00
        self.assertEqual(validCount(data), 3 * 2)

    def testSectionsOfOneFiveXXCourseAndAnotherFiveXXCourse(self):
        data = build(lectureSlots="MO, 8:00, 3, 0, 0\nMO, 9:00, 3, 0, 0\nTU, 9:30, 3, 0, 0",
                     lectures="CPSC 501 LEC 01, false\nCPSC 501 LEC 02, false\nSENG 511 LEC 01, false")
        self.assertEqual(validCount(data), 6)    # three lectures in three different slots

class TestSpecialBookingEdges(unittest.TestCase):

    BASE = dict(lectureSlots="MO, 8:00, 2, 0, 0\nTU, 15:30, 2, 0, 0\nTU, 18:30, 2, 0, 0",
                tutorialSlots="TU, 18:00, 2, 0, 0\nMO, 8:00, 2, 0, 0", lectures="CPSC 351 LEC 01, false")

    def testBookingOnlyAvoidsSlotsThatReallyOverlap(self):
        # TU 15:30-17:00 and MO 8:00 are fine, TU 18:30-20:00 overlaps the booking at TU 18:00-19:00
        self.assertEqual(validCount(build(**self.BASE)), 2)

    def testOnlyOverlappingLectureSlotLeavesNothing(self):
        text = dict(self.BASE, lectureSlots="TU, 18:30, 2, 0, 0")
        self.assertEqual(validCount(build(**text)), 0)

    def testBothBookingsNeedRoomInTheSameSlot(self):
        text = dict(self.BASE, lectures="CPSC 351 LEC 01, false\nCPSC 413 LEC 01, false")
        self.assertEqual(validCount(build(**dict(text, tutorialSlots="TU, 18:00, 1, 0, 0\nMO, 8:00, 2, 0, 0"))), 0)
        # With room for both, 351 and 413 each avoid TU 18:30: 2 * 2 schedules
        self.assertEqual(validCount(build(**text)), 2 * 2)

    def testBookingNeededOnlyForTheCourseInTheInput(self):
        data = build(**dict(self.BASE, lectures="CPSC 413 LEC 01, false"))
        self.assertTrue(data.hasCourse("CPSC 913"))
        self.assertFalse(data.hasCourse("CPSC 851"))

    def testExplicitBookingIsNotAddedTwice(self):
        data = build(**dict(self.BASE, tutorials="CPSC 851 TUT 01, false"))
        self.assertEqual(len([item for item in data.items if item.name == "CPSC 851 TUT 01"]), 1)
        self.assertEqual(data.partialAssignments[data.getItem("CPSC 851 TUT 01")].name, "TU 18:00")
        self.assertEqual(validCount(data), 2)

    def testExplicitBookingWithTheSamePartialAssignment(self):
        data = build(**dict(self.BASE, tutorials="CPSC 851 TUT 01, false", partialAssignments="CPSC 851 TUT 01, TU, 18:00"))
        self.assertEqual(validCount(data), 2)

    def testBookingPartiallyAssignedElsewhereIsInvalid(self):
        with self.assertRaises(InputError):
            parseText(buildInputText(**dict(self.BASE, tutorials="CPSC 851 TUT 01, false",
                                            partialAssignments="CPSC 851 TUT 01, MO, 8:00")))

    def testBookingTutorialOfTheBookedCourseWithLabs(self):
        # Labs and tutorials of CPSC 351 both avoid TU 18:00: the lab can use MO 8:00 only if the lecture does not
        data = build(**dict(self.BASE, tutorials="CPSC 351 LEC 01 LAB 01, false"))
        # The lab avoids TU 18:00, so it takes MO 8:00; the lecture then cannot use MO 8:00 and TU 18:30 overlaps the booking
        self.assertEqual(validCount(data), 1)
        schedules = validSchedules(data)
        for assign in schedules:
            self.assertNotEqual(assign[data.getItem("CPSC 351 LEC 01 LAB 01")].name, "TU 18:00")

class TestActiveLearningEdges(unittest.TestCase):

    def testActiveLearningTutorials(self):
        text = dict(lectureSlots="MO, 10:00, 2, 0, 0", tutorialSlots="MO, 8:00, 2, 0, 1\nTU, 10:00, 2, 0, 0",
                    lectures="CPSC 231 LEC 01, false\nSENG 300 LEC 01, false")
        # The AL tutorial is in MO 8:00 (the only slot with an AL room); the other one goes to either slot
        one = build(tutorials="CPSC 231 LEC 01 TUT 01, true\nSENG 300 LEC 01 TUT 01, false", **text)
        self.assertEqual(slotNames(one.allowed[one.getItem("CPSC 231 LEC 01 TUT 01")]), {"MO 8:00"})
        self.assertEqual(validCount(one), 2 * 1)
        # Two AL tutorials need two AL rooms
        two = build(tutorials="CPSC 231 LEC 01 TUT 01, true\nSENG 300 LEC 01 TUT 01, true", **text)
        self.assertEqual(validCount(two), 0)

    def testActiveLearningMaximumAboveSlotMaximum(self):
        # alMax 3 with maxCap 1: the slot still holds one lecture only
        data = build(lectureSlots="MO, 8:00, 1, 0, 3\nMO, 9:00, 1, 0, 0", lectures="CPSC 231 LEC 01, true\nSENG 300 LEC 01, true")
        self.assertEqual(validCount(data), 0)

    def testActiveLearningLabOfInactiveLecture(self):
        data = build(lectureSlots="MO, 8:00, 1, 0, 0", tutorialSlots="FR, 10:00, 1, 0, 1\nFR, 12:00, 1, 0, 0",
                     lectures="CPSC 231 LEC 01, false", tutorials="CPSC 231 LEC 01 LAB 01, true")
        self.assertEqual(validCount(data), 1)

class TestUnwantedEverywhere(unittest.TestCase):

    def testItemUnwantedInEverySlot(self):
        data = build(lectureSlots="MO, 8:00, 1, 0, 0\nMO, 9:00, 1, 0, 0", lectures="CPSC 231 LEC 01, false",
                     unwanted="CPSC 231 LEC 01, MO, 8:00\nCPSC 231 LEC 01, MO, 9:00")
        self.assertEqual(data.allowed[data.getItem("CPSC 231 LEC 01")], [])
        self.assertEqual(validCount(data), 0)
        with self.assertRaises(NoValidScheduleError):
            runSearch(data, SearchSettings(seed=1, timeLimit=2))

    def testUnwantedForOneTypeDoesNotAffectTheOther(self):
        # A lecture and a tutorial slot with the same day and time are different slots
        data = build(lectureSlots="MO, 8:00, 1, 0, 0\nMO, 9:00, 1, 0, 0", tutorialSlots="MO, 8:00, 1, 0, 0\nFR, 10:00, 1, 0, 0",
                     lectures="CPSC 231 LEC 01, false", tutorials="CPSC 231 LEC 01 TUT 01, false",
                     unwanted="CPSC 231 LEC 01, MO, 8:00")
        lecture, tutorial = data.getItem("CPSC 231 LEC 01"), data.getItem("CPSC 231 LEC 01 TUT 01")
        self.assertEqual(slotNames(data.allowed[lecture]), {"MO 9:00"})
        self.assertEqual(slotNames(data.allowed[tutorial]), {"MO 8:00", "FR 10:00"})

if __name__ == "__main__":
    unittest.main()
