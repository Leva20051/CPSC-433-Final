"""
Unit tests for parser.py.

Test data (tests/data):
- shortExample.txt: the instructor's sample input (input.txt), no blank lines between sections
- handoutExample.txt: the same instance as printed in the input handout, with blank lines, a different
  order of the Not compatible rows, and three preference rows that must be ignored
- specialCases.txt: an input built to hit the UofC-specific and malformed-but-valid cases below

Edge cases covered:
- Extra or missing spaces around commas, extra spaces inside identifiers, 08:00 written for 8:00, TRUE in capitals
- Blank lines between sections and no blank lines at all; empty sections (no pairs, no partial assignments)
- Lecture and tutorial slots with the same day and time are different slots
- Linked days: lecture MO = Mon/Wed/Fri for 1 hour, lecture TU = Tue/Thu for 1.5 hours,
  tutorial MO/TU = 1 hour on the linked days, tutorial FR = Friday only for 2 hours
- overlaps across the two time grids (lecture TU 8:00 and tutorial TU 9:00, lecture MO 9:00 and
  tutorial FR 8:00), slots that only touch (9:00-10:00 and 10:00-12:00) do not overlap
- Tutorials linked to their own lecture, tutorials shared by all lectures of a course (no LEC in the name),
  LAB treated like TUT, and a tutorial naming a lecture that is not listed (warning)
- LEC 9 evening sections and their tutorials, 5XX courses, course codes in different programs
- CPSC 351 / 413 present: CPSC 851 / 913 TUT 01 added and partially assigned to TU 18:00
- Not compatible and Pair rows stored once even when listed twice in both orders
- Rows naming unknown items, the same item twice, or an invalid slot are ignored with a warning
- Duplicate slot, lecture and preference rows (warning, first slot / first item / last preference kept)
- Invalid input that must terminate: wrong field count, unknown day, lecture slot on FR, invalid time,
  non-integer limits, invalid alrequired, invalid identifiers, rows before the first header,
  partial assignment to the wrong slot type or for an unknown item, conflicting partial assignments,
  and CPSC 351 without a TU 18:00 tutorial slot
"""

import unittest

import testUtils
from testUtils import buildInputText, loadInput, parseText
from parser import (LECTURE, TUTORIAL, InputError, Slot, formatTime, normalizeIdentifier, parseIdentifier,
                    parseTime, slotsOverlap)

def names(items) -> set:
    return {item.name for item in items}

def pairNames(pairs) -> set:
    return {(a.name, b.name) for a, b in pairs}

class TestHelpers(unittest.TestCase):
    """Small parsing helpers used for every section."""

    def testParseTime(self):
        self.assertEqual(parseTime("8:00"), 480)
        self.assertEqual(parseTime("08:00"), 480)
        self.assertEqual(parseTime(" 18:30 "), 1110)
        for invalid in ["8", "25:00", "8:60", "ab:cd", "8:00:00"]:
            with self.assertRaises(InputError):
                parseTime(invalid)

    def testFormatTime(self):
        self.assertEqual(formatTime(480), "8:00")
        self.assertEqual(formatTime(1110), "18:30")

    def testNormalizeIdentifier(self):
        self.assertEqual(normalizeIdentifier("  CPSC  231   LEC 01 "), "CPSC 231 LEC 01")

    def testParseIdentifier(self):
        self.assertEqual(parseIdentifier("CPSC 231 LEC 01", LECTURE), ("CPSC 231", "01", None))
        self.assertEqual(parseIdentifier("CPSC 231 LEC 01 TUT 02", TUTORIAL), ("CPSC 231", "01", "CPSC 231 LEC 01"))
        self.assertEqual(parseIdentifier("DATA 201 LEC 01 LAB 01", TUTORIAL), ("DATA 201", "01", "DATA 201 LEC 01"))
        self.assertEqual(parseIdentifier("SENG 300 TUT 01", TUTORIAL), ("SENG 300", None, None))
        for name, itemType in [("CPSC 231 TUT 01", LECTURE), ("CPSC 231 LEC 01 TUT 01", LECTURE),
                               ("CPSC 231 LEC 01", TUTORIAL), ("CPSC 231", LECTURE),
                               ("CPSC 231 LEC 01 SEM 01", TUTORIAL)]:
            with self.assertRaises(InputError):
                parseIdentifier(name, itemType)

class TestSlotOverlap(unittest.TestCase):
    """slotsOverlap compares real days and times, not slot names."""

    def makeSlot(self, slotType, day, time):
        return Slot(slotType, day, time, parseTime(time), 1, 0)

    def testLinkedDaysAndLengths(self):
        lectureMO = self.makeSlot(LECTURE, "MO", "8:00")
        lectureTU = self.makeSlot(LECTURE, "TU", "8:00")
        tutorialFR = self.makeSlot(TUTORIAL, "FR", "8:00")
        self.assertEqual(lectureMO.days, ("MO", "WE", "FR"))
        self.assertEqual((lectureMO.startTime, lectureMO.endTime), (480, 540))
        self.assertEqual(lectureTU.days, ("TU", "TH"))
        self.assertEqual(lectureTU.endTime, 570)
        self.assertEqual(self.makeSlot(TUTORIAL, "MO", "8:00").days, ("MO", "WE"))
        self.assertEqual(self.makeSlot(TUTORIAL, "TU", "8:00").endTime, 540)
        self.assertEqual(tutorialFR.days, ("FR",))
        self.assertEqual(tutorialFR.endTime, 600)

    def testOverlapAcrossGrids(self):
        self.assertTrue(slotsOverlap(self.makeSlot(LECTURE, "TU", "8:00"), self.makeSlot(TUTORIAL, "TU", "9:00")))
        self.assertTrue(slotsOverlap(self.makeSlot(LECTURE, "MO", "9:00"), self.makeSlot(TUTORIAL, "FR", "8:00")))
        self.assertTrue(slotsOverlap(self.makeSlot(LECTURE, "MO", "8:00"), self.makeSlot(TUTORIAL, "MO", "8:00")))

    def testNoOverlap(self):
        # Slots that only touch, slots on different days, and a MO tutorial vs a Friday-only time
        self.assertFalse(slotsOverlap(self.makeSlot(LECTURE, "MO", "9:00"), self.makeSlot(TUTORIAL, "FR", "10:00")))
        self.assertFalse(slotsOverlap(self.makeSlot(LECTURE, "MO", "8:00"), self.makeSlot(LECTURE, "MO", "9:00")))
        self.assertFalse(slotsOverlap(self.makeSlot(LECTURE, "TU", "8:00"), self.makeSlot(TUTORIAL, "MO", "8:00")))
        self.assertFalse(slotsOverlap(self.makeSlot(TUTORIAL, "MO", "8:00"), self.makeSlot(TUTORIAL, "FR", "8:00")))

    def testEveningAndOutputName(self):
        self.assertTrue(self.makeSlot(LECTURE, "MO", "18:00").isEvening())
        self.assertFalse(self.makeSlot(LECTURE, "TU", "17:00").isEvening())
        slot = Slot(LECTURE, "MO", "08:00", 480, 1, 0)
        self.assertEqual(slot.name, "MO 8:00")
        self.assertEqual(slot.outputName(), "MO, 08:00")

class TestShortExample(unittest.TestCase):
    """The instructor's sample input."""

    @classmethod
    def setUpClass(cls):
        cls.data = loadInput("shortExample.txt")

    def testNameAndNoWarnings(self):
        self.assertEqual(self.data.name, "ShortExample")
        self.assertEqual(self.data.warnings, [])

    def testSlots(self):
        data = self.data
        self.assertEqual([slot.name for slot in data.lectureSlots], ["MO 8:00", "MO 9:00", "TU 9:30"])
        self.assertEqual([slot.name for slot in data.tutorialSlots], ["MO 8:00", "TU 10:00", "FR 10:00"])
        lectureMO9 = data.getSlot(LECTURE, "MO", 540)
        self.assertEqual((lectureMO9.maxCap, lectureMO9.minCap, lectureMO9.alMax), (3, 2, 1))
        tutorialFR = data.getSlot(TUTORIAL, "FR", 600)
        self.assertEqual((tutorialFR.maxCap, tutorialFR.minCap, tutorialFR.alMax), (2, 1, 0))

    def testLectureAndTutorialSlotsAreDifferent(self):
        lectureMO8 = self.data.getSlot(LECTURE, "MO", 480)
        tutorialMO8 = self.data.getSlot(TUTORIAL, "MO", 480)
        self.assertIsNot(lectureMO8, tutorialMO8)
        self.assertTrue(lectureMO8.isLectureSlot())
        self.assertFalse(tutorialMO8.isLectureSlot())

    def testSlotsNotInInputDoNotExist(self):
        self.assertIsNone(self.data.getSlot(LECTURE, "MO", 600))
        self.assertIsNone(self.data.getSlot(TUTORIAL, "TU", 1080))

    def testItems(self):
        data = self.data
        self.assertEqual(len(data.items), 8)
        self.assertEqual(names(data.lectures), {"CPSC 231 LEC 01", "CPSC 231 LEC 02", "DATA 201 LEC 01", "SENG 300 LEC 01"})
        self.assertEqual(len(data.tutorials), 4)
        self.assertTrue(data.getItem("CPSC 231 LEC 01").requiresActiveLearning())
        self.assertTrue(data.getItem("CPSC 231 LEC 02 TUT 02").requiresActiveLearning())
        self.assertFalse(data.getItem("DATA 201 LEC 01 LAB 01").requiresActiveLearning())
        self.assertTrue(data.getItem("DATA 201 LEC 01 LAB 01").isTutorial())

    def testCoursesAndTutorialLinks(self):
        data = self.data
        self.assertEqual([course.code for course in data.courses], ["CPSC 231", "DATA 201", "SENG 300"])
        cpsc231 = data.getCourse("CPSC 231")
        lecture1, lecture2 = data.getItem("CPSC 231 LEC 01"), data.getItem("CPSC 231 LEC 02")
        self.assertEqual(names(cpsc231.lectureToTutorials[lecture1]), {"CPSC 231 LEC 01 TUT 01"})
        self.assertEqual(names(cpsc231.lectureToTutorials[lecture2]), {"CPSC 231 LEC 02 TUT 02"})
        seng300 = data.getCourse("SENG 300")
        self.assertEqual(names(seng300.lectureToTutorials[data.getItem("SENG 300 LEC 01")]), {"SENG 300 TUT 01"})
        self.assertIsNone(data.getItem("SENG 300 TUT 01").parentLectureName)

    def testNotCompatible(self):
        data = self.data
        self.assertEqual(len(data.notCompatiblePairs), 5)
        lecture1 = data.getItem("CPSC 231 LEC 01")
        # Symmetric: SENG 300 LEC 01 is listed first in its row but found from either item
        self.assertEqual(names(data.notCompatibleByItem[lecture1]), {"SENG 300 TUT 01", "SENG 300 LEC 01"})
        self.assertIn(lecture1, data.notCompatibleByItem[data.getItem("SENG 300 LEC 01")])

    def testUnwantedPreferencesPairsPartials(self):
        data = self.data
        lecture1 = data.getItem("CPSC 231 LEC 01")
        self.assertEqual(data.unwanted, {(lecture1, data.getSlot(LECTURE, "MO", 480))})
        self.assertEqual(data.preferences[(lecture1, data.getSlot(LECTURE, "TU", 570))], 10)
        self.assertEqual(data.preferences[(data.getItem("CPSC 231 LEC 01 TUT 01"), data.getSlot(TUTORIAL, "MO", 480))], 3)
        self.assertEqual(len(data.preferences), 3)
        self.assertEqual(pairNames(data.pairs), {("DATA 201 LEC 01", "SENG 300 LEC 01")})
        self.assertIs(data.partialAssignments[data.getItem("DATA 201 LEC 01")], data.getSlot(LECTURE, "MO", 480))
        self.assertIs(data.partialAssignments[data.getItem("DATA 201 LEC 01 LAB 01")], data.getSlot(TUTORIAL, "FR", 600))

    def testOverlapTable(self):
        data = self.data
        self.assertEqual(len(data.overlapTable), len(data.slots) ** 2)
        self.assertTrue(data.overlaps(data.getSlot(LECTURE, "TU", 570), data.getSlot(TUTORIAL, "TU", 600)))
        self.assertFalse(data.overlaps(data.getSlot(LECTURE, "MO", 540), data.getSlot(TUTORIAL, "FR", 600)))

    def testNoSpecialBookingsOr5XX(self):
        self.assertFalse(self.data.hasCourse("CPSC 851"))
        self.assertEqual(self.data.fiveXXLectures, [])

class TestHandoutExample(unittest.TestCase):
    """The handout's version of the same instance: identical data, plus ignored preference rows."""

    def testSameDataAsShortExample(self):
        short, handout = loadInput("shortExample.txt"), loadInput("handoutExample.txt")
        self.assertEqual(names(handout.items), names(short.items))
        self.assertEqual(pairNames(handout.notCompatiblePairs), pairNames(short.notCompatiblePairs))
        self.assertEqual({(a.name, s.name, s.slotType, v) for (a, s), v in handout.preferences.items()},
                         {(a.name, s.name, s.slotType, v) for (a, s), v in short.preferences.items()})

    def testInvalidPreferencesIgnoredWithWarnings(self):
        handout = loadInput("handoutExample.txt")
        self.assertEqual(len(handout.preferences), 3)
        self.assertEqual(len(handout.warnings), 3)
        self.assertTrue(all("Preference row" in warning for warning in handout.warnings))

class TestSpecialCases(unittest.TestCase):
    """UofC-specific rules and valid but messy input."""

    @classmethod
    def setUpClass(cls):
        cls.data = loadInput("specialCases.txt")

    def testDuplicateSlotKeepsFirst(self):
        slot = self.data.getSlot(LECTURE, "MO", 480)
        self.assertEqual((slot.maxCap, slot.minCap, slot.alMax), (3, 1, 1))
        self.assertEqual(len(self.data.lectureSlots), 5)

    def testSpacingAndCapitalTrue(self):
        lecture413 = self.data.getItem("CPSC 413 LEC 01")
        self.assertIsNotNone(lecture413)
        self.assertTrue(lecture413.requiresActiveLearning())
        self.assertEqual(self.data.getSlot(LECTURE, "TU", 660).name, "TU 11:00")

    def testDuplicateLectureKeepsFirst(self):
        self.assertFalse(self.data.getItem("CPSC 231 LEC 01").requiresActiveLearning())
        self.assertEqual(len([l for l in self.data.lectures if l.name == "CPSC 231 LEC 01"]), 1)

    def testSpecialBookings(self):
        data = self.data
        tu18 = data.getSlot(TUTORIAL, "TU", 1080)
        for code in ["CPSC 851", "CPSC 913"]:
            booking = data.getTutorial(f"{code} TUT 01")
            self.assertIsNotNone(booking)
            self.assertIs(data.partialAssignments[booking], tu18)
            self.assertTrue(data.hasCourse(code))
            self.assertEqual(data.getCourse(code).getLectures(), [])

    def testEveningSections(self):
        data = self.data
        self.assertTrue(data.getItem("CPSC 231 LEC 90").isEveningSection())
        self.assertTrue(data.getItem("CPSC 231 LEC 90 TUT 91").isEveningSection())
        self.assertFalse(data.getItem("CPSC 231 LEC 01").isEveningSection())
        self.assertFalse(data.getItem("CPSC 231 TUT 05").isEveningSection())

    def test5XX(self):
        data = self.data
        self.assertEqual(names(data.fiveXXLectures), {"CPSC 501 LEC 01", "CPSC 501 LEC 02", "SENG 511 LEC 01"})
        self.assertTrue(data.getCourse("CPSC 501").is5XX())
        self.assertFalse(data.getCourse("CPSC 413").is5XX())
        self.assertTrue(data.getItem("SENG 511 LEC 01").is5XX())

    def testSharedAndOrphanTutorials(self):
        data = self.data
        cpsc231 = data.getCourse("CPSC 231")
        lecture1, lecture90 = data.getItem("CPSC 231 LEC 01"), data.getItem("CPSC 231 LEC 90")
        # The shared tutorial TUT 05 belongs to both lectures, LAB 02 and TUT 91 only to their own
        self.assertEqual(names(cpsc231.lectureToTutorials[lecture1]), {"CPSC 231 LEC 01 LAB 02", "CPSC 231 TUT 05"})
        self.assertEqual(names(cpsc231.lectureToTutorials[lecture90]), {"CPSC 231 LEC 90 TUT 91", "CPSC 231 TUT 05"})
        # CPSC 351 TUT 01 is shared by all lectures of CPSC 351
        cpsc351 = data.getCourse("CPSC 351")
        self.assertEqual(names(cpsc351.lectureToTutorials[data.getItem("CPSC 351 LEC 01")]), {"CPSC 351 TUT 01"})
        # CPSC 501 LEC 03 is not listed, so its tutorial links to no lecture
        cpsc501 = data.getCourse("CPSC 501")
        self.assertTrue(all(data.getItem("CPSC 501 LEC 03 TUT 01") not in tutorials
                            for tutorials in cpsc501.lectureToTutorials.values()))
        self.assertTrue(any("CPSC 501 LEC 03" in warning for warning in data.warnings))

    def testNotCompatibleAndPairsStoredOnce(self):
        data = self.data
        self.assertEqual(pairNames(data.notCompatiblePairs), {("CPSC 231 LEC 01", "CPSC 351 LEC 01")})
        self.assertEqual(pairNames(data.pairs), {("CPSC 501 LEC 01", "SENG 511 LEC 01")})

    def testIgnoredRows(self):
        data = self.data
        lecture1 = data.getItem("CPSC 231 LEC 01")
        self.assertEqual(data.unwanted, {(lecture1, data.getSlot(LECTURE, "MO", 1080))})
        self.assertEqual(len(data.preferences), 2)
        self.assertEqual(data.preferences[(lecture1, data.getSlot(LECTURE, "MO", 480))], 6)
        self.assertEqual(data.preferences[(data.getItem("CPSC 231 LEC 01 LAB 02"), data.getSlot(TUTORIAL, "MO", 480))], 2)

    def testWarningsRecorded(self):
        warnings = "\n".join(self.data.warnings)
        for expected in ["listed twice", "CPSC 999 LEC 01", "same item twice", "not a lecture slot",
                         "does not refer to a valid lecture slot"]:
            self.assertIn(expected, warnings)

    def testPartialAssignmentWithLeadingZeroTime(self):
        data = self.data
        self.assertIs(data.partialAssignments[data.getItem("CPSC 231 LEC 90")], data.getSlot(LECTURE, "MO", 1080))

class TestIgnoredRowsWithWarnings(unittest.TestCase):
    """Valid input that is accepted, with the unusable part ignored and a warning recorded."""

    def testWarnings(self):
        data = parseText(buildInputText(
            lectureSlots="MO, 8:00, 2, 0, 3,",
            lectures="CPSC 231 LEC 01, false",
            unwanted="CPSC 999 LEC 01, MO, 8:00",
            preferences="MO, 8:00, CPSC 231 LEC 01, -2\nMO, 8:00, CPSC 231 LEC 01, high",
            pairs="CPSC 231 LEC 01, CPSC 999 LEC 01"))
        # The trailing comma after the slot row is ignored, but the slot has more AL rooms than rooms
        self.assertEqual(data.lectureSlots[0].alMax, 3)
        self.assertEqual(data.unwanted, set())
        self.assertEqual(data.preferences, {})
        self.assertEqual(data.pairs, set())
        self.assertEqual(len(data.warnings), 5)

class TestInvalidInput(unittest.TestCase):
    """Input that must terminate the program with an error message."""

    SLOTS = "MO, 8:00, 2, 0, 0"
    TUTORIAL_SLOTS = "MO, 8:00, 2, 0, 0\nFR, 10:00, 2, 0, 0"

    def assertInvalid(self, **sections):
        with self.assertRaises(InputError):
            parseText(buildInputText(**sections))

    def testValidMinimalFile(self):
        data = parseText(buildInputText(lectureSlots=self.SLOTS, lectures="CPSC 231 LEC 01, false"))
        self.assertEqual(len(data.items), 1)

    def testSlotRows(self):
        self.assertInvalid(lectureSlots="MO, 8:00, 2, 0")
        self.assertInvalid(lectureSlots="FR, 8:00, 2, 0, 0")
        self.assertInvalid(tutorialSlots="WE, 8:00, 2, 0, 0")
        self.assertInvalid(lectureSlots="MO, 8.00, 2, 0, 0")
        self.assertInvalid(lectureSlots="MO, 8:00, two, 0, 0")
        self.assertInvalid(lectureSlots="MO, 8:00, -1, 0, 0")

    def testItemRows(self):
        self.assertInvalid(lectureSlots=self.SLOTS, lectures="CPSC 231 LEC 01, yes")
        self.assertInvalid(lectureSlots=self.SLOTS, lectures="CPSC 231 TUT 01, false")
        self.assertInvalid(lectureSlots=self.SLOTS, tutorials="CPSC 231 LEC 01, false")

    def testMissingAlRequiredDefaultsToFalse(self):
        data = parseText(buildInputText(lectureSlots=self.SLOTS, lectures="CPSC 231 LEC 01"))
        self.assertFalse(data.getItem("CPSC 231 LEC 01").requiresActiveLearning())
        self.assertEqual(len(data.warnings), 1)

    def testRowBeforeHeader(self):
        with self.assertRaises(InputError):
            parseText("CPSC 231 LEC 01, false\n" + buildInputText())

    def testPartialAssignments(self):
        base = dict(lectureSlots=self.SLOTS, tutorialSlots=self.TUTORIAL_SLOTS,
                    lectures="CPSC 231 LEC 01, false", tutorials="CPSC 231 LEC 01 TUT 01, false")
        # A lecture in a slot that only exists as a tutorial slot, and a tutorial in a missing slot
        self.assertInvalid(partialAssignments="CPSC 231 LEC 01, FR, 10:00", **base)
        self.assertInvalid(partialAssignments="CPSC 231 LEC 01 TUT 01, TU, 10:00", **base)
        self.assertInvalid(partialAssignments="CPSC 999 LEC 01, MO, 8:00", **base)
        self.assertInvalid(partialAssignments="CPSC 231 LEC 01, MO, 8:00\nCPSC 231 LEC 01, MO", **base)

    def testConflictingPartialAssignments(self):
        self.assertInvalid(lectureSlots="MO, 8:00, 2, 0, 0\nMO, 9:00, 2, 0, 0", lectures="CPSC 231 LEC 01, false",
                           partialAssignments="CPSC 231 LEC 01, MO, 8:00\nCPSC 231 LEC 01, MO, 9:00")

    def testRepeatedPartialAssignmentIsAccepted(self):
        data = parseText(buildInputText(lectureSlots=self.SLOTS, lectures="CPSC 231 LEC 01, false",
                                        partialAssignments="CPSC 231 LEC 01, MO, 8:00\nCPSC 231 LEC 01, MO, 08:00"))
        self.assertEqual(len(data.partialAssignments), 1)

    def testSpecialBookingNeedsTu18Slot(self):
        self.assertInvalid(lectureSlots=self.SLOTS, tutorialSlots=self.TUTORIAL_SLOTS, lectures="CPSC 351 LEC 01, false")
        self.assertInvalid(lectureSlots=self.SLOTS, tutorialSlots="TU, 18:00, 2, 0, 0\nTU, 19:00, 2, 0, 0", lectures="CPSC 351 LEC 01, false",
                           partialAssignments="CPSC 851 TUT 01, TU, 18:00\nCPSC 851 TUT 01, TU, 19:00")

    def testFieldCounts(self):
        base = dict(lectureSlots=self.SLOTS, lectures="CPSC 231 LEC 01, false\nCPSC 231 LEC 02, false")
        self.assertInvalid(lectureSlots=self.SLOTS, lectures="CPSC 231 LEC 01, false, extra")
        self.assertInvalid(notCompatible="CPSC 231 LEC 01, CPSC 231 LEC 02, CPSC 231 LEC 01", **base)
        self.assertInvalid(pairs="CPSC 231 LEC 01", **base)
        self.assertInvalid(unwanted="CPSC 231 LEC 01, MO", **base)
        self.assertInvalid(preferences="MO, 8:00, CPSC 231 LEC 01", **base)

    def testSpecialBookingOnlyForLectures(self):
        # Only a CPSC 351 lecture triggers the booking, a CPSC 351 tutorial alone does not
        data = parseText(buildInputText(tutorialSlots="TU, 18:00, 2, 0, 0", tutorials="CPSC 351 TUT 01, false"))
        self.assertFalse(data.hasCourse("CPSC 851"))

if __name__ == "__main__":
    unittest.main()
