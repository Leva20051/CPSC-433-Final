"""
Unit and end-to-end tests for main.py: the command line, the output format, the goal condition G_set,
and whole search runs compared with results worked out by hand and by brute force.

End-to-end runs on the instructor's input.txt (repository root). Worked by hand (see the README), it has
exactly two valid schedules, A and B, so the search must return:
- with weights and penalties all 1: B, Eval 12 (A has Eval 15)
- with the handout's arguments 1 0 1 0 10 10 10 10: A or B, both Eval 20

Edge cases covered:
- Command line: the 8 mandatory integers, 0 weights, optional settings after them, negative or missing values
- Output order: lectures alphabetically with their own tutorials after them, a tutorial shared by all lectures
  after the course's last lecture, a tutorial of an unlisted lecture with the shared ones, and bookings like
  CPSC 851 TUT 01 (a course without lectures) on their own; names padded to one column; slots printed as
  written in the input file
- G_set: each stop reason (step limit, time limit, no improvement, no new valid child)
- The result is the highest ranked fact of the final state: lowest Eval, oldest on ties
- A schedule that can not exist (NoValidScheduleError) and invalid input files exit with code 1
- When P_max is at least the number of valid schedules, the search returns the brute-force optimum on
  small instances for several weight and penalty settings
- A generated instance with 120 courses (about 500 items): the run stops at the time limit and its result
  is valid with the Eval of the reference implementation
"""

import contextlib
import io
import os
import random
import time
import unittest

import testUtils
from testUtils import ROOT_DIR, buildInputText, dataPath, loadInput, parseText, temporaryInput
from instanceGenerator import generateInstanceText
from referenceChecker import bruteForceOptimum, referenceConstr, referenceEval, scheduleKey, validSchedules
from samplePopulations import loadPopulation, makeIndividual
from parser import InputData
from constraints import buildAllowedSlots
from population import NoValidScheduleError
from main import (STOP_NO_CHILD, STOP_STALL, STOP_STEPS, STOP_TIME, SearchResult, SearchSettings, formatSchedule,
                  main, outputOrder, parseArguments, runSearch)

PROFESSOR_INPUT = os.path.join(ROOT_DIR, "input.txt")

EXPECTED_B = """Eval-value: 12
CPSC 231 LEC 01        : TU, 9:30
CPSC 231 LEC 01 TUT 01 : MO, 8:00
CPSC 231 LEC 02        : MO, 9:00
CPSC 231 LEC 02 TUT 02 : TU, 10:00
DATA 201 LEC 01        : MO, 8:00
DATA 201 LEC 01 LAB 01 : FR, 10:00
SENG 300 LEC 01        : MO, 8:00
SENG 300 TUT 01        : FR, 10:00"""

SCHEDULE_A_LINES = """CPSC 231 LEC 01        : MO, 9:00
CPSC 231 LEC 01 TUT 01 : TU, 10:00
CPSC 231 LEC 02        : TU, 9:30
CPSC 231 LEC 02 TUT 02 : MO, 8:00"""

def runMain(argv):
    """Runs main and returns (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue().strip(), err.getvalue()

def prepared(data: InputData) -> InputData:
    buildAllowedSlots(data)
    return data

class TestArguments(unittest.TestCase):

    def testMandatoryArguments(self):
        arguments = parseArguments(["input.txt", "1", "0", "1", "0", "10", "10", "10", "10"])
        self.assertEqual(arguments.filename, "input.txt")
        self.assertEqual((arguments.wminfilled, arguments.wpref, arguments.wpair, arguments.wsecdiff), (1, 0, 1, 0))
        self.assertEqual((arguments.penlecturemin, arguments.pentutorialmin, arguments.pennotpaired, arguments.pensection),
                         (10, 10, 10, 10))
        self.assertIsNone(arguments.seed)
        self.assertEqual(arguments.pmax, 50)

    def testOptionalArguments(self):
        arguments = parseArguments(["in.txt"] + ["1"] * 8 + ["--seed", "4", "--pmax", "20", "--time", "2.5",
                                                            "--steps", "100", "--stall", "7", "--verbose"])
        self.assertEqual((arguments.seed, arguments.pmax, arguments.time, arguments.steps, arguments.stall),
                         (4, 20, 2.5, 100, 7))
        self.assertTrue(arguments.verbose)

    def testInvalidArguments(self):
        for argv in [["in.txt"] + ["1"] * 7, ["in.txt"] + ["1"] * 7 + ["-1"], ["in.txt"] + ["1"] * 7 + ["x"]]:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parseArguments(argv)

class TestOutput(unittest.TestCase):

    def testScheduleB(self):
        data, pop, byName = loadPopulation("short", "both")
        self.assertEqual(formatSchedule(byName["B"], data), EXPECTED_B)

    def testOrderWithSharedTutorialsAndBookings(self):
        data = loadInput("specialCases.txt")
        self.assertEqual([item.name for item in outputOrder(data)], [
            "CPSC 231 LEC 01", "CPSC 231 LEC 01 LAB 02",
            "CPSC 231 LEC 90", "CPSC 231 LEC 90 TUT 91", "CPSC 231 TUT 05",
            "CPSC 351 LEC 01", "CPSC 351 TUT 01",
            "CPSC 413 LEC 01",
            "CPSC 501 LEC 01",
            "CPSC 501 LEC 02", "CPSC 501 LEC 03 TUT 01",
            "CPSC 851 TUT 01",
            "CPSC 913 TUT 01",
            "SENG 511 LEC 01",
        ])
        self.assertEqual(len(outputOrder(data)), len(data.items))

    def testSlotPrintedAsWrittenInInput(self):
        data = prepared(parseText(buildInputText(lectureSlots="MO, 08:00, 2, 0, 0", lectures="CPSC 231 LEC 01, false")))
        result = runSearch(data, SearchSettings(seed=1, timeLimit=5))
        self.assertEqual(formatSchedule(result.best(), data), "Eval-value: 0\nCPSC 231 LEC 01 : MO, 08:00")

    def testBestIsHighestRanked(self):
        data, pop, byName = loadPopulation("proposal", "traceOverLimit")
        result = SearchResult(pop, 0, STOP_STEPS, 0.0, 0)
        self.assertIs(result.best(), byName["I2"])
        data, pop, byName = loadPopulation("short", "both")
        data.setWeights(1, 0, 1, 0)
        data.setPenalties(10, 10, 10, 10)
        for individual in pop:
            individual.evalScore = 20
        # A and B tie at Eval 20, so the older one (A) ranks first
        self.assertIs(SearchResult(pop, 0, STOP_STEPS, 0.0, 20).best(), byName["A"])

class TestGoalCondition(unittest.TestCase):

    def generated(self):
        data = prepared(parseText(generateInstanceText(2, 25)))
        data.setPenalties(2, 2, 3, 4)
        return data

    def testStepLimit(self):
        result = runSearch(self.generated(), SearchSettings(seed=1, maxSteps=25, populationMax=10))
        self.assertEqual((result.stopReason, result.steps), (STOP_STEPS, 25))

    def testTimeLimit(self):
        start = time.time()
        result = runSearch(self.generated(), SearchSettings(seed=1, timeLimit=0.5, populationMax=10))
        self.assertEqual(result.stopReason, STOP_TIME)
        self.assertLess(time.time() - start, 2)

    def testStall(self):
        result = runSearch(self.generated(), SearchSettings(seed=1, stallSteps=3, populationMax=10))
        self.assertEqual(result.stopReason, STOP_STALL)

    def testNoNewChild(self):
        result = runSearch(prepared(loadInput("shortExample.txt")), SearchSettings(seed=1))
        self.assertEqual(result.stopReason, STOP_NO_CHILD)
        self.assertEqual(len(result.population), 2)

    def testNoValidSchedule(self):
        data = prepared(parseText(buildInputText(lectureSlots="MO, 8:00, 1, 0, 0",
                                                 lectures="CPSC 231 LEC 01, false\nCPSC 233 LEC 01, false")))
        with self.assertRaises(NoValidScheduleError):
            runSearch(data, SearchSettings(seed=1, timeLimit=2))

class TestProfessorInput(unittest.TestCase):
    """End-to-end runs on the instructor's input.txt."""

    def setUp(self):
        if not os.path.exists(PROFESSOR_INPUT):
            self.skipTest("input.txt is not in the repository root")

    def testIdenticalToTestCopy(self):
        with open(PROFESSOR_INPUT) as f, open(dataPath("shortExample.txt")) as g:
            self.assertEqual(f.read().split(), g.read().split())

    def testAllOnes(self):
        for seed in range(5):
            code, out, err = runMain([PROFESSOR_INPUT] + ["1"] * 8 + ["--seed", str(seed)])
            self.assertEqual(code, 0)
            self.assertEqual(out, EXPECTED_B)

    def testHandoutArguments(self):
        for seed in range(5):
            code, out, err = runMain([PROFESSOR_INPUT, "1", "0", "1", "0", "10", "10", "10", "10", "--seed", str(seed)])
            self.assertEqual(code, 0)
            lines = out.split("\n")
            self.assertEqual(lines[0], "Eval-value: 20")
            cpsc231 = "\n".join(lines[1:5])
            self.assertIn(cpsc231, [SCHEDULE_A_LINES, "\n".join(EXPECTED_B.split("\n")[1:5])])
            self.assertEqual(lines[5:], EXPECTED_B.split("\n")[5:])

    def testMatchesBruteForce(self):
        data = loadInput("shortExample.txt")
        for weights, penalties in [((1, 1, 1, 1), (1, 1, 1, 1)), ((1, 0, 1, 0), (10, 10, 10, 10)), ((0, 1, 0, 0), (1, 1, 1, 1))]:
            data.setWeights(*weights)
            data.setPenalties(*penalties)
            code, out, err = runMain([PROFESSOR_INPUT] + [str(v) for v in weights + penalties] + ["--seed", "1"])
            self.assertEqual(out.split("\n")[0], f"Eval-value: {bruteForceOptimum(data)}")

    def testHandoutVersionWithWarnings(self):
        code, out, err = runMain([dataPath("handoutExample.txt")] + ["1"] * 8 + ["--seed", "1"])
        self.assertEqual(out, EXPECTED_B)
        self.assertEqual(err.count("Warning:"), 3)

    def testVerbose(self):
        code, out, err = runMain([PROFESSOR_INPUT] + ["1"] * 8 + ["--seed", "1", "--verbose"])
        self.assertIn("stopped: no new valid child", err)

class TestErrors(unittest.TestCase):

    def testInvalidInputFile(self):
        with temporaryInput(buildInputText(lectureSlots="FR, 8:00, 1, 0, 0")) as path:
            code, out, err = runMain([path] + ["1"] * 8)
        self.assertEqual(code, 1)
        self.assertIn("Error:", err)

    def testMissingFile(self):
        code, out, err = runMain([os.path.join(testUtils.DATA_DIR, "doesNotExist.txt")] + ["1"] * 8)
        self.assertEqual(code, 1)

    def testNoValidSchedule(self):
        with temporaryInput(buildInputText(lectureSlots="MO, 8:00, 2, 0, 0", lectures="CPSC 231 LEC 01, false",
                                           unwanted="CPSC 231 LEC 01, MO, 8:00")) as path:
            code, out, err = runMain([path] + ["1"] * 8)
        self.assertEqual(code, 1)
        self.assertIn("No valid schedule", out)

class TestAgainstBruteForce(unittest.TestCase):
    """With P_max at least the number of valid schedules, pop_0 holds all of them, so the optimum is returned."""

    INPUTS = {
        "proposal": None,
        "pairsAndSections": buildInputText(
            lectureSlots="MO, 8:00, 3, 2, 0\nMO, 9:00, 2, 0, 0\nTU, 9:30, 2, 1, 0",
            tutorialSlots="MO, 8:00, 2, 1, 0\nFR, 10:00, 2, 0, 0",
            lectures="CPSC 231 LEC 01, false\nCPSC 231 LEC 02, false\nSENG 300 LEC 01, false",
            tutorials="CPSC 231 TUT 01, false",
            pairs="CPSC 231 LEC 01, SENG 300 LEC 01",
            preferences="TU, 9:30, CPSC 231 LEC 02, 3\nMO, 8:00, SENG 300 LEC 01, 2"),
    }
    SETTINGS = [((1, 1, 1, 1), (1, 1, 1, 1)), ((1, 0, 1, 0), (10, 10, 10, 10)), ((2, 1, 3, 5), (1, 2, 3, 4))]

    def testOptimum(self):
        for name, text in self.INPUTS.items():
            data = prepared(loadInput("proposalExample.txt") if text is None else parseText(text))
            validCount = len(validSchedules(data))
            for weights, penalties in self.SETTINGS:
                data.setWeights(*weights)
                data.setPenalties(*penalties)
                result = runSearch(data, SearchSettings(seed=2, populationMax=validCount + 5, timeLimit=10))
                best = result.best()
                self.assertEqual(best.evalScore, bruteForceOptimum(data), name)
                self.assertTrue(referenceConstr(best.fullSchedule, data))

class TestLargeInstance(unittest.TestCase):

    def testGeneratedInstanceWithTimeLimit(self):
        text = generateInstanceText(5, 120)
        with temporaryInput(text) as path:
            start = time.time()
            code, out, err = runMain([path, "1", "1", "1", "1", "5", "5", "5", "5", "--seed", "1", "--time", "4"])
            self.assertLess(time.time() - start, 8)
        self.assertEqual(code, 0)
        data = parseText(text)
        lines = out.split("\n")
        self.assertEqual(len(lines), len(data.items) + 1)
        # Read the printed schedule back and check it with the reference implementation
        schedule = {}
        for line in lines[1:]:
            name, slotText = [part.strip() for part in line.split(" : ")]
            day, timeText = [part.strip() for part in slotText.split(",")]
            item = data.getItem(name)
            schedule[item] = next(slot for slot in (data.lectureSlots if item.isLecture() else data.tutorialSlots)
                                  if slot.day == day and slot.timeText == timeText)
        data.setPenalties(5, 5, 5, 5)
        self.assertTrue(referenceConstr(schedule, data))
        self.assertEqual(lines[0], f"Eval-value: {referenceEval(schedule, data)}")

if __name__ == "__main__":
    unittest.main()
