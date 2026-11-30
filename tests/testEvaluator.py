"""
Unit tests for evaluator.py: the four Eval parts, the weights, Eval of whole individuals, and the
incremental Eval after a mutation.

Known Eval values (computed by hand, see each test):
- proposalExample.txt, all weights and penalties 1: the proposal's Table 3, I1 = 6, I2 = 4, I3 = 6,
  I4 = 5, I5 = 1 (with Eval_minfilled and Eval_pref as in the table)
- shortExample.txt (the instructor's sample), which has exactly two valid schedules A and B:
  all weights and penalties 1 gives A = 15 and B = 12; the handout's arguments 1 0 1 0 10 10 10 10
  give A = B = 20

Edge cases covered:
- Eval_minfilled: the handout's example (lecturemin 5 with 3 assigned costs 2 * pen_lecturemin), empty
  slots, overfilled slots costing nothing, and separate lecture and tutorial penalties
- Eval_pref: an item with preferences for two slots always pays one of them, the assigned slot costs nothing
- Eval_pair: a pair in the same slot, a pair in different slots, a pair listed twice counted once, and a
  lecture-tutorial pair at the same day and time counted as not paired (different slots)
- Eval_secdiff: 3 sections in one slot are 3 pairs, 2 + 2 sections are 2 pairs, sections of different
  courses and tutorials cost nothing
- Weights of 0 switch a part off; penalties and weights multiply
- Eval of every valid schedule equals the independent referenceEval for several weight settings
- evaluateMutation equals a full Eval for every possible mutation of every individual, on the two
  examples, on pair and section inputs, and on a generated instance
"""

import random
import unittest

import testUtils
from testUtils import buildInputText, loadInput, parseText
from instanceGenerator import generateInstanceText
from referenceChecker import referenceEval, validSchedules
from parser import LECTURE, TUTORIAL, InputData
from constraints import SlotUsage, buildAllowedSlots, checkGlobalConstraints
from population import Individual, buildGenePools, initializePopulation
from evaluator import (MIN_FILLED, PAIR, PREF, SEC_DIFF, courseSecDiff, evalMinFilled, evalPair, evalPref,
                       evalSecDiff, evaluateIndividual, evaluateMutation, evaluateParts, evaluateSchedule,
                       preferencePenalty, weightedEval)

SECTIONS_INPUT = buildInputText(
    lectureSlots="MO, 8:00, 5, 0, 0\nMO, 9:00, 5, 0, 0",
    tutorialSlots="FR, 10:00, 2, 0, 0",
    lectures="CPSC 231 LEC 01, false\nCPSC 231 LEC 02, false\nCPSC 231 LEC 03, false\nCPSC 231 LEC 04, false\n"
             "SENG 300 LEC 01, false",
    tutorials="CPSC 231 LEC 01 TUT 01, false")

PAIR_INPUT = buildInputText(
    lectureSlots="MO, 8:00, 5, 5, 0\nMO, 9:00, 5, 0, 0",
    tutorialSlots="MO, 8:00, 5, 2, 0\nFR, 10:00, 5, 0, 0",
    lectures="CPSC 231 LEC 01, false\nSENG 300 LEC 01, false\nDATA 201 LEC 01, false",
    tutorials="SENG 300 TUT 01, false",
    pairs="CPSC 231 LEC 01, SENG 300 LEC 01\nSENG 300 LEC 01, CPSC 231 LEC 01\nDATA 201 LEC 01, SENG 300 TUT 01",
    preferences="MO, 8:00, CPSC 231 LEC 01, 4\nMO, 9:00, CPSC 231 LEC 01, 7")

def prepared(data: InputData) -> InputData:
    buildAllowedSlots(data)
    return data

def scheduleFrom(data: InputData, placements: dict):
    """Builds a schedule from {item name: (slot type, day, start minutes)}."""
    return {data.getItem(name): data.getSlot(*slot) for name, slot in placements.items()}

L, T = LECTURE, TUTORIAL
MO8, MO9, TU8 = ("MO", 480), ("MO", 540), ("TU", 480)

def proposalIndividuals(data: InputData) -> dict:
    """The five valid individuals of the proposal's Table 3."""
    def schedule(l1, t1, l2, l3):
        return scheduleFrom(data, {"CPSC 231 LEC 01": (L, *l1), "CPSC 231 LEC 01 TUT 01": (T, *t1),
                                   "CPSC 251 LEC 01": (L, *l2), "SENG 300 LEC 01": (L, *l3)})
    return {
        "I1": schedule(MO8, ("TU", 540), MO9, TU8),
        "I2": schedule(MO8, ("TU", 540), TU8, MO9),
        "I3": schedule(MO9, MO8, MO8, TU8),
        "I4": schedule(MO9, ("TU", 540), MO8, TU8),
        "I5": schedule(TU8, MO8, MO8, MO9),
    }

def shortSchedules(data: InputData) -> dict:
    """The only two valid schedules of the instructor's sample (see the hand trace in the README)."""
    common = {"DATA 201 LEC 01": (L, "MO", 480), "DATA 201 LEC 01 LAB 01": (T, "FR", 600),
              "SENG 300 LEC 01": (L, "MO", 480), "SENG 300 TUT 01": (T, "FR", 600)}
    a = dict(common, **{"CPSC 231 LEC 01": (L, "MO", 540), "CPSC 231 LEC 02": (L, "TU", 570),
                        "CPSC 231 LEC 01 TUT 01": (T, "TU", 600), "CPSC 231 LEC 02 TUT 02": (T, "MO", 480)})
    b = dict(common, **{"CPSC 231 LEC 01": (L, "TU", 570), "CPSC 231 LEC 02": (L, "MO", 540),
                        "CPSC 231 LEC 01 TUT 01": (T, "MO", 480), "CPSC 231 LEC 02 TUT 02": (T, "TU", 600)})
    return {"A": scheduleFrom(data, a), "B": scheduleFrom(data, b)}

class TestKnownValues(unittest.TestCase):

    def testProposalTable(self):
        data = prepared(loadInput("proposalExample.txt"))
        expected = {"I1": (0, 6, 6), "I2": (0, 4, 4), "I3": (1, 5, 6), "I4": (0, 5, 5), "I5": (1, 0, 1)}
        for name, schedule in proposalIndividuals(data).items():
            parts = evaluateParts(schedule, data)
            self.assertEqual((parts[MIN_FILLED], parts[PREF], evaluateSchedule(schedule, data)), expected[name], name)
            self.assertEqual((parts[PAIR], parts[SEC_DIFF]), (0, 0))

    def testShortExampleAllOnes(self):
        data = prepared(loadInput("shortExample.txt"))
        schedules = shortSchedules(data)
        # A: MO 9:00 and tutorial MO 8:00 are each one short (2), LEC 01 is not in TU 9:30 (10) and its tutorial
        # is not in MO 8:00 (3). B: the same two slots are short (2) and LEC 02 is not in TU 9:30 (10)
        self.assertEqual(evaluateParts(schedules["A"], data), [2, 13, 0, 0])
        self.assertEqual(evaluateParts(schedules["B"], data), [2, 10, 0, 0])
        self.assertEqual(evaluateSchedule(schedules["A"], data), 15)
        self.assertEqual(evaluateSchedule(schedules["B"], data), 12)

    def testShortExampleHandoutArguments(self):
        data = prepared(loadInput("shortExample.txt"))
        data.setWeights(1, 0, 1, 0)
        data.setPenalties(10, 10, 10, 10)
        schedules = shortSchedules(data)
        self.assertEqual(evaluateSchedule(schedules["A"], data), 20)
        self.assertEqual(evaluateSchedule(schedules["B"], data), 20)

    def testTheseAreTheOnlyValidSchedules(self):
        data = prepared(loadInput("shortExample.txt"))
        valid = validSchedules(data)
        self.assertEqual(len(valid), 2)
        self.assertEqual(sorted(evaluateSchedule(schedule, data) for schedule in valid), [12, 15])

class TestEvalParts(unittest.TestCase):

    def testMinFilledHandoutExample(self):
        data = prepared(parseText(buildInputText(lectureSlots="MO, 8:00, 6, 5, 0\nMO, 9:00, 6, 0, 0",
                                                 tutorialSlots="MO, 8:00, 3, 2, 0",
                                                 lectures="\n".join(f"CPSC 231 LEC 0{i}, false" for i in range(1, 8)))))
        data.setPenalties(3, 7, 1, 1)
        mo8, mo9 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "MO", 540)
        lectures = data.lectures
        # 3 lectures where 5 are wanted: 2 * pen_lecturemin; the empty tutorial slot: 2 * pen_tutorialmin
        usage = SlotUsage.fromSchedule({lectures[0]: mo8, lectures[1]: mo8, lectures[2]: mo8})
        self.assertEqual(evalMinFilled(usage, data), 2 * 3 + 2 * 7)
        # Overfilling MO 8:00 costs nothing
        usage = SlotUsage.fromSchedule({lecture: mo8 for lecture in lectures[:6]})
        self.assertEqual(evalMinFilled(usage, data), 2 * 7)
        usage.add(lectures[6], mo9)
        self.assertEqual(evalMinFilled(usage, data), 2 * 7)

    def testPreferences(self):
        data = prepared(parseText(PAIR_INPUT))
        lecture = data.getItem("CPSC 231 LEC 01")
        mo8, mo9 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "MO", 540)
        # Two preferences for one lecture: the one for the assigned slot is free, the other one is paid
        self.assertEqual(preferencePenalty(lecture, mo8, data), 7)
        self.assertEqual(preferencePenalty(lecture, mo9, data), 4)
        self.assertEqual(preferencePenalty(data.getItem("SENG 300 LEC 01"), mo8, data), 0)
        self.assertEqual(evalPref({lecture: mo9}, data), 4)

    def testPairs(self):
        data = prepared(parseText(PAIR_INPUT))
        data.setPenalties(1, 1, 5, 1)
        self.assertEqual(len(data.pairs), 2)
        mo8, mo9 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "MO", 540)
        tutorialMO8 = data.getSlot(TUTORIAL, "MO", 480)
        items = {name: data.getItem(name) for name in ["CPSC 231 LEC 01", "SENG 300 LEC 01", "DATA 201 LEC 01", "SENG 300 TUT 01"]}
        schedule = {items["CPSC 231 LEC 01"]: mo8, items["SENG 300 LEC 01"]: mo8,
                    items["DATA 201 LEC 01"]: mo8, items["SENG 300 TUT 01"]: tutorialMO8}
        # The lecture pair is satisfied (listed twice, counted once); DATA 201 LEC 01 and SENG 300 TUT 01 are
        # both at MO 8:00 but in a lecture slot and a tutorial slot, so they are not paired
        self.assertEqual(evalPair(schedule, data), 5)
        schedule[items["SENG 300 LEC 01"]] = mo9
        self.assertEqual(evalPair(schedule, data), 10)

    def testSections(self):
        data = prepared(parseText(SECTIONS_INPUT))
        data.setPenalties(1, 1, 1, 2)
        mo8, mo9 = data.getSlot(LECTURE, "MO", 480), data.getSlot(LECTURE, "MO", 540)
        tutorial = data.getSlot(TUTORIAL, "FR", 600)
        lectures = [data.getItem(f"CPSC 231 LEC 0{i}") for i in range(1, 5)]
        seng = data.getItem("SENG 300 LEC 01")
        course = data.getCourse("CPSC 231")
        three = {lectures[0]: mo8, lectures[1]: mo8, lectures[2]: mo8, lectures[3]: mo9, seng: mo8}
        self.assertEqual(courseSecDiff(course, three, data), 3 * 2)
        twoAndTwo = {lectures[0]: mo8, lectures[1]: mo8, lectures[2]: mo9, lectures[3]: mo9, seng: mo8}
        self.assertEqual(evalSecDiff(twoAndTwo, data), 2 * 2)
        apart = {lectures[0]: mo8, lectures[1]: mo9, lectures[2]: mo9, lectures[3]: mo8, seng: mo8}
        apart[data.getItem("CPSC 231 LEC 01 TUT 01")] = tutorial
        self.assertEqual(evalSecDiff(apart, data), 2 * 2)

    def testWeights(self):
        data = prepared(loadInput("shortExample.txt"))
        parts = [2, 13, 1, 3]
        data.setWeights(1, 1, 1, 1)
        self.assertEqual(weightedEval(parts, data), 19)
        data.setWeights(0, 0, 0, 0)
        self.assertEqual(weightedEval(parts, data), 0)
        data.setWeights(2, 0, 5, 1)
        self.assertEqual(weightedEval(parts, data), 2 * 2 + 1 * 5 + 3)

class TestAgainstReference(unittest.TestCase):
    """Eval of every valid schedule equals the independent reference implementation."""

    SETTINGS = [((1, 1, 1, 1), (1, 1, 1, 1)), ((1, 0, 1, 0), (10, 10, 10, 10)), ((3, 2, 5, 7), (2, 3, 4, 5)),
                ((0, 1, 0, 0), (1, 1, 1, 1))]

    def assertMatches(self, data: InputData):
        schedules = validSchedules(data)
        self.assertTrue(schedules)
        for weights, penalties in self.SETTINGS:
            data.setWeights(*weights)
            data.setPenalties(*penalties)
            for schedule in schedules:
                self.assertEqual(evaluateSchedule(schedule, data), referenceEval(schedule, data))

    def testProposalExample(self):
        self.assertMatches(prepared(loadInput("proposalExample.txt")))

    def testShortExample(self):
        self.assertMatches(prepared(loadInput("shortExample.txt")))

    def testGeneratedInstance(self):
        data = prepared(parseText(generateInstanceText(3, 25)))
        pop = initializePopulation(data, buildGenePools(data, random.Random(3)), 10, random.Random(3))
        data.setWeights(2, 1, 3, 4)
        data.setPenalties(5, 6, 7, 8)
        for individual in pop:
            self.assertEqual(evaluateIndividual(individual, data), referenceEval(individual.fullSchedule, data))

class TestIndividualEval(unittest.TestCase):

    def testStoredWithIndividual(self):
        data = prepared(loadInput("proposalExample.txt"))
        pop = initializePopulation(data, buildGenePools(data, random.Random(1)), 10, random.Random(1))
        self.assertEqual(sorted(individual.evalScore for individual in pop), [1, 4, 5, 6, 6])
        for individual in pop:
            self.assertEqual(individual.evalScore, weightedEval(individual.evalParts, data))

class TestIncrementalEval(unittest.TestCase):
    """evaluateMutation must equal a full Eval for every mutation of every individual."""

    def assertAllMutationsMatch(self, data: InputData, pop, pools):
        checked = 0
        for parent in pop:
            for course in data.courses:
                for gene in pools[course.code].genes:
                    if gene == parent.getGene(course):
                        continue
                    genes = dict(parent.courseGenes)
                    genes[course.code] = gene
                    child = Individual(genes, data)
                    evaluateMutation(parent, child, course, data)
                    self.assertEqual(child.evalParts, evaluateParts(child.fullSchedule, data))
                    self.assertEqual(child.evalScore, evaluateSchedule(child.fullSchedule, data))
                    checked += 1
        self.assertGreater(checked, 0)

    def runOn(self, data: InputData, weights=(1, 2, 3, 4), penalties=(2, 3, 4, 5), size=10):
        data.setWeights(*weights)
        data.setPenalties(*penalties)
        pools = buildGenePools(data, random.Random(1))
        pop = initializePopulation(data, pools, size, random.Random(1))
        self.assertAllMutationsMatch(data, pop, pools)

    def testProposalExample(self):
        self.runOn(prepared(loadInput("proposalExample.txt")))

    def testShortExample(self):
        self.runOn(prepared(loadInput("shortExample.txt")))

    def testPairsAndSections(self):
        self.runOn(prepared(parseText(PAIR_INPUT)))
        self.runOn(prepared(parseText(SECTIONS_INPUT)))

    def testGeneratedInstance(self):
        data = prepared(parseText(generateInstanceText(7, 25)))
        data.setWeights(1, 2, 3, 4)
        data.setPenalties(2, 3, 4, 5)
        pools = buildGenePools(data, random.Random(7))
        pop = initializePopulation(data, pools, 3, random.Random(7))
        rng = random.Random(7)
        # Mutations whose child is valid (as a real mutation would be) and invalid ones alike must match
        for parent in pop:
            for _ in range(40):
                course = rng.choice(data.courses)
                gene = pools[course.code].sampleGene(rng, exclude=parent.getGene(course))
                if gene is None:
                    continue
                genes = dict(parent.courseGenes)
                genes[course.code] = gene
                child = Individual(genes, data)
                evaluateMutation(parent, child, course, data)
                self.assertEqual(child.evalScore, referenceEval(child.fullSchedule, data))

if __name__ == "__main__":
    unittest.main()
