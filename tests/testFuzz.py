"""
Randomized differential tests on tiny inputs from fuzzInstances.py (at most 6 items). Every schedule of each input
is enumerated, so the implementation is compared with the independent reference checker on all of them, and the
search is compared with the brute-force optimum. The seeds are fixed, so a failure is repeatable: the failing seed
is in the message, and randomSmallInstance(seed) rebuilds the input.

Properties checked on every instance:
- checkConstr equals referenceConstr on every schedule
- every valid schedule's genes are in the listed gene sets F_c (completeness), and every listed gene passes Constr_local
- evaluateSchedule equals referenceEval on every valid schedule, for random weights and penalties, and scales
  linearly with the weights
- the search raises NoValidScheduleError exactly when there is no valid schedule; otherwise pop_0 and the result hold
  only valid schedules, the result is never worse than the best of pop_0, and it is at least the brute-force optimum
- with P_max above the number of valid schedules the search finds the brute-force optimum
- the incremental Eval of a mutation equals the full Eval, also for two-course mutations

Also covered here: operator edge cases of genetic.py (duplicate parents with different objects, Delete with
P_max = 1, a course without any blocking course, tier weights).
"""

import random
import unittest

import testUtils
from testUtils import buildInputText, parseText
from fuzzInstances import randomSmallInstance
from referenceChecker import allSchedules, bruteForceOptimum, referenceConstr, referenceEval, scheduleKey, validSchedules
from parser import InputData
from constraints import buildAllowedSlots, checkConstr, checkLocalConstraints, courseGenes
from population import Individual, NoValidScheduleError, buildGenePools, initializePopulation
from evaluator import evaluateIndividual, evaluateMutation, evaluateSchedule
from genetic import (CROSSOVER, DELETE, MUTATION, TIER_WEIGHTS, Environment, blockingCourses, crossover, deleteWorst,
                     fSelect, mutateTwo, numberOfTiers, sampleTwoCourseRule)
from main import SearchSettings, runSearch

SEEDS = range(40)

def instance(seed: int) -> InputData:
    data = parseText(randomSmallInstance(seed))
    buildAllowedSlots(data)
    return data

def randomWeights(rng: random.Random):
    return [rng.randint(0, 5) for _ in range(4)], [rng.randint(0, 9) for _ in range(4)]

class TestConstraintsAgainstReference(unittest.TestCase):

    def testConstrOnEverySchedule(self):
        for seed in SEEDS:
            data = instance(seed)
            for assign in allSchedules(data):
                self.assertEqual(checkConstr(assign, data), referenceConstr(assign, data), f"seed {seed}")

    def testGenePoolsAreSoundAndComplete(self):
        for seed in SEEDS:
            data = instance(seed)
            valid = validSchedules(data)
            if not valid:
                continue
            pools = buildGenePools(data, random.Random(seed))
            for course in data.courses:
                listed = {frozenset((item.name, slot.name) for item, slot in gene.items()) for gene in pools[course.code].genes}
                for gene in pools[course.code].genes:
                    self.assertTrue(checkLocalConstraints(course, gene, data), f"seed {seed}")
                for assign in valid:
                    projected = frozenset((item.name, slot.name) for item, slot in assign.items() if item.courseCode == course.code)
                    self.assertIn(projected, listed, f"seed {seed}, {course.code}")

    def testGenePoolOnDemandNeverMissesAValidInstance(self):
        # Pools built on demand (listLimit 0) must not report 'no valid schedule' when one exists
        for seed in SEEDS:
            data = instance(seed)
            if validSchedules(data):
                buildGenePools(data, random.Random(seed), listLimit=0)

class TestEvalAgainstReference(unittest.TestCase):

    def testEvalOfEveryValidSchedule(self):
        for seed in SEEDS:
            data = instance(seed)
            weights, penalties = randomWeights(random.Random(seed))
            data.setWeights(*weights)
            data.setPenalties(*penalties)
            for assign in validSchedules(data):
                self.assertEqual(evaluateSchedule(assign, data), referenceEval(assign, data), f"seed {seed}")

    def testWeightsScaleLinearly(self):
        for seed in range(15):
            data = instance(seed)
            for assign in validSchedules(data)[:20]:
                data.setWeights(1, 2, 3, 4)
                base = evaluateSchedule(assign, data)
                data.setWeights(5, 10, 15, 20)
                self.assertEqual(evaluateSchedule(assign, data), 5 * base)
                data.setWeights(0, 0, 0, 0)
                self.assertEqual(evaluateSchedule(assign, data), 0)

    def testEvalAgainstReferenceForSeveralPenaltySettings(self):
        # Eval is not linear in the penalties (the preference term has none), so compare with the reference instead
        for seed in range(15):
            data = instance(seed)
            for penalties in [(1, 2, 3, 4), (3, 6, 9, 12), (0, 0, 0, 0), (7, 0, 0, 1)]:
                data.setWeights(2, 1, 3, 1)
                data.setPenalties(*penalties)
                for assign in validSchedules(data)[:20]:
                    self.assertEqual(evaluateSchedule(assign, data), referenceEval(assign, data), f"seed {seed}")

    def testIncrementalEvalOfOneAndTwoCourseMutations(self):
        for seed in SEEDS:
            data = instance(seed)
            valid = validSchedules(data)
            if len(valid) < 2:
                continue
            weights, penalties = randomWeights(random.Random(seed))
            data.setWeights(*weights)
            data.setPenalties(*penalties)
            parents = [Individual(courseGenes(assign, data), data) for assign in valid[:4]]
            for parent in parents:
                evaluateIndividual(parent, data)
            for parent in parents:
                for other in valid[:10]:
                    for course in data.courses:
                        genes = dict(parent.courseGenes)
                        genes[course.code] = courseGenes(other, data)[course.code]
                        child = Individual(genes, data)
                        evaluateMutation(parent, child, course, data)
                        self.assertEqual(child.evalScore, evaluateSchedule(child.fullSchedule, data), f"seed {seed}")
                    if len(data.courses) >= 2:
                        first, second = data.courses[0], data.courses[1]
                        othersGenes = courseGenes(other, data)
                        child = mutateTwo(parent, first, othersGenes[first.code], second, othersGenes[second.code], data)
                        if child is not None:
                            self.assertEqual(child.evalScore, evaluateSchedule(child.fullSchedule, data), f"seed {seed}")
                            self.assertTrue(referenceConstr(child.fullSchedule, data))

class TestSearchAgainstBruteForce(unittest.TestCase):

    def search(self, data, seed, populationMax=50):
        return runSearch(data, SearchSettings(seed=seed, populationMax=populationMax, timeLimit=10, stallSteps=300))

    def testNoValidScheduleIffSearchRaises(self):
        for seed in SEEDS:
            data = instance(seed)
            if validSchedules(data):
                self.search(data, seed)
            else:
                with self.assertRaises(NoValidScheduleError, msg=f"seed {seed}"):
                    self.search(data, seed)

    def testStartPopulationAndResultAreValid(self):
        for seed in SEEDS:
            data = instance(seed)
            valid = {scheduleKey(assign) for assign in validSchedules(data)}
            if not valid:
                continue
            weights, penalties = randomWeights(random.Random(seed))
            data.setWeights(*weights)
            data.setPenalties(*penalties)
            result = self.search(data, seed)
            for individual in result.population:
                self.assertIn(scheduleKey(individual.fullSchedule), valid, f"seed {seed}")
            best = result.best()
            self.assertLessEqual(best.evalScore, result.startEval, f"seed {seed}")
            self.assertEqual(best.evalScore, referenceEval(best.fullSchedule, data), f"seed {seed}")
            self.assertGreaterEqual(best.evalScore, bruteForceOptimum(data), f"seed {seed}")

    def testLargePopulationFindsTheOptimum(self):
        checked = 0
        for seed in SEEDS:
            data = instance(seed)
            valid = validSchedules(data)
            if not valid:
                continue
            weights, penalties = randomWeights(random.Random(seed + 1000))
            data.setWeights(*weights)
            data.setPenalties(*penalties)
            result = self.search(data, seed, populationMax=len(valid) + 10)
            self.assertEqual(result.best().evalScore, bruteForceOptimum(data), f"seed {seed}")
            checked += 1
        self.assertGreater(checked, 10)

    def testSmallPopulationNeverBreaksValidity(self):
        for seed in range(20):
            data = instance(seed)
            valid = {scheduleKey(assign) for assign in validSchedules(data)}
            if not valid:
                continue
            for populationMax in (1, 2):
                result = self.search(data, seed, populationMax=populationMax)
                self.assertLessEqual(len(result.population), populationMax + 1)
                for individual in result.population:
                    self.assertIn(scheduleKey(individual.fullSchedule), valid)

class TestOperatorEdges(unittest.TestCase):

    def setUp(self):
        self.data = parseText(buildInputText(
            lectureSlots="MO, 8:00, 2, 0, 0\nMO, 9:00, 2, 0, 0", lectures="CPSC 231 LEC 01, false\nSENG 300 LEC 01, false",
            preferences="MO, 9:00, CPSC 231 LEC 01, 4"))
        buildAllowedSlots(self.data)
        self.pools = buildGenePools(self.data, random.Random(1))

    def individuals(self):
        """The 4 valid schedules of the instance as evaluated individuals, in creation order."""
        valid = validSchedules(self.data)
        self.assertEqual(len(valid), 4)
        result = []
        for assign in valid:
            individual = Individual(courseGenes(assign, self.data), self.data)
            evaluateIndividual(individual, self.data)
            result.append(individual)
        return result

    def testTierWeights(self):
        for k, weights in TIER_WEIGHTS.items():
            self.assertEqual(len(weights), k)
            self.assertAlmostEqual(sum(weights), 1.0)
            self.assertEqual(weights, sorted(weights, reverse=True))
            self.assertEqual(len(set(weights)), k)

    def testNumberOfTiersNeverDecreases(self):
        values = [numberOfTiers(size) for size in range(1, 200)]
        self.assertEqual(values, sorted(values))
        self.assertEqual((min(values), max(values)), (2, 4))
        self.assertIn(numberOfTiers(1), TIER_WEIGHTS)

    def testCrossoverOfTwoObjectsWithTheSameSchedule(self):
        first = self.individuals()[0]
        twin = Individual(dict(first.courseGenes), self.data)
        evaluateIndividual(twin, self.data)
        self.assertEqual(first, twin)
        self.assertIsNot(first, twin)
        codes = [course.code for course in self.data.courses]
        self.assertIsNone(crossover(first, twin, dict.fromkeys(codes, True), self.data))

    def testDeleteChoosesTheWorstWhenPopulationExceedsOne(self):
        pop = self.individuals()[:2]
        rule = fSelect(pop, Environment(1, MUTATION, random.Random(1)), self.data, self.pools, 1, 3, 20)
        self.assertEqual(rule.kind, DELETE)
        self.assertIs(rule.parents[0], deleteWorst(pop).parents[0])
        self.assertEqual(rule.parents[0].evalScore, max(individual.evalScore for individual in pop))

    def testTwoCourseRuleNeedsABlockingCourse(self):
        # With two lectures in two different slots of capacity 2, no new gene of one course is blocked by the other
        individual = self.individuals()[0]
        course = self.data.courses[0]
        gene = self.pools[course.code].genes[0]
        self.assertEqual(blockingCourses(individual, course, gene, self.data) == [], not any(
            item.courseCode != course.code and slot in set(gene.values()) for item, slot in individual.fullSchedule.items()))

    def testTwoCourseRuleOnSingleCourseInstance(self):
        data = parseText(buildInputText(lectureSlots="MO, 8:00, 1, 0, 0\nMO, 9:00, 1, 0, 0", lectures="CPSC 231 LEC 01, false"))
        buildAllowedSlots(data)
        pools = buildGenePools(data, random.Random(1))
        individual = Individual({"CPSC 231": pools["CPSC 231"].genes[0]}, data)
        evaluateIndividual(individual, data)
        for seed in range(10):
            self.assertIsNone(sampleTwoCourseRule(individual, data.courses[0], data, pools, random.Random(seed), 5, {individual}))

if __name__ == "__main__":
    unittest.main()
