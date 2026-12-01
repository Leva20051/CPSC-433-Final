"""
Unit tests for population.py: gene pools (F_c), Individuals (facts), and the start population pop_0.

The tests first build single facts and check them against Constr_global and the independent reference
checker, then build whole populations and check that every individual in them is valid and different.

Test data: proposalExample.txt (the proposal's trace instance, 5 valid individuals), shortExample.txt
(the instructor's sample, 2 valid individuals), small inputs built inline, and random instances from
instanceGenerator.py with 25 to 120 courses (about 100 to 540 items).

Edge cases covered:
- F_c listed once (few combinations) and built on demand (listLimit 0) give the same genes
- Genes built on demand: every gene of F_c is eventually produced, each one passes Constr_local, and a
  random gene built against other courses keeps Constr_global true
- sampleGene: never returns the excluded gene, is roughly uniform over F_c - {I[c]}, and returns None
  when F_c holds only the excluded gene
- A course with no valid gene (partassign to an unwanted slot) raises NoValidScheduleError
- The gene search gives up after its placement limit
- Gene pools built on demand are never wrongly reported as empty: on a generated instance where one random
  search used to give up (seed 1 raised NoValidScheduleError), no seed raises it, and every such course is
  found non-empty; hard items are placed first
- Individuals: schedule built from the genes, slot counts, equality by schedule (not by object), and
  increasing creation order
- Facts: every individual the generator builds is valid, only valid individuals are ever built, every
  valid individual of the proposal example can be reached, and a dead end returns None
- Course order: most restricted item first (partially assigned courses first), then notcompatible count
- pop_0: no duplicates, size capped by P_0 and by the number of valid individuals, the attempt limit and
  the time limit stop the generator, and the same seed gives the same population
"""

import collections
import random
import time
import unittest

import testUtils
from testUtils import buildInputText, loadInput, parseText
from instanceGenerator import generateInstanceText
from referenceChecker import referenceConstr, scheduleKey, validSchedules
from parser import LECTURE, InputData
from constraints import SlotUsage, buildAllowedSlots, checkConstr, checkGlobalConstraints, checkLocalConstraints
import population
from population import (GenePool, Individual, NoValidScheduleError, buildGenePools, buildIndividual,
                        generateCourseGenes, initializePopulation, orderCourses, randomGene)

def prepared(data: InputData) -> InputData:
    buildAllowedSlots(data)
    return data

def geneKey(gene) -> frozenset:
    return frozenset((item.name, slot.name) for item, slot in gene.items())

class TestGenePools(unittest.TestCase):

    def testListedPools(self):
        data = prepared(loadInput("proposalExample.txt"))
        pools = buildGenePools(data, random.Random(1))
        self.assertEqual({code: len(pool.genes) for code, pool in pools.items()},
                         {"CPSC 231": 4, "CPSC 251": 3, "SENG 300": 2})
        self.assertTrue(all(pool.isListed() for pool in pools.values()))
        self.assertEqual(pools["CPSC 231"].combinations, 6)

    def testGenesPassLocalConstraints(self):
        data = prepared(loadInput("shortExample.txt"))
        for course in data.courses:
            for gene in generateCourseGenes(course, data):
                self.assertTrue(checkLocalConstraints(course, gene, data))
                self.assertEqual(set(gene), set(course.getAllItems()))

    def testOnDemandProducesAllGenes(self):
        data = prepared(loadInput("shortExample.txt"))
        course = data.getCourse("SENG 300")
        listed = {geneKey(gene) for gene in GenePool(course, data).genes}
        onDemand = GenePool(course, data, listLimit=0)
        self.assertFalse(onDemand.isListed())
        rng = random.Random(3)
        produced = set()
        for _ in range(300):
            gene = onDemand.sampleGene(rng)
            self.assertTrue(checkLocalConstraints(course, gene, data))
            produced.add(geneKey(gene))
        self.assertEqual(produced, listed)
        self.assertEqual(len(listed), 7)

    def testSampleGeneExcludesCurrentAndIsUniform(self):
        data = prepared(loadInput("shortExample.txt"))
        pool = GenePool(data.getCourse("SENG 300"), data)
        current = pool.genes[0]
        counts = collections.Counter()
        rng = random.Random(5)
        for _ in range(6000):
            gene = pool.sampleGene(rng, exclude=current)
            self.assertNotEqual(gene, current)
            counts[geneKey(gene)] += 1
        # Six other genes, each drawn about 1000 times
        self.assertEqual(len(counts), 6)
        self.assertTrue(all(800 < count < 1200 for count in counts.values()), counts)

    def testSampleGeneWithSingleGene(self):
        data = prepared(loadInput("shortExample.txt"))
        pool = GenePool(data.getCourse("DATA 201"), data)
        self.assertEqual(len(pool.genes), 1)
        self.assertIsNone(pool.sampleGene(random.Random(1), exclude=pool.genes[0]))
        self.assertEqual(pool.sampleGene(random.Random(1)), pool.genes[0])
        onDemand = GenePool(data.getCourse("DATA 201"), data, listLimit=0)
        self.assertIsNone(onDemand.sampleGene(random.Random(1), exclude=pool.genes[0]))

    def testNoValidGene(self):
        data = prepared(parseText(buildInputText(lectureSlots="MO, 8:00, 2, 0, 0\nMO, 9:00, 2, 0, 0",
                                                 lectures="CPSC 231 LEC 01, false\nCPSC 233 LEC 01, false",
                                                 unwanted="CPSC 231 LEC 01, MO, 8:00",
                                                 partialAssignments="CPSC 231 LEC 01, MO, 8:00")))
        with self.assertRaises(NoValidScheduleError):
            buildGenePools(data, random.Random(1))
        with self.assertRaises(NoValidScheduleError):
            buildGenePools(data, random.Random(1), listLimit=0)
        self.assertIsNone(GenePool(data.getCourse("CPSC 231"), data).sampleGene(random.Random(1)))
        self.assertIsNone(GenePool(data.getCourse("CPSC 231"), data, listLimit=0).sampleGene(random.Random(1)))

    def testRandomGeneAgainstOtherCourses(self):
        data = prepared(loadInput("shortExample.txt"))
        seng = data.getCourse("SENG 300")
        # With CPSC 231 LEC 01 in MO 9:00 and LEC 02 in TU 9:30, SENG 300 LEC 01 only fits MO 8:00
        others = {data.getItem("CPSC 231 LEC 01"): data.getSlot(LECTURE, "MO", 540),
                  data.getItem("CPSC 231 LEC 02"): data.getSlot(LECTURE, "TU", 570)}
        rng = random.Random(2)
        for _ in range(50):
            gene = randomGene(seng, data, rng, others, SlotUsage.fromSchedule(others))
            schedule = dict(others)
            schedule.update(gene)
            self.assertTrue(checkGlobalConstraints(schedule, data))
            self.assertEqual(gene[data.getItem("SENG 300 LEC 01")].name, "MO 8:00")

    def testSearchLimit(self):
        data = prepared(loadInput("shortExample.txt"))
        self.assertIsNone(randomGene(data.getCourse("CPSC 231"), data, random.Random(1), searchLimit=1))

class TestIndividual(unittest.TestCase):

    def setUp(self):
        self.data = prepared(loadInput("proposalExample.txt"))
        self.pools = buildGenePools(self.data, random.Random(1))

    def makeIndividual(self, indices):
        genes = {code: self.pools[code].genes[index] for code, index in zip(["CPSC 231", "CPSC 251", "SENG 300"], indices)}
        return Individual(genes, self.data)

    def testScheduleAndUsage(self):
        individual = self.makeIndividual([0, 0, 0])
        self.assertEqual(len(individual.fullSchedule), 4)
        self.assertEqual(sum(individual.usage.total.values()), 4)
        course = self.data.getCourse("CPSC 251")
        self.assertIs(individual.getGene(course), self.pools["CPSC 251"].genes[0])

    def testEqualityAndCreationOrder(self):
        first, second, other = self.makeIndividual([1, 2, 0]), self.makeIndividual([1, 2, 0]), self.makeIndividual([0, 2, 0])
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))
        self.assertNotEqual(first, other)
        self.assertLess(first.createdAt, second.createdAt)
        self.assertLess(second.createdAt, other.createdAt)
        self.assertIsNone(first.evalScore)

class TestFacts(unittest.TestCase):
    """Single individuals built by the generator, checked against Constr_global and the reference checker."""

    def assertOnlyValidFacts(self, data: InputData, attempts: int, expectAll: bool):
        pools = buildGenePools(data, random.Random(1))
        order = orderCourses(data, pools)
        validKeys = {scheduleKey(assign) for assign in validSchedules(data)}
        rng = random.Random(11)
        built = set()
        for _ in range(attempts):
            individual = buildIndividual(order, pools, data, rng)
            if individual is None:
                continue
            self.assertTrue(checkGlobalConstraints(individual.fullSchedule, data))
            self.assertTrue(checkConstr(individual.fullSchedule, data))
            self.assertTrue(referenceConstr(individual.fullSchedule, data))
            built.add(scheduleKey(individual.fullSchedule))
        self.assertTrue(built <= validKeys)
        if expectAll:
            self.assertEqual(built, validKeys)
        return built

    def testProposalExampleReachesAllFive(self):
        built = self.assertOnlyValidFacts(prepared(loadInput("proposalExample.txt")), 400, expectAll=True)
        self.assertEqual(len(built), 5)

    def testShortExample(self):
        built = self.assertOnlyValidFacts(prepared(loadInput("shortExample.txt")), 100, expectAll=True)
        self.assertEqual(len(built), 2)

    def testGeneratedInstances(self):
        for seed, courseCount in [(2, 25), (3, 60), (4, 120)]:
            data = prepared(parseText(generateInstanceText(seed, courseCount)))
            pools = buildGenePools(data, random.Random(seed))
            order = orderCourses(data, pools)
            rng = random.Random(seed)
            built = 0
            for _ in range(20):
                individual = buildIndividual(order, pools, data, rng)
                if individual is not None:
                    self.assertTrue(referenceConstr(individual.fullSchedule, data))
                    built += 1
            self.assertGreater(built, 0)

    def testDeadEndReturnsNone(self):
        # Placing SENG 300 first lets it take a slot CPSC 231 or DATA 201 needs, so most attempts dead-end
        data = prepared(loadInput("shortExample.txt"))
        pools = buildGenePools(data, random.Random(1))
        badOrder = [data.getCourse("SENG 300"), data.getCourse("CPSC 231"), data.getCourse("DATA 201")]
        rng = random.Random(4)
        results = [buildIndividual(badOrder, pools, data, rng) for _ in range(60)]
        self.assertIn(None, results)
        self.assertTrue(any(individual is not None for individual in results))
        for individual in results:
            if individual is not None:
                self.assertTrue(referenceConstr(individual.fullSchedule, data))

class TestCourseOrder(unittest.TestCase):

    def testMostConstrainedFirst(self):
        data = prepared(loadInput("shortExample.txt"))
        order = [course.code for course in orderCourses(data, buildGenePools(data, random.Random(1)))]
        # DATA 201 is partially assigned (1 allowed slot), CPSC 231 has 2 allowed slots and SENG 300 has 3
        self.assertEqual(order, ["DATA 201", "CPSC 231", "SENG 300"])

    def testNotCompatibleBreaksTies(self):
        data = prepared(parseText(buildInputText(lectureSlots="MO, 8:00, 3, 0, 0\nMO, 9:00, 3, 0, 0",
                                                 lectures="CPSC 231 LEC 01, false\nCPSC 233 LEC 01, false\nSENG 300 LEC 01, false",
                                                 notCompatible="SENG 300 LEC 01, CPSC 233 LEC 01")))
        order = [course.code for course in orderCourses(data, buildGenePools(data, random.Random(1)))]
        self.assertEqual(order[-1], "CPSC 231")

class TestStartPopulation(unittest.TestCase):
    """Whole populations: every individual valid, no duplicates, and the limits respected."""

    def assertValidPopulation(self, data: InputData, pop):
        self.assertEqual(len({individual.key for individual in pop}), len(pop))
        for individual in pop:
            self.assertTrue(checkConstr(individual.fullSchedule, data))
            self.assertTrue(referenceConstr(individual.fullSchedule, data))
            self.assertEqual(individual.usage.total, SlotUsage.fromSchedule(individual.fullSchedule).total)
            self.assertIsNotNone(individual.evalScore)

    def testProposalExample(self):
        data = prepared(loadInput("proposalExample.txt"))
        pools = buildGenePools(data, random.Random(1))
        pop = initializePopulation(data, pools, 3, random.Random(1))
        self.assertEqual(len(pop), 3)
        self.assertValidPopulation(data, pop)
        # Asking for more individuals than exist gives all five valid ones
        pop = initializePopulation(data, pools, 10, random.Random(1))
        self.assertEqual(len(pop), 5)
        self.assertValidPopulation(data, pop)

    def testShortExample(self):
        data = prepared(loadInput("shortExample.txt"))
        pop = initializePopulation(data, buildGenePools(data, random.Random(1)), 20, random.Random(1))
        self.assertEqual(len(pop), 2)
        self.assertValidPopulation(data, pop)

    def testOnDemandPools(self):
        data = prepared(loadInput("proposalExample.txt"))
        pools = buildGenePools(data, random.Random(1), listLimit=0)
        pop = initializePopulation(data, pools, 10, random.Random(1))
        self.assertEqual(len(pop), 5)
        self.assertValidPopulation(data, pop)

    def testGeneratedInstances(self):
        for seed, courseCount in [(2, 25), (3, 60), (5, 120)]:
            data = prepared(parseText(generateInstanceText(seed, courseCount)))
            pop = initializePopulation(data, buildGenePools(data, random.Random(seed)), 15, random.Random(seed), timeLimit=20)
            self.assertEqual(len(pop), 15)
            self.assertValidPopulation(data, pop)

    def testAttemptLimit(self):
        data = prepared(loadInput("proposalExample.txt"))
        pop = initializePopulation(data, buildGenePools(data, random.Random(1)), 5, random.Random(1), maxAttempts=1)
        self.assertLessEqual(len(pop), 1)

    def testTimeLimit(self):
        data = prepared(parseText(generateInstanceText(5, 120)))
        pools = buildGenePools(data, random.Random(1))
        start = time.time()
        pop = initializePopulation(data, pools, 100000, random.Random(1), timeLimit=0.3)
        self.assertLess(time.time() - start, 2)
        self.assertLess(len(pop), 100000)

    def testSameSeedSamePopulation(self):
        data = prepared(loadInput("proposalExample.txt"))
        pools = buildGenePools(data, random.Random(1))
        first = [individual.key for individual in initializePopulation(data, pools, 4, random.Random(42))]
        second = [individual.key for individual in initializePopulation(data, pools, 4, random.Random(42))]
        self.assertEqual(first, second)

class TestGenePoolsNotWronglyEmpty(unittest.TestCase):
    """Regression tests: a course built on demand that has genes must not stop the search with 'no valid schedule'."""

    def setUp(self):
        # Generator seed 20 with 120 courses: before the fix, buildGenePools with seed 1 raised NoValidScheduleError
        self.data = prepared(parseText(generateInstanceText(20, 120)))

    def testNoSeedRaises(self):
        for seed in range(20):
            buildGenePools(self.data, random.Random(seed))

    def testCoursesBuiltOnDemandAreNotEmpty(self):
        onDemand = [course for course in self.data.courses if not GenePool(course, self.data).isListed()]
        self.assertTrue(onDemand)
        for course in onDemand:
            pool = GenePool(course, self.data)
            for seed in range(5):
                self.assertFalse(pool.isEmpty(random.Random(seed)), course.code)

    def testMostConstrainedItemFirst(self):
        # A course whose tutorial has one allowed slot: the tutorial is always placed first
        data = prepared(parseText(buildInputText(
            lectureSlots="MO, 8:00, 2, 0, 0\nMO, 9:00, 2, 0, 0\nTU, 8:00, 2, 0, 0",
            tutorialSlots="MO, 10:00, 2, 0, 0\nTU, 10:00, 2, 0, 0",
            lectures="CPSC 231 LEC 01, false", tutorials="CPSC 231 LEC 01 TUT 01, false",
            unwanted="CPSC 231 LEC 01 TUT 01, TU, 10:00")))
        course = data.getCourse("CPSC 231")
        tutorial = data.getItem("CPSC 231 LEC 01 TUT 01")
        for seed in range(10):
            gene = randomGene(course, data, random.Random(seed))
            self.assertEqual(next(iter(gene)), tutorial)

if __name__ == "__main__":
    unittest.main()
