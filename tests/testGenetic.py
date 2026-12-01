"""
Unit tests for genetic.py: the environment, rank and tiers, the Mutation, Crossover and Delete operators,
f_wert, f_select and the control step K_set.

Sample populations (tests/data/samplePopulations.json, loaded by samplePopulations.py) are built around the
edge cases of each operator; each one is described in the JSON file. The proposal group reproduces the
proposal's search trace (2.3) step by step.

Edge cases covered:
- k for population sizes 1 to 100; tiers of the trace population; a single individual falls in tier 2
  (tier 1 is empty); Eval ties ranked by creation time
- drawEnvironment: tau follows w_1..w_k for the current k, op follows p_m
- Mutation: a valid new child, a child that breaks Constr_global (None), the same gene (None), a course
  with only one gene (no rule), the child's Eval updated incrementally, and the parent left unchanged
- Crossover: a valid child, invalid children, a child equal to a parent, the same parent twice (None),
  and the parents left unchanged
- Delete: removes the worst individual, breaks Eval ties by creation time, never removes the best
- f_wert: every value 0 to 3 on rules built by hand (op mismatch, parent outside the drawn tier, population
  over P_max, duplicate child, Delete of a non-worst individual)
- f_select: the trace steps (step 1 gives I4, step 2 deletes I3, step 3 falls back to I3), Delete always
  chosen over P_max, an empty drawn tier, and None when no new valid child exists (both short schedules,
  all five proposal individuals, an isolated individual)
- The control over many steps: every individual stays valid, |pop| stays at most P_max + 1, the best Eval
  never gets worse, and, as the proposal's trace shows, I5 is never reached from the trace start population
"""

import collections
import random
import unittest

import testUtils
from testUtils import parseText
from instanceGenerator import generateInstanceText
from referenceChecker import referenceConstr, referenceEval
from samplePopulations import loadGroup, loadPopulation, makeIndividual
from constraints import buildAllowedSlots, checkConstr
from population import Individual, buildGenePools, initializePopulation
from evaluator import evaluateSchedule
from evaluator import coursePenalty
from genetic import (CROSSOVER, DELETE, MUTATION, TIER_WEIGHTS, WERT_DELETE_WORST, WERT_DRAWN_TIER, WERT_FALLBACK,
                     WERT_OTHER, Environment, Rule, computeTiers, controlStep, crossover, deleteWorst,
                     drawEnvironment, fSelect, fWert, mutate, numberOfTiers, rank, rankPopulation, sampleRule,
                     chooseCourse, mutateTwo, blockingCourses)

def genesOf(individual: Individual) -> dict:
    return {code: dict(gene) for code, gene in individual.courseGenes.items()}

def proposalGenePools(data):
    return buildGenePools(data, random.Random(1))

class TestRankAndTiers(unittest.TestCase):

    def testNumberOfTiers(self):
        self.assertEqual([numberOfTiers(size) for size in [1, 9, 10, 19, 20, 29, 30, 100]], [2, 2, 2, 2, 3, 3, 4, 4])

    def testTraceTiers(self):
        data, pop, byName = loadPopulation("proposal", "traceStart")
        tiers = computeTiers(pop, numberOfTiers(len(pop)))
        self.assertEqual(tiers, {byName["I2"]: 1, byName["I1"]: 2, byName["I3"]: 2})
        self.assertEqual([rank(byName[name], pop) for name in ["I2", "I1", "I3"]], [1, 2, 3])

    def testTiesByCreationTime(self):
        data, pop, byName = loadPopulation("proposal", "traceOverLimit")
        # I1 and I3 both have Eval 6; I1 was created first
        self.assertEqual(rankPopulation(pop), [byName["I2"], byName["I4"], byName["I1"], byName["I3"]])

    def testSingleIndividualIsTier2(self):
        data, pop, byName = loadPopulation("proposal", "singleBreeder")
        self.assertEqual(computeTiers(pop, 2), {byName["I3"]: 2})

    def testFourTiers(self):
        data = loadGroup("proposal")
        pop = [makeIndividual("proposal", name, data) for name in ["I1", "I2", "I3", "I4", "I5"]]
        tiers = computeTiers(pop, 4)
        self.assertEqual(sorted(tiers.values()), [1, 2, 3, 4, 4])

class TestEnvironment(unittest.TestCase):

    def testDistribution(self):
        rng = random.Random(9)
        for popSize, k in [(3, 2), (25, 3), (60, 4)]:
            draws = [drawEnvironment(popSize, rng, 0.3) for _ in range(20000)]
            counts = collections.Counter(env.tau for env in draws)
            self.assertEqual(set(counts), set(range(1, k + 1)))
            for tier, weight in enumerate(TIER_WEIGHTS[k], start=1):
                self.assertAlmostEqual(counts[tier] / len(draws), weight, delta=0.02)
            mutations = sum(env.op == MUTATION for env in draws)
            self.assertAlmostEqual(mutations / len(draws), 0.3, delta=0.02)
            self.assertIs(draws[0].rng, rng)

class TestMutation(unittest.TestCase):

    def setUp(self):
        self.data, self.pop, self.byName = loadPopulation("proposal", "traceStart")
        self.pools = proposalGenePools(self.data)
        self.cpsc231 = self.data.getCourse("CPSC 231")
        self.gene = {code: {frozenset((item.name, slot.name) for item, slot in gene.items()): gene
                            for gene in pool.genes} for code, pool in self.pools.items()}

    def geneOf(self, individualName: str):
        return makeIndividual("proposal", individualName, self.data).getGene(self.cpsc231)

    def testValidChild(self):
        parent = self.byName["I3"]
        before = genesOf(parent)
        child = mutate(parent, self.cpsc231, self.geneOf("I4"), self.data)
        self.assertEqual(child, makeIndividual("proposal", "I4", self.data))
        self.assertEqual(child.evalScore, 5)
        self.assertEqual(child.evalScore, evaluateSchedule(child.fullSchedule, self.data))
        self.assertTrue(checkConstr(child.fullSchedule, self.data))
        # The parent is not changed
        self.assertEqual(genesOf(parent), before)
        self.assertEqual(parent.evalScore, 6)
        self.assertNotEqual(child.usage.total, parent.usage.total)

    def testInvalidChild(self):
        # I3 with CPSC 231 from I1 puts CPSC 231 LEC 01 and CPSC 251 LEC 01 both in MO 8:00 (notcompatible)
        self.assertIsNone(mutate(self.byName["I3"], self.cpsc231, self.geneOf("I1"), self.data))

    def testSameGene(self):
        parent = self.byName["I3"]
        self.assertIsNone(mutate(parent, self.cpsc231, parent.getGene(self.cpsc231), self.data))

    def testOptimumHasNoValidMutation(self):
        data, pop, byName = loadPopulation("proposal", "optimumIsolated")
        isolated = byName["I5"]
        pools = proposalGenePools(data)
        for course in data.courses:
            for gene in pools[course.code].genes:
                self.assertIsNone(mutate(isolated, course, gene, data))

    def testCourseWithOneGene(self):
        data, pop, byName = loadPopulation("short", "onlyA")
        pools = buildGenePools(data, random.Random(1))
        data201 = data.getCourse("DATA 201")
        self.assertIsNone(pools["DATA 201"].sampleGene(random.Random(1), exclude=byName["A"].getGene(data201)))
        # Mutating CPSC 231 instead gives the other schedule B
        cpsc231 = data.getCourse("CPSC 231")
        other = pools["CPSC 231"].sampleGene(random.Random(1), exclude=byName["A"].getGene(cpsc231))
        self.assertEqual(mutate(byName["A"], cpsc231, other, data).evalScore, 12)

class TestCrossover(unittest.TestCase):

    def setUp(self):
        self.data, self.pop, self.byName = loadPopulation("proposal", "traceStuck")
        self.codes = [course.code for course in self.data.courses]

    def takeFromA(self, flags):
        return dict(zip(self.codes, flags))

    def testInvalidChildren(self):
        i4, i1 = self.byName["I4"], self.byName["I1"]
        # The trace's step 3: (g1, h1, k2) and (g3, h2, k2) break notcompatible / lecturemax
        self.assertIsNone(crossover(i4, i1, self.takeFromA([False, True, True]), self.data))
        self.assertIsNone(crossover(i4, i1, self.takeFromA([True, False, True]), self.data))

    def testChildEqualToParent(self):
        i4, i1 = self.byName["I4"], self.byName["I1"]
        child = crossover(i4, i1, self.takeFromA([True, True, False]), self.data)
        self.assertEqual(child, i4)                # both parents share SENG 300's gene
        self.assertEqual(child.evalScore, i4.evalScore)

    def testChildrenOfProposalIndividuals(self):
        data, pop, byName = loadPopulation("proposal", "allValid")
        before = genesOf(byName["I3"])
        # I5 = (g4, h1, k1) and I3 = (g2, h1, k2): (g4, h1, k2) and (g2, h1, k1) both put two lectures in a
        # slot with lecturemax 1. I3 and I4 = (g3, h1, k2) only differ in CPSC 231, so their children are parents
        self.assertIsNone(crossover(byName["I5"], byName["I3"], dict(zip(self.codes, [True, True, False])), data))
        self.assertIsNone(crossover(byName["I3"], byName["I5"], dict(zip(self.codes, [True, True, False])), data))
        child = crossover(byName["I3"], byName["I4"], dict(zip(self.codes, [False, True, True])), data)
        self.assertEqual(child, byName["I4"])
        child = crossover(byName["I4"], byName["I3"], dict(zip(self.codes, [False, True, True])), data)
        self.assertEqual(child, byName["I3"])
        self.assertEqual(genesOf(byName["I3"]), before)

    def testNewChildOnGeneratedInstance(self):
        data = parseText(generateInstanceText(3, 25))
        buildAllowedSlots(data)
        pop = initializePopulation(data, buildGenePools(data, random.Random(3)), 10, random.Random(3))
        rng = random.Random(3)
        made = 0
        for _ in range(200):
            a, b = rng.sample(pop, 2)
            child = crossover(a, b, {course.code: rng.random() < 0.5 for course in data.courses}, data)
            if child is not None:
                self.assertTrue(referenceConstr(child.fullSchedule, data))
                self.assertEqual(child.evalScore, referenceEval(child.fullSchedule, data))
                made += 1
        self.assertGreater(made, 0)

    def testSameParent(self):
        i4 = self.byName["I4"]
        self.assertIsNone(crossover(i4, i4, self.takeFromA([True, False, True]), self.data))

class TestDelete(unittest.TestCase):

    def testDeletesWorstWithTieBreak(self):
        data, pop, byName = loadPopulation("proposal", "traceOverLimit")
        rule = deleteWorst(pop)
        self.assertEqual(rule.kind, DELETE)
        self.assertIs(rule.parents[0], byName["I3"])
        nextPop = rule.apply(pop)
        self.assertEqual(nextPop, [byName["I1"], byName["I2"], byName["I4"]])
        self.assertIn(byName["I2"], nextPop)

    def testRepeatedDeleteKeepsBest(self):
        data, pop, byName = loadPopulation("proposal", "allValid")
        while len(pop) > 1:
            pop = deleteWorst(pop).apply(pop)
        self.assertEqual(pop, [byName["I5"]])

class TestFWert(unittest.TestCase):

    def setUp(self):
        self.data, self.pop, self.byName = loadPopulation("proposal", "traceStart")
        self.tiers = computeTiers(self.pop, 2)
        self.cpsc231 = self.data.getCourse("CPSC 231")
        i4 = makeIndividual("proposal", "I4", self.data)
        self.mutationRule = Rule(MUTATION, [self.byName["I3"]], mutate(self.byName["I3"], self.cpsc231, i4.getGene(self.cpsc231), self.data))

    def env(self, tau, op):
        return Environment(tau, op, random.Random(1))

    def testDrawnTier(self):
        self.assertEqual(fWert(self.mutationRule, self.pop, self.env(2, MUTATION), 3, self.tiers), WERT_DRAWN_TIER)

    def testFallbackValues(self):
        # Parent outside the drawn tier, operator not drawn, and population over P_max
        self.assertEqual(fWert(self.mutationRule, self.pop, self.env(1, MUTATION), 3, self.tiers), WERT_FALLBACK)
        self.assertEqual(fWert(self.mutationRule, self.pop, self.env(2, CROSSOVER), 3, self.tiers), WERT_FALLBACK)
        self.assertEqual(fWert(self.mutationRule, self.pop, self.env(2, MUTATION), 2, self.tiers), WERT_FALLBACK)

    def testCrossoverParentsInDifferentTiers(self):
        data, pop, byName = loadPopulation("proposal", "allValid")
        tiers = computeTiers(pop, 2)
        rule = Rule(CROSSOVER, [byName["I5"], byName["I1"]], makeIndividual("proposal", "I4", data))
        # I4 is already in pop, so value 3; a new child of parents in tiers 1 and 2 would be value 2
        self.assertEqual(fWert(rule, pop, self.env(1, CROSSOVER), 5, tiers), WERT_OTHER)
        newChild = Rule(CROSSOVER, [byName["I5"], byName["I1"]], makeIndividual("proposal", "I4", data))
        smaller = [individual for individual in pop if individual != byName["I4"]]
        self.assertEqual(fWert(newChild, smaller, self.env(1, CROSSOVER), 5, computeTiers(smaller, 2)), WERT_FALLBACK)

    def testDuplicateChild(self):
        data, pop, byName = loadPopulation("proposal", "duplicateChild")
        tiers = computeTiers(pop, 2)
        child = mutate(byName["I3"], data.getCourse("CPSC 231"), byName["I4"].getGene(data.getCourse("CPSC 231")), data)
        rule = Rule(MUTATION, [byName["I3"]], child)
        self.assertEqual(fWert(rule, pop, self.env(2, MUTATION), 3, tiers), WERT_OTHER)
        self.assertEqual(rule.apply(pop), pop)

    def testDeleteValues(self):
        data, pop, byName = loadPopulation("proposal", "traceOverLimit")
        tiers = computeTiers(pop, 2)
        env = self.env(1, MUTATION)
        self.assertEqual(fWert(Rule(DELETE, [byName["I3"]]), pop, env, 3, tiers), WERT_DELETE_WORST)
        self.assertEqual(fWert(Rule(DELETE, [byName["I1"]]), pop, env, 3, tiers), WERT_OTHER)
        self.assertEqual(fWert(Rule(DELETE, [byName["I3"]]), pop, env, 4, tiers), WERT_OTHER)

class TestFSelect(unittest.TestCase):
    """f_select on the trace populations and on populations where no rule can make a new child."""

    def select(self, group, population, tau, op, seed=1, populationMax=3, tries=3, fallbackTries=50):
        data, pop, byName = loadPopulation(group, population)
        pools = buildGenePools(data, random.Random(1))
        env = Environment(tau, op, random.Random(seed))
        return data, pop, byName, fSelect(pop, env, data, pools, populationMax, tries, fallbackTries)

    def testTraceStep1(self):
        # Whatever is sampled, the only new valid child of pop_0 is I4 (I3 mutated); with enough tries it is found
        for seed in range(10):
            data, pop, byName, rule = self.select("proposal", "traceStart", 2, MUTATION, seed, tries=30)
            self.assertEqual(rule.kind, MUTATION)
            self.assertEqual(rule.parents, [byName["I3"]])
            self.assertEqual(rule.child, makeIndividual("proposal", "I4", data))
            self.assertEqual(fWert(rule, pop, Environment(2, MUTATION, None), 3, computeTiers(pop, 2)), WERT_DRAWN_TIER)

    def testTraceStep2(self):
        data, pop, byName, rule = self.select("proposal", "traceOverLimit", 1, CROSSOVER)
        self.assertEqual((rule.kind, rule.parents), (DELETE, [byName["I3"]]))

    def testTraceStep3Fallback(self):
        for seed in range(10):
            # Only one of the 54 equally likely fallback samples (I4, CPSC 231, g2) is a new valid child
            data, pop, byName, rule = self.select("proposal", "traceStuck", 2, CROSSOVER, seed, fallbackTries=400)
            self.assertEqual(rule.child, makeIndividual("proposal", "I3", data))
            self.assertEqual(rule.parents, [byName["I4"]])
            self.assertEqual(fWert(rule, pop, Environment(2, CROSSOVER, None), 3, computeTiers(pop, 2)), WERT_FALLBACK)

    def testEmptyDrawnTier(self):
        # A single individual is in tier 2; drawing tier 1 leaves no parents, so the fallback mutates it
        data, pop, byName, rule = self.select("proposal", "singleBreeder", 1, CROSSOVER, populationMax=3, fallbackTries=300)
        self.assertEqual(rule.child, makeIndividual("proposal", "I4", data))
        # Drawing tier 2 with crossover: one parent is not enough, so it also falls back
        data, pop, byName, rule = self.select("proposal", "singleBreeder", 2, CROSSOVER, fallbackTries=300)
        self.assertEqual(rule.kind, MUTATION)

    def testNoNewChild(self):
        for group, population in [("short", "both"), ("proposal", "allValid"), ("proposal", "optimumIsolated"),
                                  ("proposal", "singleStuck")]:
            for tau, op in [(1, MUTATION), (2, CROSSOVER)]:
                data, pop, byName, rule = self.select(group, population, tau, op, populationMax=10)
                self.assertIsNone(rule, population)

    def testSampleRuleWithoutParents(self):
        data = loadGroup("proposal")
        pools = buildGenePools(data, random.Random(1))
        self.assertIsNone(sampleRule(MUTATION, [], data, pools, random.Random(1)))
        self.assertIsNone(sampleRule(CROSSOVER, [makeIndividual("proposal", "I3", data)], data, pools, random.Random(1)))

class TestControl(unittest.TestCase):
    """K_set over many steps."""

    def runSteps(self, data, pop, pools, steps, populationMax, seed, check=None):
        rng = random.Random(seed)
        best = min(individual.evalScore for individual in pop)
        for _ in range(steps):
            env = drawEnvironment(len(pop), rng, 0.5)
            pop, rule = controlStep(pop, env, data, pools, populationMax, 3, 20)
            self.assertLessEqual(len(pop), populationMax + 1)
            self.assertEqual(len({individual.key for individual in pop}), len(pop))
            newBest = min(individual.evalScore for individual in pop)
            self.assertLessEqual(newBest, best)
            best = newBest
            if check is not None:
                check(pop, rule)
        return pop

    def testTraceNeverReachesOptimum(self):
        data, pop, byName = loadPopulation("proposal", "traceStart")
        pools = buildGenePools(data, random.Random(1))
        reachable = {makeIndividual("proposal", name, data).key for name in ["I1", "I2", "I3", "I4"]}

        def check(current, rule):
            self.assertTrue({individual.key for individual in current} <= reachable)

        final = self.runSteps(data, pop, pools, 200, 3, seed=5, check=check)
        self.assertEqual(rankPopulation(final)[0], byName["I2"])

    def testStartingWithOptimumKeepsIt(self):
        data, pop, byName = loadPopulation("proposal", "optimumIsolated")
        pools = buildGenePools(data, random.Random(1))
        final = self.runSteps(data, pop, pools, 50, 3, seed=2)
        self.assertEqual(rankPopulation(final)[0], byName["I5"])

    def testNoRuleLeavesPopulationUnchanged(self):
        data, pop, byName = loadPopulation("short", "both")
        pools = buildGenePools(data, random.Random(1))
        nextPop, rule = controlStep(pop, Environment(1, MUTATION, random.Random(1)), data, pools, 10, 3, 20)
        self.assertIsNone(rule)
        self.assertEqual(nextPop, pop)

    def testGeneratedInstance(self):
        data = parseText(generateInstanceText(2, 25))
        buildAllowedSlots(data)
        data.setWeights(1, 1, 1, 1)
        data.setPenalties(2, 2, 3, 4)
        pools = buildGenePools(data, random.Random(2))
        pop = initializePopulation(data, pools, 12, random.Random(2))
        start = min(individual.evalScore for individual in pop)

        def check(current, rule):
            if rule is not None and rule.child is not None:
                self.assertTrue(referenceConstr(rule.child.fullSchedule, data))
                self.assertEqual(rule.child.evalScore, referenceEval(rule.child.fullSchedule, data))

        final = self.runSteps(data, pop, pools, 400, 12, seed=2, check=check)
        self.assertLess(min(individual.evalScore for individual in final), start)
        for individual in final:
            self.assertTrue(referenceConstr(individual.fullSchedule, data))

class TestPenaltyWeightedCourse(unittest.TestCase):
    """coursePenalty and the course choice of a Mutation weighted by it."""

    def setUp(self):
        self.data = loadGroup("proposal")
        self.data.setWeights(1, 1, 1, 1)
        self.data.setPenalties(1, 1, 1, 1)
        self.codes = ["CPSC 231", "CPSC 251", "SENG 300"]

    def penalties(self, name):
        individual = makeIndividual("proposal", name, self.data)
        return [coursePenalty(individual, self.data.getCourse(code), self.data) for code in self.codes]

    def testCoursePenaltyKnownValues(self):
        # Preferences: L1 in TU 8:00 (3), L2 in MO 8:00 (1), L3 in MO 9:00 (2); Eval_minfilled is left out
        self.assertEqual(self.penalties("I1"), [3, 1, 2])
        self.assertEqual(self.penalties("I2"), [3, 1, 0])
        self.assertEqual(self.penalties("I5"), [0, 0, 0])

    def testCoursePenaltyWeightAndCache(self):
        self.data.setWeights(1, 4, 1, 1)
        individual = makeIndividual("proposal", "I1", self.data)
        self.assertEqual(coursePenalty(individual, self.data.getCourse("CPSC 231"), self.data), 12)
        self.assertEqual(individual.coursePenaltyCache["CPSC 231"], 12)

    def frequencies(self, penaltyWeighted, seed):
        parent = makeIndividual("proposal", "I1", self.data)
        rng = random.Random(seed)
        counts = collections.Counter(chooseCourse(parent, self.data, rng, penaltyWeighted).code for _ in range(9000))
        return [counts[code] / 9000 for code in self.codes]

    def testUniformChoice(self):
        for share in self.frequencies(False, 3):
            self.assertAlmostEqual(share, 1 / 3, delta=0.03)

    def testWeightedChoice(self):
        # I1's penalties are 3, 1, 2, so the weights are 4, 2, 3
        for share, expected in zip(self.frequencies(True, 4), [4 / 9, 2 / 9, 3 / 9]):
            self.assertAlmostEqual(share, expected, delta=0.03)

class TestBestOfKGenes(unittest.TestCase):
    """Mutation with geneCandidates > 1 uses the best valid child of the sampled genes."""

    def setUp(self):
        self.data = loadGroup("proposal")
        self.pools = proposalGenePools(self.data)

    def testChildIsBestNewChildOfItsCourse(self):
        # With 50 candidates every gene of these small pools is tried, so the child must be the best one
        for name in ["I1", "I3", "I4"]:
            for seed in range(10):
                parent = makeIndividual("proposal", name, self.data)
                existing = {parent}
                rule = sampleRule(MUTATION, [parent], self.data, self.pools, random.Random(seed),
                                  geneCandidates=50, existing=existing)
                if rule is None:
                    continue
                child = rule.child
                self.assertTrue(referenceConstr(child.fullSchedule, self.data))
                self.assertEqual(referenceEval(child.fullSchedule, self.data), child.evalScore)
                self.assertNotIn(child, existing)
                changed = [c for c in self.data.courses if child.getGene(c) != parent.getGene(c)]
                self.assertEqual(len(changed), 1)
                others = [mutate(parent, changed[0], gene, self.data) for gene in self.pools[changed[0].code].genes]
                best = min(o.evalScore for o in others if o is not None and o not in existing)
                self.assertEqual(child.evalScore, best)

    def testChildAlreadyInPopulationIsSkipped(self):
        # I3 -> I4 is I3's only valid mutation; with I4 already in the population there is no new child
        parent = makeIndividual("proposal", "I3", self.data)
        existing = {parent, makeIndividual("proposal", "I4", self.data)}
        for seed in range(10):
            rule = sampleRule(MUTATION, [parent], self.data, self.pools, random.Random(seed),
                              geneCandidates=50, existing=existing)
            self.assertIsNone(rule)

class TestTwoCourseMutation(unittest.TestCase):
    """mutateTwo crosses gaps that no one-course mutation can (the proposal's I2 -> I5)."""

    def setUp(self):
        self.data = loadGroup("proposal")
        self.data.setWeights(1, 1, 1, 1)
        self.data.setPenalties(1, 1, 1, 1)
        self.i2 = makeIndividual("proposal", "I2", self.data)
        self.i5 = makeIndividual("proposal", "I5", self.data)
        self.cpsc231 = self.data.getCourse("CPSC 231")
        self.cpsc251 = self.data.getCourse("CPSC 251")

    def testReachesOptimumFromI2(self):
        # Changing only CPSC 231 to I5's gene breaks a hard constraint; changing CPSC 251 with it gives I5
        self.assertIsNone(mutate(self.i2, self.cpsc231, self.i5.getGene(self.cpsc231), self.data))
        child = mutateTwo(self.i2, self.cpsc231, self.i5.getGene(self.cpsc231),
                          self.cpsc251, self.i5.getGene(self.cpsc251), self.data)
        self.assertEqual(child, self.i5)
        self.assertEqual(child.evalScore, 1)
        self.assertTrue(referenceConstr(child.fullSchedule, self.data))

    def testInvalidOrUnchangedGivesNone(self):
        i1 = makeIndividual("proposal", "I1", self.data)
        # L1 to TU 8:00 and L2 to MO 9:00 puts L2 and L3 together in MO 9:00, which holds one lecture
        self.assertIsNone(mutateTwo(self.i2, self.cpsc231, self.i5.getGene(self.cpsc231),
                                    self.cpsc251, i1.getGene(self.cpsc251), self.data))
        self.assertIsNone(mutateTwo(self.i2, self.cpsc231, self.i2.getGene(self.cpsc231),
                                    self.cpsc251, self.i2.getGene(self.cpsc251), self.data))

    def testBlockingCourses(self):
        # I5's CPSC 231 gene puts L1 in TU 8:00, where I2 has L2, and L1 is notcompatible with L2
        blockers = blockingCourses(self.i2, self.cpsc231, self.i5.getGene(self.cpsc231), self.data)
        self.assertEqual([course.code for course in blockers], ["CPSC 251"])

    def testSearchFindsProposalOptimum(self):
        # Without two-course mutations some seeds stay stuck at Eval 4 or 5; with them every seed finds Eval 1
        from main import SearchSettings, runSearch
        for seed in range(10):
            result = runSearch(self.data, SearchSettings(seed=seed, populationMax=3, timeLimit=0.5))
            self.assertEqual(result.best().evalScore, 1, f"seed {seed}")
        plain = [runSearch(self.data, SearchSettings(seed=seed, populationMax=3, timeLimit=0.5,
                                                     twoCourseProbability=0)).best().evalScore for seed in range(10)]
        self.assertGreater(max(plain), 1)

if __name__ == "__main__":
    unittest.main()
