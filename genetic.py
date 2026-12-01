# Implements Mutation, Crossover, and Delete operators
# Implements rank, tier, f_wert, and f_select using e = (t, op, r) and population cap P_max

import math
import random
from typing import Dict, List, Optional, Set, Tuple

from parser import Course, InputData, Gene
from constraints import checkCourseGlobalConstraints, checkGlobalConstraints
from population import GenePool, Individual
from evaluator import coursePenalty, evaluateIndividual, evaluateMutation

# Operators the environment can draw, which are also the kinds of breeding rules, and the Delete rule
MUTATION = 'mut'
CROSSOVER = 'cross'
DELETE = 'delete'

# Probabilities w_1 > w_2 > ... > w_k of drawing each tier, for every possible number of tiers k
TIER_WEIGHTS = {2: [0.7, 0.3], 3: [0.5, 0.3, 0.2], 4: [0.4, 0.3, 0.2, 0.1]}

# Values of f_wert (the control only uses rules with the lowest value)
WERT_DELETE_WORST = 0
WERT_DRAWN_TIER = 1
WERT_FALLBACK = 2
WERT_OTHER = 3

class Environment:
    """
    e = (tau, op, r): the environment input for one step.
    - tau: the tier to breed from, 1 (fittest) to k
    - op: the operator, MUTATION or CROSSOVER
    - rng: the random numbers r used by f_select
    """

    def __init__(self, tau: int, op: str, rng: random.Random):
        self.tau = tau
        self.op = op
        self.rng = rng

    def __repr__(self):
        return f"Environment(tau={self.tau}, op={self.op})"

class Rule:
    """
    One extension rule A -> B:
    - Mutation: A = {I}, B = {I, I'}
    - Crossover: A = {I, J}, B = {I, J, I'}
    - Delete: A = {I}, B = {}
    """

    def __init__(self, kind: str, parents: List[Individual], child: Optional[Individual] = None):
        self.kind = kind
        self.parents = parents      # A
        self.child = child          # I', the only fact of B that is not in A (None for Delete)

    def apply(self, pop: List[Individual]) -> List[Individual]:
        """The next state pop' = (pop - A) u B."""
        if self.kind == DELETE:
            return [individual for individual in pop if individual is not self.parents[0]]
        if self.child in pop:
            return list(pop)
        return pop + [self.child]

    def __repr__(self):
        return f"Rule({self.kind}, parents={self.parents}, child={self.child})"

def numberOfTiers(popSize: int) -> int:
    """k = min(4, max(2, floor(|pop| / 10) + 1)): 2 for very small populations, 3 or 4 otherwise."""
    return min(4, max(2, popSize // 10 + 1))

def rankPopulation(pop: List[Individual]) -> List[Individual]:
    """The population sorted by Eval, best first, breaking ties by creation time (older first)."""
    return sorted(pop, key=lambda individual: (individual.evalScore, individual.createdAt))

def rank(individual: Individual, pop: List[Individual]) -> int:
    """rank(I): the position of I in the sorted population, starting at 1."""
    return rankPopulation(pop).index(individual) + 1

def tierOfRank(individualRank: int, popSize: int, k: int) -> int:
    """tier(I) = ceil(k * rank(I) / |pop|)."""
    return math.ceil(k * individualRank / popSize)

def computeTiers(pop: List[Individual], k: int) -> Dict[Individual, int]:
    """tier(I) of every individual in pop, from 1 (fittest) to k."""
    return {individual: tierOfRank(position + 1, len(pop), k) for position, individual in enumerate(rankPopulation(pop))}

def drawEnvironment(popSize: int, rng: random.Random, mutationProbability: float) -> Environment:
    """
    Draws e = (tau, op, r) for one step: tau with probabilities w_1, ..., w_k for the current number of
    tiers, and op = MUTATION with probability p_m.
    """
    k = numberOfTiers(popSize)
    tau = rng.choices(range(1, k + 1), weights=TIER_WEIGHTS[k])[0]
    op = MUTATION if rng.random() < mutationProbability else CROSSOVER
    return Environment(tau, op, rng)

def mutate(parent: Individual, course: Course, gene: Gene, inputData: InputData) -> Optional[Individual]:
    """
    Mutation: I' = (I - {I[c]}) u {g}, for one course c and one gene g in F_c with g != I[c].
    Returns None if I' is not in F (it breaks Constr_global), since such a rule is not in Ext.
    Only Constr_global between the changed course and the rest is checked, and Eval is updated incrementally.
    """
    oldGene = parent.getGene(course)
    if gene == oldGene:
        return None

    # Slot counts of the other courses, then check the new gene against them
    usage = parent.usage.copy()
    usage.removeGene(oldGene)
    if not checkCourseGlobalConstraints(course, gene, parent.fullSchedule, usage, inputData):
        return None
    usage.addGene(gene)

    childGenes = dict(parent.courseGenes)
    childGenes[course.code] = gene
    child = Individual(childGenes, inputData, usage)
    evaluateMutation(parent, child, course, inputData)
    return child

def mutateTwo(parent: Individual, course1: Course, gene1: Gene, course2: Course, gene2: Gene,
              inputData: InputData) -> Optional[Individual]:
    """
    Two-course Mutation: I' = I with I[c1] replaced by g1 and I[c2] replaced by g2, both at once. The schedule
    with only one of them changed does not have to be valid, so this reaches individuals that every one-course
    mutation misses (such as I5 from I2 in the proposal's example). Returns None if I' is not in F or equals I.
    """
    if gene1 == parent.getGene(course1) and gene2 == parent.getGene(course2):
        return None
    childGenes = dict(parent.courseGenes)
    childGenes[course1.code] = gene1
    childGenes[course2.code] = gene2
    child = Individual(childGenes, inputData)
    if not checkGlobalConstraints(child.fullSchedule, inputData):
        return None
    evaluateIndividual(child, inputData)
    return child

def blockingCourses(parent: Individual, course: Course, gene: Gene, inputData: InputData) -> List[Course]:
    """
    The other courses that can stop gene from being used in parent: those with an item in one of the gene's
    slots, or with an item that is notcompatible with one of the gene's items.
    """
    slots = set(gene.values())
    codes = set()
    for item, slot in parent.fullSchedule.items():
        if item.courseCode != course.code and slot in slots:
            codes.add(item.courseCode)
    for item in gene:
        for other in inputData.notCompatibleByItem.get(item, ()):
            if other.courseCode != course.code:
                codes.add(other.courseCode)
    return [inputData.getCourse(code) for code in sorted(codes)]

def crossover(parentA: Individual, parentB: Individual, takeFromA: Dict[str, bool], inputData: InputData) -> Optional[Individual]:
    """
    Crossover: I' = {g_c | c in Courses, g_c in {I[c], J[c]}}, taking each course's gene from parent A
    when takeFromA[c] is true and from parent B otherwise.
    Returns None if the parents are the same individual or I' is not in F (it breaks Constr_global).
    """
    if parentA == parentB:
        return None

    childGenes = {}
    for courseCode in parentA.courseGenes:
        childGenes[courseCode] = parentA.courseGenes[courseCode] if takeFromA[courseCode] else parentB.courseGenes[courseCode]

    child = Individual(childGenes, inputData)
    if not checkGlobalConstraints(child.fullSchedule, inputData):
        return None
    evaluateIndividual(child, inputData)
    return child

def deleteWorst(pop: List[Individual]) -> Rule:
    """Delete({I}, {}) for the worst individual, rank(I) = |pop|."""
    return Rule(DELETE, [rankPopulation(pop)[-1]])

def fWert(rule: Rule, pop: List[Individual], env: Environment, populationMax: int, tiers: Dict[Individual, int]) -> int:
    """
    f_wert(A, B, e):
    - 0 if A -> B is Delete({I}, {}), |pop| > P_max and rank(I) = |pop| (I is the worst individual)
    - 1 if |pop| <= P_max, A -> B is a Mutation with op = mut or a Crossover with op = cross,
      tier(I) = tau for every I in A, and the child is new (B - A not in pop)
    - 2 if A -> B is a Mutation or Crossover whose child is new but that does not meet the conditions for 1
    - 3 otherwise (any other Delete, or a Mutation or Crossover whose child is already in pop)
    tiers: tier(I) for the individuals of pop (only needed for breeding rules).
    """
    if rule.kind == DELETE:
        if len(pop) > populationMax and rank(rule.parents[0], pop) == len(pop):
            return WERT_DELETE_WORST
        return WERT_OTHER

    if rule.child in pop:
        return WERT_OTHER
    if (len(pop) <= populationMax and rule.kind == env.op
            and all(tiers.get(parent) == env.tau for parent in rule.parents)):
        return WERT_DRAWN_TIER
    return WERT_FALLBACK

def chooseCourse(parent: Individual, inputData: InputData, rng: random.Random, penaltyWeighted: bool) -> Course:
    """
    The course a Mutation changes. Uniform, or with penaltyWeighted, drawn with weight 1 + coursePenalty(I, c):
    courses that cost more are changed more often, and the + 1 keeps every course possible.
    """
    if not penaltyWeighted:
        return rng.choice(inputData.courses)
    weights = [1 + coursePenalty(parent, course, inputData) for course in inputData.courses]
    return rng.choices(inputData.courses, weights=weights)[0]

def sampleRule(op: str, candidates: List[Individual], inputData: InputData, genePools: Dict[str, GenePool],
               rng: random.Random, penaltyWeighted: bool = False, geneCandidates: int = 1,
               existing: Optional[Set[Individual]] = None, twoCourseProbability: float = 0.0) -> Optional[Rule]:
    """
    Samples one candidate breeding rule with parents from candidates, as f_select does:
    - Mutation: a parent I uniformly from candidates, then a course c (uniformly, or weighted by its penalty
      with penaltyWeighted), then a gene g uniformly from F_c - {I[c]}. With geneCandidates > 1, that many
      genes are sampled and the valid child with the lowest Eval that is not in existing (the population) is used
    - Crossover: two different parents I and J uniformly from candidates; for each course c, a fair coin decides
      whether the child takes I[c] or J[c]
    Returns None if the candidate is not a rule of Ext (no parents, no other gene, or an invalid child).
    """
    if op == MUTATION:
        if not candidates:
            return None
        parent = rng.choice(candidates)
        course = chooseCourse(parent, inputData, rng, penaltyWeighted)
        if twoCourseProbability > 0 and rng.random() < twoCourseProbability:
            return sampleTwoCourseRule(parent, course, inputData, genePools, rng, geneCandidates, existing)
        bestChild = None
        for _ in range(geneCandidates):
            gene = genePools[course.code].sampleGene(rng, exclude=parent.getGene(course))
            if gene is None:
                break
            child = mutate(parent, course, gene, inputData)
            if child is None or (existing is not None and child in existing):
                continue                                    # Invalid, or already in the population
            if bestChild is None or child.evalScore < bestChild.evalScore:
                bestChild = child
        return None if bestChild is None else Rule(MUTATION, [parent], bestChild)

    if len(candidates) < 2:
        return None
    parentA, parentB = rng.sample(candidates, 2)
    takeFromA = {course.code: rng.random() < 0.5 for course in inputData.courses}
    child = crossover(parentA, parentB, takeFromA, inputData)
    return None if child is None else Rule(CROSSOVER, [parentA, parentB], child)

def sampleTwoCourseRule(parent: Individual, course: Course, inputData: InputData, genePools: Dict[str, GenePool],
                        rng: random.Random, geneCandidates: int,
                        existing: Optional[Set[Individual]]) -> Optional[Rule]:
    """
    Samples a two-course Mutation: a random new gene g1 for course, then one course c2 that blocks g1, and the
    best valid child of geneCandidates genes for c2 that is not in existing.
    """
    gene1 = genePools[course.code].sampleGene(rng, exclude=parent.getGene(course))
    if gene1 is None:
        return None
    blockers = blockingCourses(parent, course, gene1, inputData)
    if not blockers:
        return None
    course2 = rng.choice(blockers)
    bestChild = None
    for _ in range(geneCandidates):
        gene2 = genePools[course2.code].sampleGene(rng, exclude=parent.getGene(course2))
        if gene2 is None:
            break
        child = mutateTwo(parent, course, gene1, course2, gene2, inputData)
        if child is None or (existing is not None and child in existing):
            continue
        if bestChild is None or child.evalScore < bestChild.evalScore:
            bestChild = child
    return None if bestChild is None else Rule(MUTATION, [parent], bestChild)

def fSelect(pop: List[Individual], env: Environment, inputData: InputData, genePools: Dict[str, GenePool],
            populationMax: int, triesBeforeFallback: int, fallbackTries: int,
            penaltyWeighted: bool = False, geneCandidates: int = 1,
            twoCourseProbability: float = 0.0) -> Optional[Rule]:
    """
    f_select: picks one rule among those with the lowest f_wert value, using the random numbers of e.
    - Delete: the worst individual (the only rule with value 0), whenever |pop| > P_max.
    - Otherwise candidates are sampled lazily from tier tau with operator op; a candidate that fails is not a
      value-1 rule, so it is dropped and another is sampled, up to R (triesBeforeFallback) tries.
    - Fallback (value 2): the same sampling with parents from the whole population and either operator,
      up to fallbackTries tries.
    Returns None if no rule producing a new valid child was found.
    """
    if len(pop) > populationMax:
        return deleteWorst(pop)

    tiers = computeTiers(pop, numberOfTiers(len(pop)))
    tierMembers = [individual for individual in pop if tiers[individual] == env.tau]
    existing = set(pop) if geneCandidates > 1 or twoCourseProbability > 0 else None
    for _ in range(triesBeforeFallback):
        rule = sampleRule(env.op, tierMembers, inputData, genePools, env.rng, penaltyWeighted, geneCandidates,
                          existing, twoCourseProbability)
        if rule is not None and fWert(rule, pop, env, populationMax, tiers) == WERT_DRAWN_TIER:
            return rule

    for _ in range(fallbackTries):
        op = env.rng.choice([MUTATION, CROSSOVER])
        rule = sampleRule(op, pop, inputData, genePools, env.rng, penaltyWeighted, geneCandidates,
                          existing, twoCourseProbability)
        if rule is not None and fWert(rule, pop, env, populationMax, tiers) <= WERT_FALLBACK:
            return rule
    return None

def controlStep(pop: List[Individual], env: Environment, inputData: InputData, genePools: Dict[str, GenePool],
                populationMax: int, triesBeforeFallback: int, fallbackTries: int,
                penaltyWeighted: bool = False, geneCandidates: int = 1,
                twoCourseProbability: float = 0.0) -> Tuple[List[Individual], Optional[Rule]]:
    """
    K_set(pop, e) = (pop - A) u B, where the rule A -> B is chosen with f_wert and f_select.
    Returns the next population and the rule used (None, with pop unchanged, if no rule was found).
    """
    rule = fSelect(pop, env, inputData, genePools, populationMax, triesBeforeFallback, fallbackTries,
                   penaltyWeighted, geneCandidates, twoCourseProbability)
    if rule is None:
        return pop, None
    return rule.apply(pop), rule
