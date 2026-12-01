# Defines the Individual class containing one gene per course (I[c]) and its overal schedule mapping
# Implements the randomized start population generator (pop_0), taking courses most-constrained first, then restarting on dead ends

import random
import time
from typing import Dict, List, Optional

from parser import Course, InputData, Item, Slot, Gene, Schedule
from constraints import SlotUsage, checkCourseGlobalConstraints, checkGlobalPlacement, checkLocalPlacement
from evaluator import evaluateIndividual

# A course with at most this many combinations of allowed slots has its gene set F_c listed once and kept
GENE_LIST_LIMIT = 5000

# Most slot placements tried while building one random gene before giving up on it. While building the start
# population a dead end restarts the whole individual, so a gene that does not fit the courses picked so far
# is given up on sooner
GENE_SEARCH_LIMIT = 20000
COMPATIBLE_GENE_SEARCH_LIMIT = 2000

# Random gene searches tried before a gene pool built on demand counts as empty (no valid schedule). One search
# can give up within its placement limit even though the course has genes
EMPTY_CHECK_TRIES = 5

# Most times sampleGene re-draws a gene built on demand that equals the excluded gene
SAMPLE_RETRIES = 10

class NoValidScheduleError(Exception):
    """Raised when the instance has no valid schedule (a course has no valid gene, or no individual can be built)."""
    pass

class Individual:
    # Counts the individuals created so far, giving each one its creation order for rank(I) ties
    creationCounter = 0

    def __init__(self, genes: Dict[str, Gene], inputData: InputData, usage: Optional[SlotUsage] = None):
        """
        An individual is a representation of a complete schedule, which is saved as a
        dictionary that maps every item (lecture/tutorial) to a Slot.
        genes: a dictionary where key = courseCode and value = geneDict (item -> slot)
        usage: the slot counts of the schedule, computed from the genes if not given
        """
        self.courseGenes = genes
        self.fullSchedule: Schedule = {}
        for geneDict in genes.values():
            self.fullSchedule.update(geneDict)
        self.usage = usage if usage is not None else SlotUsage.fromSchedule(self.fullSchedule)

        self.evalScore: Optional[int] = None        # Used by evaluator.py
        self.evalParts: Optional[List[int]] = None  # Unweighted Eval_minfilled, Eval_pref, Eval_pair, Eval_secdiff
        self.coursePenaltyCache = {}                # Course code -> coursePenalty, filled by evaluator.coursePenalty

        self.createdAt = Individual.creationCounter
        Individual.creationCounter += 1

        # Two individuals are the same fact if they place every item in the same slot
        self.key = frozenset((item.name, slot.slotType, slot.name) for item, slot in self.fullSchedule.items())

    def getGene(self, course: Course) -> Gene:
        """I[c]: the gene of course c."""
        return self.courseGenes[course.code]

    def __eq__(self, other):
        return isinstance(other, Individual) and self.key == other.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        return f"Individual(#{self.createdAt}, Eval={self.evalScore})"

def countCombinations(course: Course, inputData: InputData) -> int:
    """Number of ways to give every item of the course one of its allowed slots."""
    combinations = 1
    for item in course.getAllItems():
        combinations *= len(inputData.allowed[item])
    return combinations

def generateCourseGenes(course: Course, inputData: InputData) -> List[Gene]:
    """
    Builds F_c: Contains all valid genes (schedules for course c) that satisfy Constr_local.
    Places items one at a time, and backtracks if it hits a dead end
    """
    validGenes = []
    items = course.getAllItems() # All lectures and tutorials for this course
    usage = SlotUsage()          # Slot counts of the items placed so far
    
    def backtrack(itemIndex: int, currentGene: Gene):
        # Base Case: If all items have been assigned a slot, every placement already passed Constr_local
        if itemIndex == len(items):
            validGenes.append(currentGene.copy())
            return
        
        item = items[itemIndex]
        # Get allowed slots for this item
        for slot in inputData.allowed[item]:
            # Prune early if local constraints are violated
            if checkLocalPlacement(course, currentGene, usage, item, slot, inputData):
                currentGene[item] = slot
                usage.add(item, slot)
                backtrack(itemIndex + 1, currentGene)
                # Remove the current assignment to try the next slot
                usage.remove(item, slot)
                del currentGene[item]
        
    backtrack(0, {})
    return validGenes

def randomGene(course: Course, inputData: InputData, rng: random.Random,
               assignDict: Optional[Schedule] = None, usage: Optional[SlotUsage] = None,
               searchLimit: int = GENE_SEARCH_LIMIT) -> Optional[Gene]:
    """
    Builds a random gene of course c by placing its items one at a time, most constrained first (fewest
    allowed slots, random order among equals), each in a random allowed slot that keeps Constr_local true,
    backtracking within the course at a dead end.
    If assignDict and usage (the schedule and slot counts of other courses) are given, every placement
    must also keep Constr_global true against them.
    Returns None if no such gene exists, or none was found within searchLimit placements.
    """
    items = course.getAllItems()
    rng.shuffle(items)
    items.sort(key=lambda item: len(inputData.allowed[item]))  # Most constrained first, random order among equals
    localUsage = SlotUsage()                                            # Counts of this course's items
    globalUsage = usage.copy() if assignDict is not None else None     # Counts of other courses and this course
    placements = 0

    def backtrack(itemIndex: int, currentGene: Gene) -> Optional[Gene]:
        nonlocal placements
        if itemIndex == len(items):
            return currentGene.copy()

        item = items[itemIndex]
        slots = list(inputData.allowed[item])
        rng.shuffle(slots)
        for slot in slots:
            placements += 1
            if placements > searchLimit:
                return None
            if not checkLocalPlacement(course, currentGene, localUsage, item, slot, inputData):
                continue
            if assignDict is not None and not checkGlobalPlacement(course, item, slot, assignDict, globalUsage, inputData):
                continue
            currentGene[item] = slot
            localUsage.add(item, slot)
            if globalUsage is not None:
                globalUsage.add(item, slot)
            gene = backtrack(itemIndex + 1, currentGene)
            if gene is not None:
                return gene
            del currentGene[item]
            localUsage.remove(item, slot)
            if globalUsage is not None:
                globalUsage.remove(item, slot)
        return None

    return backtrack(0, {})

class GenePool:
    """
    F_c of one course. For a course with few genes, F_c is listed once and kept;
    otherwise genes are built on demand by randomGene.
    """

    def __init__(self, course: Course, inputData: InputData, listLimit: int = GENE_LIST_LIMIT):
        self.course = course
        self.inputData = inputData
        self.combinations = countCombinations(course, inputData)
        self.genes: Optional[List[Gene]] = None
        if self.combinations <= listLimit:
            self.genes = generateCourseGenes(course, inputData)

    def isListed(self) -> bool:
        return self.genes is not None

    def isEmpty(self, rng: random.Random) -> bool:
        """
        True if F_c is empty, so no valid schedule exists. For a pool built on demand, F_c counts as empty only
        if EMPTY_CHECK_TRIES random gene searches all fail.
        """
        if self.isListed():
            return len(self.genes) == 0
        return all(randomGene(self.course, self.inputData, rng) is None for _ in range(EMPTY_CHECK_TRIES))

    def sizeEstimate(self) -> int:
        """|F_c| if listed, otherwise the number of allowed slot combinations (an upper bound)."""
        return len(self.genes) if self.isListed() else self.combinations

    def sampleGene(self, rng: random.Random, exclude: Optional[Gene] = None) -> Optional[Gene]:
        """
        A gene g from F_c - {exclude}: uniform when F_c is listed, a random gene built on demand otherwise.
        Returns None if F_c has no other gene.
        """
        if self.isListed():
            count = len(self.genes)
            if count == 0 or (count == 1 and self.genes[0] == exclude):
                return None
            index = rng.randrange(count)
            if self.genes[index] == exclude:
                # Draw again among the other count - 1 genes, keeping the choice uniform
                index = (index + 1 + rng.randrange(count - 1)) % count
            return self.genes[index]

        for _ in range(SAMPLE_RETRIES):
            gene = randomGene(self.course, self.inputData, rng)
            if gene is None:
                return None
            if gene != exclude:
                return gene
        return None

    def compatibleGene(self, rng: random.Random, assignDict: Schedule, usage: SlotUsage) -> Optional[Gene]:
        """A random gene of F_c that keeps Constr_global true against the courses picked so far, or None."""
        if not self.isListed():
            return randomGene(self.course, self.inputData, rng, assignDict, usage, COMPATIBLE_GENE_SEARCH_LIMIT)
        for index in rng.sample(range(len(self.genes)), len(self.genes)):
            gene = self.genes[index]
            if checkCourseGlobalConstraints(self.course, gene, assignDict, usage, self.inputData):
                return gene
        return None

def buildGenePools(inputData: InputData, rng: random.Random, listLimit: int = GENE_LIST_LIMIT) -> Dict[str, GenePool]:
    """
    Builds the gene pool of every course. If any course has no valid gene, no valid schedule exists.
    """
    genePools = {}
    for course in inputData.courses:
        pool = GenePool(course, inputData, listLimit)
        # If any course has no valid genes, no valid schedule exists
        if pool.isEmpty(rng):
            raise NoValidScheduleError(f"Course {course.code} has no valid local genes, meaning no valid schedule exists.")
        genePools[course.code] = pool
    return genePools

def orderCourses(inputData: InputData, genePools: Dict[str, GenePool]) -> List[Course]:
    """
    Orders the courses most constrained first: fewest allowed slots (of the course's most restricted item),
    then the most notcompatible statements, then 5XX courses before the others, then the fewest genes.
    Ties keep the input order.
    """
    def fewestAllowedSlots(course: Course) -> int:
        return min((len(inputData.allowed[item]) for item in course.getAllItems()), default=0)

    def notCompatibleCount(course: Course) -> int:
        return sum(len(inputData.notCompatibleByItem.get(item, ())) for item in course.getAllItems())

    return sorted(inputData.courses, key=lambda course: (fewestAllowedSlots(course),
                                                         -notCompatibleCount(course),
                                                         0 if course.is5XX() else 1,
                                                         genePools[course.code].sizeEstimate()))

def buildIndividual(sortedCourses: List[Course], genePools: Dict[str, GenePool], inputData: InputData,
                    rng: random.Random) -> Optional[Individual]:
    """
    Builds one random valid individual: for each course in turn, picks a random gene that keeps Constr_global
    true for the courses picked so far, using running counts per slot. Returns None at a dead end.
    Eval(I) is computed once when the individual is created and stored with it.
    """
    individualGenes = {}
    partialSchedule = {}
    usage = SlotUsage()

    for course in sortedCourses:
        chosenGene = genePools[course.code].compatibleGene(rng, partialSchedule, usage)
        if chosenGene is None:
            return None
        individualGenes[course.code] = chosenGene
        partialSchedule.update(chosenGene)
        usage.addGene(chosenGene)

    individual = Individual(individualGenes, inputData, usage)
    evaluateIndividual(individual, inputData)
    return individual

def initializePopulation(inputData: InputData, genePools: Dict[str, GenePool], startSize: int, rng: random.Random,
                         timeLimit: Optional[float] = None, maxAttempts: Optional[int] = None) -> List[Individual]:
    """
    Builds pop_0 with up to startSize (P_0) different valid individuals. Orders courses by the most constrained
    first, picks random compatible genes that satisfy Constr_global, and restarts on dead ends.
    Stops when startSize individuals exist, after maxAttempts tries, or after timeLimit seconds.
    """
    population = []
    individualKeys = set()

    # Order the courses by whichever is the most constrained first
    sortedCourses = orderCourses(inputData, genePools)

    attempts = 0
    # Set a hard limit on attempts to prevent infinite loops
    if maxAttempts is None:
        maxAttempts = startSize * 50
    deadline = None if timeLimit is None else time.time() + timeLimit

    while len(population) < startSize and attempts < maxAttempts:
        if deadline is not None and time.time() > deadline:
            break
        attempts += 1
        newIndividual = buildIndividual(sortedCourses, genePools, inputData, rng)
        # Make sure the individual doesn't already exist in the population
        if newIndividual is not None and newIndividual.key not in individualKeys:
            population.append(newIndividual)
            individualKeys.add(newIndividual.key)

    return population
