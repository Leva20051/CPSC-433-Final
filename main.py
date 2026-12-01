# Runs the set-based search: reads the command line and the input file, builds the search instance (pop_0, G_set),
# applies the control K_set until G_set says to stop, and prints the highest ranked fact of the final state

import argparse
import random
import sys
import time
from typing import List, Optional, Tuple

from parser import InputData, InputError, Item, parseInputFile
from constraints import buildAllowedSlots
from population import GENE_LIST_LIMIT, Individual, NoValidScheduleError, buildGenePools, initializePopulation
from genetic import controlStep, drawEnvironment, rankPopulation

# Reasons the goal condition G_set(pop) = yes
STOP_STEPS = "step limit reached"
STOP_TIME = "time limit reached"
STOP_STALL = "no improvement"
STOP_NO_CHILD = "no new valid child"

class SearchSettings:
    """The tuning parameters of the search process and its goal condition."""

    def __init__(self, populationMax: int = 50, startSize: Optional[int] = None, mutationProbability: float = 0.5,
                 triesBeforeFallback: int = 10, fallbackTries: int = 200, maxSteps: int = 200000,
                 timeLimit: float = 60.0, stallSteps: int = 10000, noChildSteps: int = 20,
                 geneListLimit: int = GENE_LIST_LIMIT, seed: Optional[int] = None, penaltyWeighted: bool = True,
                 geneCandidates: int = 20, twoCourseProbability: float = 0.1, twoCourseAfter: int = 1000):
        self.populationMax = populationMax                                          # P_max
        self.startSize = populationMax if startSize is None else startSize         # P_0 <= P_max
        self.mutationProbability = mutationProbability                              # p_m
        self.triesBeforeFallback = triesBeforeFallback                              # R
        self.fallbackTries = fallbackTries                                          # Tries for a value-2 rule
        self.maxSteps = maxSteps                                                    # N_max
        self.timeLimit = timeLimit                                                  # T_max in seconds
        self.stallSteps = stallSteps                                                # N_stall
        self.noChildSteps = noChildSteps                                            # Steps in a row without a new child
        self.geneListLimit = geneListLimit
        self.seed = seed
        self.penaltyWeighted = penaltyWeighted       # Mutation picks courses weighted by their penalty (else uniformly)
        self.geneCandidates = geneCandidates         # Genes sampled per Mutation; the best valid child is used
        # When the search is stuck (no better Eval for twoCourseAfter steps, or the last step found no new child),
        # this share of mutations changes two courses at once. They cost a full Constr_global check, so not always
        self.twoCourseProbability = twoCourseProbability
        self.twoCourseAfter = twoCourseAfter

class SearchResult:
    """The final state of a search run and how it ended."""

    def __init__(self, population: List[Individual], steps: int, stopReason: str, seconds: float, startEval: int):
        self.population = population
        self.startEval = startEval      # Best Eval in pop_0
        self.steps = steps
        self.stopReason = stopReason
        self.seconds = seconds

    def best(self) -> Individual:
        """The highest ranked fact (rank 1: lowest Eval, oldest on ties) of the final population."""
        return rankPopulation(self.population)[0]

def nonNegativeInteger(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is not a non-negative integer")
    return value

def parseArguments(argv: List[str]) -> argparse.Namespace:
    """
    Mandatory: filename wminfilled wpref wpair wsecdiff penlecturemin pentutorialmin pennotpaired pensection.
    Optional search settings may follow.
    """
    argumentParser = argparse.ArgumentParser(description="Set-based (genetic algorithm) course scheduling search")
    argumentParser.add_argument("filename", help="input file")
    for name in ["wminfilled", "wpref", "wpair", "wsecdiff", "penlecturemin", "pentutorialmin", "pennotpaired", "pensection"]:
        argumentParser.add_argument(name, type=nonNegativeInteger)
    argumentParser.add_argument("--seed", type=int, default=None, help="random seed, for repeatable runs")
    argumentParser.add_argument("--pmax", type=int, default=50, help="population limit P_max")
    argumentParser.add_argument("--time", type=float, default=60.0, help="time limit T_max in seconds")
    argumentParser.add_argument("--steps", type=int, default=200000, help="step limit N_max")
    argumentParser.add_argument("--stall", type=int, default=10000, help="steps without improvement N_stall")
    argumentParser.add_argument("--mutation", type=float, default=0.5, help="mutation probability p_m")
    argumentParser.add_argument("--tries", type=int, default=10, help="tries R before the fallback")
    argumentParser.add_argument("--candidates", type=int, default=20,
                                help="genes sampled per mutation, the best valid child is used (1 = one random gene)")
    argumentParser.add_argument("--two-course", type=float, default=0.1,
                                help="share of mutations that change two courses while the search is stuck (0 = never)")
    argumentParser.add_argument("--uniform-course", action="store_true",
                                help="pick the course to mutate uniformly instead of weighted by its penalty")
    argumentParser.add_argument("--verbose", action="store_true", help="print search statistics to stderr")
    return argumentParser.parse_args(argv)

def settingsFromArguments(arguments: argparse.Namespace) -> SearchSettings:
    return SearchSettings(populationMax=arguments.pmax, mutationProbability=arguments.mutation,
                          triesBeforeFallback=arguments.tries, maxSteps=arguments.steps, timeLimit=arguments.time,
                          stallSteps=arguments.stall, seed=arguments.seed,
                          penaltyWeighted=not arguments.uniform_course, geneCandidates=arguments.candidates,
                          twoCourseProbability=arguments.two_course)

def runSearch(inputData: InputData, settings: SearchSettings) -> SearchResult:
    """
    Runs the search process P_set = (A_set, Env, K_set) on the instance Ins_set = (pop_0, G_set).
    G_set(pop) = yes if the step count reaches N_max, the run time reaches T_max, the best Eval has not improved
    for N_stall steps, or no Mutation or Crossover could produce a new valid child (no rule was found in
    noChildSteps steps in a row).
    Raises NoValidScheduleError if the instance has no valid schedule, or none could be built.
    """
    startTime = time.time()
    rng = random.Random(settings.seed)

    # pop_0: P_0 valid individuals, built within the time limit
    genePools = buildGenePools(inputData, rng, settings.geneListLimit)
    pop = initializePopulation(inputData, genePools, settings.startSize, rng, timeLimit=settings.timeLimit)
    if not pop:
        raise NoValidScheduleError("No valid schedule could be built within the limits.")

    bestEval = startEval = min(individual.evalScore for individual in pop)
    steps, lastImprovement, stepsWithoutChild = 0, 0, 0
    while True:
        # G_set(pop)
        if steps >= settings.maxSteps:
            stopReason = STOP_STEPS
            break
        if time.time() - startTime >= settings.timeLimit:
            stopReason = STOP_TIME
            break
        if steps - lastImprovement >= settings.stallSteps:
            stopReason = STOP_STALL
            break
        if stepsWithoutChild >= settings.noChildSteps:
            stopReason = STOP_NO_CHILD
            break

        # One step of the control: e from the environment, then K_set(pop, e)
        env = drawEnvironment(len(pop), rng, settings.mutationProbability)
        stuck = steps - lastImprovement >= settings.twoCourseAfter or stepsWithoutChild > 0
        pop, rule = controlStep(pop, env, inputData, genePools, settings.populationMax,
                                settings.triesBeforeFallback, settings.fallbackTries, settings.penaltyWeighted,
                                settings.geneCandidates, settings.twoCourseProbability if stuck else 0.0)
        steps += 1
        stepsWithoutChild = stepsWithoutChild + 1 if rule is None else 0

        if rule is not None and rule.child is not None and rule.child.evalScore < bestEval:
            bestEval = rule.child.evalScore
            lastImprovement = steps

    return SearchResult(pop, steps, stopReason, time.time() - startTime, startEval)

def outputOrder(inputData: InputData) -> List[Item]:
    """
    Lectures in alphabetical order, each followed by its own tutorials (alphabetically). Tutorials shared by all
    lectures of a course follow the course's last lecture; tutorials of a course without lectures (such as
    CPSC 851 TUT 01) are placed alphabetically on their own.
    """
    blocks = []
    for course in inputData.courses:
        lectures = sorted(course.getLectures())
        ownTutorials = {lecture: [] for lecture in lectures}
        sharedTutorials = []
        for tutorial in course.getTutorials():
            parent = inputData.getItem(tutorial.parentLectureName) if tutorial.parentLectureName else None
            if parent in ownTutorials:
                ownTutorials[parent].append(tutorial)
            else:
                sharedTutorials.append(tutorial)

        courseBlocks = [[lecture] + sorted(ownTutorials[lecture]) for lecture in lectures]
        if courseBlocks:
            courseBlocks[-1] += sorted(sharedTutorials)
        else:
            courseBlocks = [[tutorial] for tutorial in sorted(sharedTutorials)]
        blocks += courseBlocks

    blocks.sort(key=lambda block: block[0].name)
    return [item for block in blocks for item in block]

def formatSchedule(individual: Individual, inputData: InputData) -> str:
    """The output format: the Eval-value line, then one aligned 'identifier : day, time' line per item."""
    items = outputOrder(inputData)
    width = max((len(item.name) for item in items), default=0)
    lines = [f"Eval-value: {individual.evalScore}"]
    for item in items:
        lines.append(f"{item.name.ljust(width)} : {individual.fullSchedule[item].outputName()}")
    return "\n".join(lines)

def main(argv: Optional[List[str]] = None) -> int:
    arguments = parseArguments(sys.argv[1:] if argv is None else argv)

    try:
        inputData = parseInputFile(arguments.filename)
    except (InputError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    inputData.setWeights(arguments.wminfilled, arguments.wpref, arguments.wpair, arguments.wsecdiff)
    inputData.setPenalties(arguments.penlecturemin, arguments.pentutorialmin, arguments.pennotpaired, arguments.pensection)
    buildAllowedSlots(inputData)

    try:
        result = runSearch(inputData, settingsFromArguments(arguments))
    except NoValidScheduleError as error:
        print(f"No valid schedule: {error}")
        return 1

    if arguments.verbose:
        print(f"Steps: {result.steps}, stopped: {result.stopReason}, time: {result.seconds:.2f} s, "
              f"population: {len(result.population)}, best Eval of pop_0: {result.startEval}", file=sys.stderr)

    # The highest ranked fact of the final state is the result
    best = result.best()
    print(formatSchedule(best, inputData))
    return 0

if __name__ == "__main__":
    sys.exit(main())
