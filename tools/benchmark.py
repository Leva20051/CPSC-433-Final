# Benchmark: runs the search on fixed generated instances with several seeds and the same time limit,
# and prints the Eval of each run and the mean. Used to check whether a change to the search really lowers Eval.
#
#   python3 tools/benchmark.py                          # 60 and 120 courses, seeds 1-5, 10 s per run
#   python3 tools/benchmark.py --sizes 60 --seeds 1 2 --time 5

import argparse
import os
import statistics
import sys

# 1. Make the project's modules importable: the root (parser.py, main.py, ...) and tests/ (generator, checker)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from parser import parseInputFile
from constraints import buildAllowedSlots
from population import NoValidScheduleError
from main import SearchSettings, runSearch
from instanceGenerator import generateInstanceText
from referenceChecker import referenceConstr, referenceEval

# Generator seed of each instance, by number of courses. Fixed, so every run uses the same instances.
# (Generator seed 12 gives a 120-course instance with no valid schedule, so 120 uses seed 20.)
INSTANCE_SEEDS = {60: 11, 120: 20, 200: 13}

INSTANCE_DIR = os.path.join(ROOT, "tools", "instances")

def instancePath(size):
    """2. The file of the generated instance with `size` courses, written the first time it is needed."""
    path = os.path.join(INSTANCE_DIR, f"benchmark{size}.txt")
    if not os.path.exists(path):
        os.makedirs(INSTANCE_DIR, exist_ok=True)
        with open(path, "w") as f:
            f.write(generateInstanceText(INSTANCE_SEEDS[size], courseCount=size))
    return path

def runOnce(size, seed, timeLimit, extraSettings):
    """
    3. One run, the same steps as main(): parse, set weights and penalties, compute allowed(a), search.
    4. The result is checked with the independent reference checker.
    Returns (Eval or None, number of steps, problem or None).
    """
    inputData = parseInputFile(instancePath(size))
    inputData.setWeights(1, 1, 1, 1)
    inputData.setPenalties(10, 10, 10, 10)
    buildAllowedSlots(inputData)
    try:
        result = runSearch(inputData, SearchSettings(seed=seed, timeLimit=timeLimit, **extraSettings))
    except NoValidScheduleError:
        return None, 0, "no valid schedule"
    best = result.best()
    if not referenceConstr(best.fullSchedule, inputData):
        return None, result.steps, "INVALID schedule"
    if referenceEval(best.fullSchedule, inputData) != best.evalScore:
        return None, result.steps, "WRONG Eval"
    return best.evalScore, result.steps, None

def main():
    argumentParser = argparse.ArgumentParser(description="Benchmark the search on generated instances")
    argumentParser.add_argument("--sizes", type=int, nargs="+", default=[60, 120], choices=sorted(INSTANCE_SEEDS))
    argumentParser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    argumentParser.add_argument("--time", type=float, default=10.0, help="time limit of each run in seconds")
    argumentParser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                                help="SearchSettings values to try, e.g. --set geneCandidates=5 penaltyWeighted=0")
    arguments = argumentParser.parse_args()
    extraSettings = {}
    for assignment in arguments.set:
        name, value = assignment.split("=", 1)
        extraSettings[name] = float(value) if "." in value else int(value)

    # The generated instances make the parser print many warnings; they are not needed here
    sys.stderr = open(os.devnull, "w")

    print(f"time limit {arguments.time:g} s, seeds {arguments.seeds}, settings {extraSettings or 'default'}")
    for size in arguments.sizes:
        evals = []
        for seed in arguments.seeds:
            evalScore, steps, problem = runOnce(size, seed, arguments.time, extraSettings)
            if problem:
                print(f"  {size} courses, seed {seed}: {problem}")
            else:
                print(f"  {size} courses, seed {seed}: Eval {evalScore} after {steps} steps")
                evals.append(evalScore)
        if evals:
            print(f"{size} courses: mean Eval {statistics.mean(evals):.1f} (min {min(evals)}, max {max(evals)})\n")

if __name__ == "__main__":
    main()
