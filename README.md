# CPSC-433-Final

A set-based search (genetic algorithm) for the CPSC 433 course scheduling problem. It implements the set-based model of our proposal: facts are complete valid schedules built from per-course genes, a state is a population of facts, and the control breeds from a fitness tier drawn by the environment.

Python 3.8 or newer, standard library only.

## Running

```
python3 main.py filename wminfilled wpref wpair wsecdiff penlecturemin pentutorialmin pennotpaired pensection [options]
python3 main.py input.txt 1 0 1 0 10 10 10 10
```

The eight integers are required, in this order, and may be 0. Optional settings can follow them:

| Option | Meaning | Default |
| --- | --- | --- |
| `--seed N` | random seed (the same seed gives the same run) | random |
| `--pmax N` | population limit P_max (and start population size P_0) | 50 |
| `--time S` | time limit T_max in seconds | 60 |
| `--steps N` | step limit N_max | 200000 |
| `--stall N` | stop after N steps without a better Eval (N_stall) | 10000 |
| `--mutation P` | probability p_m that the environment draws mutation | 0.5 |
| `--tries N` | tries R from the drawn tier before the fallback | 10 |
| `--candidates N` | genes sampled per mutation; the best valid new child is used (1 = one random gene) | 20 |
| `--uniform-course` | pick the course to mutate uniformly instead of weighted by its penalty | off |
| `--two-course P` | share of mutations that change two courses while the search is stuck (0 = never) | 0.1 |
| `--verbose` | print steps, stop reason, time and the best Eval of pop_0 to stderr | off |

## Input and output

**Input** is the instructor's text format: the ten section headers (`Name:`, `Lecture slots:`, `Tutorial slots:`, `Lectures:`, `Tutorials:`, `Not compatible:`, `Unwanted:`, `Preferences:`, `Pair:`, `Partial assignments:`) in that order, comma-separated rows, any spacing.

- Lecture slots are given as MO or TU, tutorial slots as MO, TU or FR. A lecture in MO meets Monday, Wednesday and Friday for 1 hour, a lecture in TU meets Tuesday and Thursday for 1.5 hours, a tutorial in MO or TU meets on both linked days for 1 hour, and a tutorial in FR meets on Friday for 2 hours.
- A slot not listed in the input does not exist (its maximum is 0).
- Rows that name an unknown item or slot under Not compatible, Unwanted, Preferences or Pair are ignored with a warning on stderr.
- Invalid input stops the program with `Error: ...` on stderr and exit code 1. This covers a partial assignment to a slot of the wrong type or of an unknown item, a malformed row, or CPSC 351 / 413 without a tutorial slot TU 18:00 for the CPSC 851 / 913 booking.

**Output** is the highest ranked fact of the final population (rank 1: lowest Eval, oldest on ties), printed as:

```
Eval-value: 12
CPSC 231 LEC 01        : TU, 9:30
CPSC 231 LEC 01 TUT 01 : MO, 8:00
...
```

- Lectures appear in alphabetical order, each followed by its own tutorials in alphabetical order.
- A tutorial shared by all lectures of a course (such as `SENG 300 TUT 01`) follows the course's last lecture.
- A booking with no lecture (such as `CPSC 851 TUT 01`) gets its own alphabetical place.
- Slots are printed with the day and time as written in the input file.
- If no valid schedule exists, the program prints `No valid schedule: ...` and exits with code 1.

## Where each part is

| File | What it implements | Proposal (section 2) |
| --- | --- | --- |
| `parser.py` | `Slot`, `Item`, `Course`, `InputData`; reads the input file, links tutorials to their lectures, adds the CPSC 851 / 913 bookings, and precomputes `overlaps` for every pair of slots | Preliminaries: notation, slots and overlap |
| `constraints.py` | `allowed(a)` (H4 to H7 and active learning), `Constr_local` (`checkLocalConstraints`), `Constr_global` (`checkGlobalConstraints`), the same split checked one course or one item at a time, and `SlotUsage` (running counts per slot) | Allowed slots; splitting the hard constraints |
| `population.py` | `Individual` (a fact I: one gene per course), `GenePool` (F_c), random genes, and the start population generator | Genes, facts, instantiating the search space |
| `evaluator.py` | `Eval` and its four parts, the weights, and the incremental Eval after a mutation | Evaluating an individual |
| `genetic.py` | `Environment` (e = (tau, op, r)), `Rule` (A -> B), rank, tiers, Mutation, Crossover, Delete, `fWert`, `fSelect`, and one control step K_set | Extension rules; 2.2 search process and control |
| `tools/benchmark.py` | runs the search on fixed generated instances with several seeds and prints the mean Eval; a development tool, not used by `main.py` | |
| `main.py` | the command line, the search instance (pop_0, G_set), the search loop, and the output | Search instance |
| `tests/` | unit and end-to-end tests, test inputs, sample populations, a reference checker and an instance generator | |

## How it fits together

1. **Parse** (`parseInputFile`): input file to `InputData`. CPSC 851 / 913 are added when CPSC 351 / 413 has a lecture, and `overlaps` is tabulated.
2. **Weights and penalties** from the command line are stored in `InputData` (`setWeights`, `setPenalties`).
3. **Allowed slots** (`buildAllowedSlots`): `allowed(a)` once per item.
4. **Gene pools** (`buildGenePools`): for each course, F_c is listed once if the course has at most 5000 combinations of allowed slots; otherwise genes are built on demand by randomized backtracking. A course with no valid gene means no valid schedule exists.
5. **Start population** (`initializePopulation`):
   - Courses are ordered most constrained first: fewest allowed slots, then most notcompatible statements, then 5XX courses, then fewest genes.
   - Each individual takes a random gene per course that keeps `Constr_global` true for the courses picked so far. A dead end starts the individual again.
   - Every individual is evaluated when it is created.
6. **Search loop** (`runSearch`), until G_set says stop:
   - `drawEnvironment` draws e = (tau, op, r), with tau weighted toward fit tiers.
   - `controlStep` asks `fSelect` for the rule, then applies pop' = (pop - A) u B.
   - `fSelect` returns Delete of the worst individual whenever |pop| > P_max (f_wert 0).
   - Otherwise it samples up to R breeding rules with the drawn operator and parents from tier tau (f_wert 1). Then it falls back to either operator with parents from the whole population (f_wert 2).
   - Mutation: the course is drawn with weight 1 + its penalty in the parent (`coursePenalty`), 20 genes are sampled for it, and the valid child with the lowest Eval that is not already in pop is used.
   - When the search is stuck (no better Eval for 1000 steps, or the last step found no new child), 10% of mutations change two courses at once: a course and one course that blocks its new gene (`mutateTwo`).
   - A one-course Mutation child only has its changed course checked against the rest, and its Eval is updated incrementally. A Crossover child and a two-course Mutation child are checked and evaluated in full.
7. **Output**: `SearchResult.best()` takes rank 1 of the final population, and `formatSchedule` prints it.

G_set(pop) = yes when one of these happens:
- the step count reaches N_max
- the run time reaches T_max
- the best Eval has not improved for N_stall steps
- no Mutation or Crossover produced a new valid child for 20 steps in a row

## Decisions beyond the proposal text

These are places where the proposal leaves a detail open, or where the code does the same thing a faster way.

- **Incremental checks.** Genes are built one item at a time with `checkLocalPlacement` / `checkGlobalPlacement`. These check only the constraints involving the new item. Tests confirm they give the same answer as the full checks.
- **Genes on demand.** A course with more than 5000 allowed slot combinations is not listed. For such a course, `sampleGene` builds a random gene by backtracking, which is close to uniform but not exactly uniform. The backtracking places the items with the fewest allowed slots first, and the course counts as having no gene only after 5 searches fail. (One search can run out of placements even though the course has genes; before this, the program sometimes printed "No valid schedule" for large inputs that have one.)
- **Directed Mutation sampling.** The proposal lets f_select sample a value-1 rule at random. We sample Mutation rules so that better ones are more likely: the course is drawn with weight 1 + `coursePenalty` (its preference, pair and section penalties; Eval_minfilled belongs to slots, so it is left out), and the best of `--candidates` sampled genes is used. The model, f_wert and the tiers are unchanged, and `--candidates 1 --uniform-course` gives the plain sampling of the proposal.
- **Two-course Mutation.** The proposal names two-course mutations as the fix for its known limitation (the valid space can be disconnected, so one-course steps cannot reach some schedules). The second course is one that blocks the first course's new gene: it has an item in one of the new slots, or an item notcompatible with one of the course's items. The schedule in between does not have to be valid. It needs a full Constr_global check, so it is only used when the search is stuck. With it, the proposal's example reaches its optimum I5 (Eval 1) in every run.
- **"No new valid child".** This is detected by sampling. f_select gives up after R tries plus 200 fallback tries, and the search stops after 20 such steps in a row.
- **Tier weights.** w = 0.7 / 0.3 for k = 2 (the trace), 0.5 / 0.3 / 0.2 for k = 3 (our choice, since the proposal only gives k = 2 and k = 4), and 0.4 / 0.3 / 0.2 / 0.1 for k = 4.
- **Pairs.** pair(a, b) is satisfied only when assign(a) = assign(b). Lecture and tutorial slots are different slots, so a lecture-tutorial pair always counts as not paired, even at the same day and time. This is the strict reading of the proposal; `sameSlot` in `evaluator.py` is the one place to change if the instructor reads it as "same day and time".
- **Duplicate preference rows.** If the same item and slot are listed twice, the last value is kept.
- **Missing TU 18:00 slot.** If CPSC 351 / 413 is present but the input has no tutorial slot TU 18:00, the program stops with an error. The booking could never be placed, so no valid schedule exists.
- **Parser warnings.** A tutorial naming a lecture that is not listed gets a warning, and is only shown with the shared tutorials in the output.

## Benchmark

`tools/benchmark.py` runs the search on fixed generated instances (60 and 120 courses) with seeds 1 to 5 and the same time limit, checks every result with the reference checker, and prints the mean Eval. Use it to check whether a change to the search really lowers Eval. `--set` tries other settings without editing code:

```
python3 tools/benchmark.py --time 10
python3 tools/benchmark.py --time 10 --set geneCandidates=1 penaltyWeighted=0
```

Mean Eval after 10 s (all weights 1, all penalties 10):

| Change | 60 courses | 120 courses |
| --- | --- | --- |
| Before the changes (gene pool fix only) | 187.2 | 485.4 |
| + course weighted by penalty | 180.4 | 439.6 |
| + best of 20 genes | 123.4 | 272.8 |
| + two-course mutation when stuck | 120.8 | 274.6 |

## Tests

From the repository root:

```
python3 -m unittest discover tests
```

There are 183 tests, which take about 20 seconds. With the `coverage` package installed, `python3 -m coverage run --source=. --omit='tests/*' -m unittest discover tests` followed by `python3 -m coverage report` shows 99% line coverage. The lines not covered are the `__repr__` methods and the `__main__` guard.

| File | Covers |
| --- | --- |
| `testParser.py` | every section of the input format, messy but valid input, and invalid input |
| `testConstraints.py` | `allowed(a)`, Constr_local by building genes, Constr_global, and Constr compared with the reference checker on every possible schedule of six small instances |
| `testPopulation.py` | gene pools (including pools built on demand never wrongly empty), single facts, then whole start populations (all valid, no duplicates) |
| `testEvaluator.py` | known Eval values (the proposal's Table 3 and the instructor's input), every part, the weights, and the incremental Eval |
| `testGenetic.py` | each operator, f_wert and f_select on the sample populations, many control steps (with plain sampling the proposal's trace never reaches I5), `coursePenalty` and the weighted course choice, best-of-k genes, and the two-course Mutation (the whole search finds I5) |
| `testMain.py` | command line, output format, each stop reason, end-to-end runs on `input.txt`, the brute-force optimum, and a 120-course instance |
| `referenceChecker.py` | an independent Constr and Eval written straight from the problem description, plus brute force |
| `samplePopulations.py`, `data/samplePopulations.json` | sample populations for the operator edge cases, each one described in the JSON file |
| `instanceGenerator.py` | random solvable instances in the input format (25 to 120 courses) |
| `data/` | `shortExample.txt` (copy of `input.txt`), `handoutExample.txt`, `proposalExample.txt`, `specialCases.txt` |

Each test file starts with a docstring listing the edge cases it covers.

## Hand trace of `input.txt`

This is the set-based search worked by hand on the instructor's sample, used as the expected result in `testMain.py`.

**allowed(a):**
- CPSC 231 LEC 01 and LEC 02 need active learning, so they can use only MO 9:00 and TU 9:30 (MO 8:00 has no AL rooms and is also unwanted for LEC 01).
- Their tutorials also need active learning, so they can use only tutorial MO 8:00 and TU 10:00 (FR 10:00 has no AL rooms).
- DATA 201 LEC 01 and LAB 01 are partially assigned to MO 8:00 and FR 10:00.
- SENG 300 LEC 01 and TUT 01 can use any slot of their type.

**Genes:**
- CPSC 231 has 2 genes.
  - The two lectures can not share MO 9:00 (one AL room), and both in TU 9:30 would force both tutorials into MO 8:00, which notcompatible forbids.
  - So one lecture is in MO 9:00 and the other in TU 9:30. The tutorial of the TU 9:30 lecture can not overlap it in TU 10:00, so it takes MO 8:00, and the other tutorial takes TU 10:00.
  - c1: LEC 01 MO 9:00, LEC 02 TU 9:30, TUT 01 TU 10:00, TUT 02 MO 8:00.
  - c2: LEC 01 TU 9:30, LEC 02 MO 9:00, TUT 01 MO 8:00, TUT 02 TU 10:00.
- DATA 201 has 1 gene (its partial assignments).
- SENG 300 has 7 genes (a lecture slot and a tutorial that does not overlap it).

**Facts:**
- Of the 2 x 1 x 7 = 14 combinations, only 2 satisfy Constr_global.
- SENG 300 LEC 01 is not compatible with either CPSC 231 lecture, which hold MO 9:00 and TU 9:30, so it must be in MO 8:00.
- SENG 300 TUT 01 then can not use tutorial MO 8:00 (it overlaps its own lecture) or TU 10:00 (it overlaps the CPSC 231 lecture in TU 9:30, which notcompatible forbids), so it takes FR 10:00.
- A = (c1, DATA, SENG MO 8:00 / FR 10:00) and B = (c2, DATA, SENG MO 8:00 / FR 10:00).

**Eval with all weights and penalties 1:**
- Both: lecture MO 9:00 holds 1 of its minimum 2, and tutorial MO 8:00 holds 1 of 2, so Eval_minfilled = 2. The pair (DATA 201 LEC 01, SENG 300 LEC 01) is in MO 8:00 for both. There is one section per slot, so Eval_secdiff = 0.
- A: CPSC 231 LEC 01 is not in TU 9:30 (10) and its tutorial is not in MO 8:00 (3), so Eval = 2 + 13 = **15**.
- B: CPSC 231 LEC 02 is not in TU 9:30 (10), so Eval = 2 + 10 = **12**.
- With `1 0 1 0 10 10 10 10`, only minfilled (2 x 10) and pair (0) count, so A = B = **20**.

**Search:**
- The generator orders DATA 201 (1 allowed slot), CPSC 231 (2), then SENG 300 (3). Only A and B exist, so pop_0 = {A, B} even with P_0 = 50.
- With |pop| = 2 and k = 2, the better individual is tier 1 and the other is tier 2.
- No rule can make a new child:
  - Mutating CPSC 231 turns A into B and B into A, which are already in pop (f_wert 3).
  - DATA 201 has no other gene.
  - Every other SENG 300 gene breaks Constr_global.
  - Crossover of A and B only differs in CPSC 231, so the child is a parent.
- G_set stops on "no new valid child" and returns rank 1: **B with Eval 12**, or under the handout's arguments whichever of A and B (both Eval 20) was created first.

The program gives the same result (checked by `TestProfessorInput` for several seeds):

```
$ python3 main.py input.txt 1 1 1 1 1 1 1 1
Eval-value: 12
CPSC 231 LEC 01        : TU, 9:30
CPSC 231 LEC 01 TUT 01 : MO, 8:00
CPSC 231 LEC 02        : MO, 9:00
CPSC 231 LEC 02 TUT 02 : TU, 10:00
DATA 201 LEC 01        : MO, 8:00
DATA 201 LEC 01 LAB 01 : FR, 10:00
SENG 300 LEC 01        : MO, 8:00
SENG 300 TUT 01        : FR, 10:00
```
