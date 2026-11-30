# Loads the sample populations of tests/data/samplePopulations.json into Individuals.
# Each population lists its members in creation order, which decides rank(I) when two Evals tie.

import json
from typing import Dict, List, Tuple

import testUtils
from testUtils import dataPath, loadInput
from parser import LECTURE, TUTORIAL, InputData, parseTime
from constraints import buildAllowedSlots, courseGenes
from population import Individual
from evaluator import evaluateIndividual

with open(dataPath("samplePopulations.json")) as f:
    SAMPLES = json.load(f)

def buildSchedule(placements: Dict[str, str], data: InputData):
    """Turns {item name: 'lecture MO 8:00'} into a schedule of Items and Slots."""
    schedule = {}
    for name, slotText in placements.items():
        slotType, day, time = slotText.split()
        schedule[data.getItem(name)] = data.getSlot(LECTURE if slotType == "lecture" else TUTORIAL, day, parseTime(time))
    return schedule

def makeIndividual(group: str, name: str, data: InputData) -> Individual:
    """A new, evaluated Individual for one named schedule of a sample group."""
    schedule = buildSchedule(SAMPLES[group]["individuals"][name], data)
    individual = Individual(courseGenes(schedule, data), data)
    evaluateIndividual(individual, data)
    return individual

def loadGroup(group: str) -> InputData:
    """The parsed input of a sample group, with allowed(a) computed."""
    data = loadInput(SAMPLES[group]["input"])
    buildAllowedSlots(data)
    return data

def loadPopulation(group: str, population: str, data: InputData = None) -> Tuple[InputData, List[Individual], Dict[str, Individual]]:
    """A sample population: (input data, the population in creation order, its individuals by name)."""
    if data is None:
        data = loadGroup(group)
    members = SAMPLES[group]["populations"][population]["members"]
    byName = {name: makeIndividual(group, name, data) for name in members}
    return data, [byName[name] for name in members], byName
