# Defines the Individual class containing one gene per course (I[c]) and its overal schedule mapping
# Implements the randomized start population generator (pop_0), taking courses most-constrained first, then restarting on dead ends

import random
from constraints import checkLocalConstraints, checkGlobalConstraints

class Individual:
    def __init__(self, genes: dict, inputData):
        """
        An individual is a representation of a complete schedule, which is saved as a 
        dictionary that maps every item (lecture/tutorial) to a Slot.
        genes: a dictionary where key = courseCode and value = geneDict (item -> slot)
        """
        self.courseGenes = genes
        self.fullSchedule = {}
        for geneDict in genes.values():
            self.fullSchedule.update(geneDict)
        
        self.evalScore = None # Used by evaluator.py

    def generateCourseGenes(course, inputData):
        """
        Builds F_c: Contains all valid genes (schedules for course c) that satisfy Constr_local.
        Places items one at a time, and backtracks if it hits a dead end
        """
        validGenes = []
        items = course.getAllItems() # All lectures and tutorials for this course
        
        def backtrack(itemIndex, currentGene):
            # Base Case: If all items have been assigned a slot
            if itemIndex == len(items):
                # Check local constraints for the complete gene
                if checkLocalConstraints(currentGene, course, inputData):
                    validGenes.append(currentGene.copy())
                return
            
            item = items[itemIndex]
            # Get allowed slots for this item
            for slot in inputData.allowed[item]:
                currentGene[item] = slot
                # Prune early if local constraints are violated
                if checkLocalConstraints(course, currentGene, inputData):
                    backtrack(itemIndex + 1, currentGene)
                # Remove the current assignment to try the next slot
                del currentGene[item]
            
        backtrack(0, {})
        return validGenes

    def initializePopulation(courses, P_max, inputData):
        """
        Builds P_0 individuals. Orders courses by the most constrained first (fewest valid genes),
        picks random compatible genes that satisfy Constr_global, and restarts on dead ends.
        """
        population = []

        # Pre-generate F_c for all courses
        validCourses = {}
        for course in courses:
            validCourses[course.name] = generateCourseGenes(course, inputData)
            # If any course has no valid genes, return empty population (no solution exists)
            if not validCourses[course.name]:
                raise ValueError(f"Course {course.name} has no valid local genes, meaning no valid schedule exists.")

        # Order the courses by whichever is the most constrained first
        sortedCourses = sorted(courses, key=lambda c: len(validCourses[c.name]))

        attempts = 0
        # Set a hard limit on attempts to prevent infinite loops
        maxAttempts = P_max * 50

        while len(population) < P_max and attempts < maxAttempts:
            attempts += 1
            individualGenes = {}
            partialSchedule = {}
            validIndividual = True

            for course in sortedCourses:
                genes = validCourses[course.name]
                random.shuffle(genes)

                chosenGene = None
                for gene in genes:
                    # Test if adding this gene would violate global constraints so far
                    testSchedule = partialSchedule.copy()
                    testSchedule.update(gene)
                    if checkPartialGlobalConstraints(testSchedule, inputData):
                        chosenGene = gene
                        break
                
                if chosenGene is None:
                    validIndividual = False
                    break
                else:
                    individualGenes[course.name] = chosenGene
                    partialSchedule.update(chosenGene)

            if validIndividual:
                newIndividual = Individual(individualGenes, inputData)
                # Make sure the individual doesn't already exist in the population
                if newIndividual not in population:
                    population.append(newIndividual)

        return population

    def checkPartialGlobalConstraints(partialSchedule, inputData):
        """
        Helper to check if global capacities and rules are not violated on a partial schedule.
        """
        slotLectureCounts = {}
        slotTutorialCounts = {}

        for item, slot in partialSchedule.items():
            if item.isLecture():
                slotLectureCounts[slot] = slotLectureCounts.get(slot, 0) + 1
                if slotLectureCounts[slot] > slot.maxCap:
                    return False
            else:
                slotTutorialCounts[slot] = slotTutorialCounts.get(slot, 0) + 1
                if slotTutorialCounts[slot] > slot.maxCap:
                    return False
        
        # Check cross-course notcompatible rules where both items are already placed
        for (a, b) in inputData.notCompatiblePairs:
            if a in partialSchedule and b in partialSchedule:
                if inputData.slotsOverlap(partialSchedule[a], partialSchedule[b]):
                    return False
        return True