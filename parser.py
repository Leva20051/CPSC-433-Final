# Reads the input file, extracts all relevant information such as lectures, tutorials, courses, slots, limits, and input constraints.
# Precomputes interval overlaps between all slot pairs

class Slot:
    def __init__(self, name, slotType, days, startTime, endTime, maxCap, minCap, alMax=0):
        self.name = name
        self.slotType = slotType    # Either a lecture or tutorial
        self.days = days            # Days of the week
        self.startTime = startTime 
        self.endTime = endTime
        self.maxCap = maxCap
        self.minCap = minCap
        self.alMax = alMax

    def __repr__(self):
        return f"Slot({self.name}, {self.slotType})"

class Item: 
    def __init__(self, name, courseCode, itemType, isAL=False):
        self.name = name
        self.courseCode = courseCode
        self.itemType = itemType
        self.isAL = isAL

    def isLecture(self):
        return self.itemType == 'lecture'

    def requiresActiveLearning(self):
        return self.isAL

    def __repr__(self):
        return self.name

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return isinstance(other, Item) and self.name == other.name

class Course: 
    def __init__(self, courseCode):
        self.code = courseCode
        self.lectures = []
        self.tutorials = []
        self.lectureToTutorials = {}

    def getAllItems(self):
        return self.lectures + self.tutorials

class InputData:
    def __init__(self):
        self.courses = []
        self.items = []
        self.slots = []
        self.lectureSlots = []
        self.tutorialSlots = []

        # Constraints & Metadata
        self.allowed = {}
        self.notAllowed = []
        self.notCompatiblePairs = set()
        self.partialAssignments = {}
        self.unwanted = set()
        self.preferences = {}
        self.pairs = set()

        # Capacities and limits are mapped by the slot name
        self.slotLookup = {}

        # Penalities
        self.penaltyLectureMin = 1
        self.penaltyTutorialMin = 1
        self.penaltyNotPaired = 1
        self.penaltySection = 1

    def slotsOverlap(Slot1: Slot, Slot2: Slot) -> bool:
        """"Checks if two slots share the same time during the same day."""
        sharedDays = set(Slot1.days).intersection(set(Slot2.days))
        if not sharedDays:
            return False
        # Check if time intervals overlap
        if Slot1.endTime <= Slot2.startTime or Slot2.endTime <= Slot1.startTime:
            return False
        return True
        