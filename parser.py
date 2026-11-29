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

def parseInputFile(filepath: str) -> InputData:
    """
    Parses the input text file. Made to extract sections like Courses, Slots, 
    NotCompatible, Preferences, and other global constraints.
    """
    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith('#')]

    # State manager
    sections = {
        "Name": [],
        "Lecture slots": [],
        "Tutorial slots": [],
        "Lectures": [],
        "Tutorials": [],
        "Not compatible": [],
        "Unwanted": [],
        "Preferences": [],
        "Pair": [],
        "Partial assignments": []
    }

    # Parses the input file by looking for keys (which end with a colon), going to the next line,
    # and storing all associated values of the key. Continues until end of file.
    currentKey = None
    for line in lines:
        # Saves the key as the entire line, minus the last character (the colon)
        if line.endswith(":") and line[:-1] in sections:
            currentKey = line[:-1]
            continue
        if currentKey:
            # Split values by comma, and strip whitespace
            values = [value.strip() for value in line.split(",")]
            sections[currentKey].append(values)
    
    # Parse Name

    # Parse Lecture Slots

    # Parse Tutorial Slots

    # Parse Lectures

    # Parse Tutorials

    # Don't forget to include CPSC 351/413 with 851/913 if needed

    # Parse Not Compatible

    # Parse Unwanted

    # Parse Preferences

    # Parse Pairs

    # Parse Partial Assignments
    
    return sections