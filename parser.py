# Reads the input file, extracts all relevant information such as lectures, tutorials, courses, slots, limits, and input constraints.
# Precomputes interval overlaps between all slot pairs

import sys
from typing import Dict, List, Optional, Set, Tuple

# Item and slot types
LECTURE = 'lecture'
TUTORIAL = 'tutorial'

# Days each slot meets on and its length in minutes, keyed by the day the input file names the slot by.
# Linked days are treated as one abstract slot, e.g. a lecture in MO meets Monday, Wednesday and Friday
LECTURE_SLOT_DAYS = {'MO': ('MO', 'WE', 'FR'), 'TU': ('TU', 'TH')}
LECTURE_SLOT_LENGTHS = {'MO': 60, 'TU': 90}
TUTORIAL_SLOT_DAYS = {'MO': ('MO', 'WE'), 'TU': ('TU', 'TH'), 'FR': ('FR',)}
TUTORIAL_SLOT_LENGTHS = {'MO': 60, 'TU': 60, 'FR': 120}

# All slots starting at 18:00 or later are evening slots
EVENING_START = 18 * 60

# Special tutorial bookings (H9): a lecture of the key course triggers a booking for the value course at TU 18:00
SPECIAL_BOOKINGS = {'CPSC 351': 'CPSC 851', 'CPSC 413': 'CPSC 913'}
SPECIAL_BOOKING_DAY = 'TU'
SPECIAL_BOOKING_TIME = 18 * 60

# Section headers of the input file, in the order they appear
SECTION_HEADERS = [
    "Name",
    "Lecture slots",
    "Tutorial slots",
    "Lectures",
    "Tutorials",
    "Not compatible",
    "Unwanted",
    "Preferences",
    "Pair",
    "Partial assignments"
]

class InputError(Exception):
    """Raised when the input file is invalid, so the program has to terminate with an error message."""
    pass

class Slot:
    def __init__(self, slotType: str, day: str, timeText: str, startTime: int, maxCap: int, minCap: int, alMax: int = 0):
        if slotType == LECTURE:
            days, length = LECTURE_SLOT_DAYS[day], LECTURE_SLOT_LENGTHS[day]
        else:
            days, length = TUTORIAL_SLOT_DAYS[day], TUTORIAL_SLOT_LENGTHS[day]

        self.slotType = slotType    # Either a lecture or tutorial
        self.day = day              # Day the input file names the slot by (MO, TU or FR)
        self.timeText = timeText    # Start time exactly as written in the input file, used for output
        self.name = f"{day} {formatTime(startTime)}"
        self.days = days            # Days of the week
        self.startTime = startTime  # Minutes after midnight
        self.endTime = startTime + length
        self.maxCap = maxCap        # lecturemax(s) or tutorialmax(s)
        self.minCap = minCap        # lecturemin(s) or tutorialmin(s)
        self.alMax = alMax          # ALlecturemax(s) or ALtutorialmax(s)

    def isLectureSlot(self) -> bool:
        return self.slotType == LECTURE

    def isEvening(self) -> bool:
        return self.startTime >= EVENING_START

    def outputName(self) -> str:
        """Day and time that identified the slot in the input file, e.g. 'MO, 8:00'."""
        return f"{self.day}, {self.timeText}"

    def __repr__(self):
        return f"Slot({self.name}, {self.slotType})"

class Item:
    def __init__(self, name: str, courseCode: str, itemType: str, isAL: bool = False,
                 lectureSection: Optional[str] = None, parentLectureName: Optional[str] = None):
        self.name = name
        self.courseCode = courseCode
        self.itemType = itemType
        self.isAL = isAL
        self.lectureSection = lectureSection            # Lecture number (e.g. '01'), None for a tutorial shared by all lectures
        self.parentLectureName = parentLectureName      # Lecture a tutorial belongs to, None if shared by all lectures
        self.hashValue = hash(name)                     # Items are hashed very often, so the hash is computed once

    def isLecture(self) -> bool:
        return self.itemType == LECTURE

    def isTutorial(self) -> bool:
        return self.itemType == TUTORIAL

    def requiresActiveLearning(self) -> bool:
        return self.isAL

    def courseNumber(self) -> Optional[int]:
        return parseCourseNumber(self.courseCode)

    def is5XX(self) -> bool:
        number = self.courseNumber()
        return number is not None and 500 <= number <= 599

    def isEveningSection(self) -> bool:
        """LEC9(a): true for a lecture with a LEC 9 number, or a tutorial of one."""
        return self.lectureSection is not None and self.lectureSection.startswith('9')

    def __repr__(self):
        return self.name

    def __hash__(self):
        return self.hashValue

    def __eq__(self, other):
        return isinstance(other, Item) and self.name == other.name

    def __lt__(self, other):
        return self.name < other.name

# A gene schedules all items of one course, and a schedule (assign) maps items to slots
Gene = Dict[Item, Slot]
Schedule = Dict[Item, Slot]

class Course:
    def __init__(self, courseCode: str):
        self.code = courseCode
        self.lectures: List[Item] = []
        self.tutorials: List[Item] = []
        self.lectureToTutorials: Dict[Item, List[Item]] = {}    # Tutorials each lecture must not overlap (H2)
        self.tutorialToLectures: Dict[Item, List[Item]] = {}    # The same relation seen from each tutorial

    def getAllItems(self) -> List[Item]:
        return self.lectures + self.tutorials

    def getLectures(self) -> List[Item]:
        return self.lectures

    def getTutorials(self) -> List[Item]:
        return self.tutorials

    def is5XX(self) -> bool:
        number = parseCourseNumber(self.code)
        return number is not None and 500 <= number <= 599

    def __repr__(self):
        return f"Course({self.code})"

class InputData:
    def __init__(self):
        self.name = ""
        self.courses: List[Course] = []
        self.items: List[Item] = []
        self.lectures: List[Item] = []
        self.tutorials: List[Item] = []
        self.slots: List[Slot] = []
        self.lectureSlots: List[Slot] = []
        self.tutorialSlots: List[Slot] = []

        # Constraints & Metadata
        self.allowed: Dict[Item, List[Slot]] = {}               # allowed(a), filled by constraints.buildAllowedSlots
        self.allowedSets: Dict[Item, Set[Slot]] = {}            # allowed(a) as sets, for fast membership checks
        self.notCompatiblePairs: Set[Tuple[Item, Item]] = set()
        self.notCompatibleByItem: Dict[Item, Set[Item]] = {}
        self.partialAssignments: Dict[Item, Slot] = {}
        self.unwanted: Set[Tuple[Item, Slot]] = set()
        self.preferences: Dict[Tuple[Item, Slot], int] = {}
        self.preferencesByItem: Dict[Item, Dict[Slot, int]] = {}  # The same preferences, grouped by item
        self.pairs: Set[Tuple[Item, Item]] = set()
        self.pairsByItem: Dict[Item, Set[Item]] = {}
        self.fiveXXLectures: List[Item] = []
        self.warnings: List[str] = []

        # Lookups by name: courses by course code, items by identifier, slots by (type, day, start time)
        self.courseLookup: Dict[str, Course] = {}
        self.itemLookup: Dict[str, Item] = {}
        self.slotLookup: Dict[Tuple[str, str, int], Slot] = {}

        # Precomputed overlaps(s1, s2) for every pair of slots
        self.overlapTable: Dict[Tuple[Slot, Slot], bool] = {}

        # Penalities
        self.penaltyLectureMin = 1
        self.penaltyTutorialMin = 1
        self.penaltyNotPaired = 1
        self.penaltySection = 1

        # Weights of the four Eval parts
        self.weightMinFilled = 1
        self.weightPref = 1
        self.weightPair = 1
        self.weightSecDiff = 1

    def overlaps(self, slot1: Slot, slot2: Slot) -> bool:
        """overlaps(s1, s2) from the precomputed table."""
        return self.overlapTable[(slot1, slot2)]

    def hasCourse(self, courseCode: str) -> bool:
        return courseCode in self.courseLookup

    def getCourse(self, courseCode: str) -> Optional[Course]:
        return self.courseLookup.get(courseCode)

    def getItem(self, name: str) -> Optional[Item]:
        return self.itemLookup.get(normalizeIdentifier(name))

    def getTutorial(self, name: str) -> Optional[Item]:
        item = self.getItem(name)
        return item if item is not None and item.isTutorial() else None

    def getSlot(self, slotType: str, day: str, startTime: int) -> Optional[Slot]:
        return self.slotLookup.get((slotType, day, startTime))

    def setPenalties(self, penaltyLectureMin: int, penaltyTutorialMin: int, penaltyNotPaired: int, penaltySection: int):
        self.penaltyLectureMin = penaltyLectureMin
        self.penaltyTutorialMin = penaltyTutorialMin
        self.penaltyNotPaired = penaltyNotPaired
        self.penaltySection = penaltySection

    def setWeights(self, weightMinFilled: int, weightPref: int, weightPair: int, weightSecDiff: int):
        self.weightMinFilled = weightMinFilled
        self.weightPref = weightPref
        self.weightPair = weightPair
        self.weightSecDiff = weightSecDiff

    def addWarning(self, message: str):
        """Records a warning and prints it, without stopping the program."""
        self.warnings.append(message)
        print(f"Warning: {message}", file=sys.stderr)

def slotsOverlap(slot1: Slot, slot2: Slot) -> bool:
    """Checks if two slots share the same time during the same day."""
    sharedDays = set(slot1.days).intersection(set(slot2.days))
    if not sharedDays:
        return False
    # Check if time intervals overlap (slots that directly follow each other do not overlap)
    if slot1.endTime <= slot2.startTime or slot2.endTime <= slot1.startTime:
        return False
    return True

def formatTime(minutes: int) -> str:
    """Formats minutes after midnight as h:mm, e.g. 480 -> '8:00'."""
    return f"{minutes // 60}:{minutes % 60:02d}"

def parseTime(text: str) -> int:
    """Parses a time written as h:mm or hh:mm into minutes after midnight."""
    parts = text.strip().split(":")
    if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
        raise InputError(f"'{text}' is not a valid time")
    hours, minutes = int(parts[0]), int(parts[1])
    if hours > 23 or minutes > 59:
        raise InputError(f"'{text}' is not a valid time")
    return hours * 60 + minutes

def parseCourseNumber(courseCode: str) -> Optional[int]:
    """Course number of a course code, e.g. 'CPSC 231' -> 231. None if it is not a number."""
    parts = courseCode.split()
    if len(parts) < 2 or not parts[1].isdigit():
        return None
    return int(parts[1])

def normalizeIdentifier(text: str) -> str:
    """Removes extra spaces, so that 'CPSC  231 LEC 01 ' and 'CPSC 231 LEC 01' are the same identifier."""
    return " ".join(text.split())

def parseIdentifier(name: str, itemType: str) -> Tuple[str, Optional[str], Optional[str]]:
    """
    Splits a lecture or tutorial identifier into (courseCode, lectureSection, parentLectureName).
    Lectures have the form 'CPSC 231 LEC 01'. Tutorials have the form 'CPSC 231 LEC 01 TUT 01'
    (or LAB), or 'CPSC 231 TUT 01' when the tutorial is shared by all lectures of the course.
    """
    tokens = name.split()
    if len(tokens) < 4:
        raise InputError(f"'{name}' is not a valid {itemType} identifier")
    courseCode = f"{tokens[0]} {tokens[1]}"
    rest = [token.upper() for token in tokens[2:]]

    if itemType == LECTURE:
        if len(rest) != 2 or rest[0] != 'LEC':
            raise InputError(f"'{name}' is not a valid lecture identifier")
        return courseCode, tokens[3], None

    if len(rest) == 2 and rest[0] in ('TUT', 'LAB'):
        return courseCode, None, None
    if len(rest) == 4 and rest[0] == 'LEC' and rest[2] in ('TUT', 'LAB'):
        return courseCode, tokens[3], " ".join(tokens[:4])
    raise InputError(f"'{name}' is not a valid tutorial identifier")

def parseInteger(text: str, description: str) -> int:
    """Parses a non-negative integer, or raises an InputError naming what was being read."""
    value = text.strip()
    if not value.isdigit():
        raise InputError(f"{description} '{text}' is not a non-negative integer")
    return int(value)

def splitRow(line: str) -> List[str]:
    """Splits a table row by commas and strips the whitespace around every field."""
    values = [value.strip() for value in line.split(",")]
    # A trailing comma leaves an empty last field, which carries no information
    while values and values[-1] == "":
        values.pop()
    return values

def readSections(filepath: str) -> Dict[str, List[str]]:
    """
    Reads the input file and returns the rows of every section, keyed by its header.
    Headers are lines that end with a colon and name a section. Empty lines are skipped.
    """
    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f]

    # State manager
    sections = {header: [] for header in SECTION_HEADERS}
    headerLookup = {header.lower(): header for header in SECTION_HEADERS}

    # Parses the input file by looking for keys (which end with a colon), going to the next line,
    # and storing all associated values of the key. Continues until end of file.
    currentKey = None
    for line in lines:
        if not line or line.startswith('#'):
            continue
        # Saves the key as the entire line, minus the last character (the colon)
        if line.endswith(":") and normalizeIdentifier(line[:-1]).lower() in headerLookup:
            currentKey = headerLookup[normalizeIdentifier(line[:-1]).lower()]
            continue
        if currentKey is None:
            raise InputError(f"Line '{line}' appears before the first section header")
        sections[currentKey].append(line)

    return sections

def parseSlots(rows: List[str], slotType: str, inputData: InputData):
    """Parses 'Day, Start time, max, min, almax' rows into lecture or tutorial slots."""
    validDays = LECTURE_SLOT_DAYS if slotType == LECTURE else TUTORIAL_SLOT_DAYS
    for row in rows:
        values = splitRow(row)
        if len(values) != 5:
            raise InputError(f"{slotType.capitalize()} slot row '{row}' must have 5 fields")
        day = values[0].upper()
        if day not in validDays:
            raise InputError(f"'{values[0]}' is not a valid day for a {slotType} slot (row '{row}')")
        startTime = parseTime(values[1])
        maxCap = parseInteger(values[2], f"Maximum of slot {day} {values[1]}")
        minCap = parseInteger(values[3], f"Minimum of slot {day} {values[1]}")
        alMax = parseInteger(values[4], f"Active learning maximum of slot {day} {values[1]}")

        key = (slotType, day, startTime)
        if key in inputData.slotLookup:
            inputData.addWarning(f"{slotType.capitalize()} slot {day} {values[1]} is listed twice, keeping the first entry")
            continue
        if alMax > maxCap:
            inputData.addWarning(f"{slotType.capitalize()} slot {day} {values[1]} has more active learning rooms than rooms")

        slot = Slot(slotType, day, values[1], startTime, maxCap, minCap, alMax)
        inputData.slotLookup[key] = slot
        inputData.slots.append(slot)
        if slotType == LECTURE:
            inputData.lectureSlots.append(slot)
        else:
            inputData.tutorialSlots.append(slot)

def addItem(item: Item, inputData: InputData):
    """Adds an item to the input data and to its course, creating the course if needed."""
    inputData.itemLookup[item.name] = item
    inputData.items.append(item)
    course = inputData.courseLookup.get(item.courseCode)
    if course is None:
        course = Course(item.courseCode)
        inputData.courseLookup[item.courseCode] = course
        inputData.courses.append(course)
    if item.isLecture():
        inputData.lectures.append(item)
        course.lectures.append(item)
    else:
        inputData.tutorials.append(item)
        course.tutorials.append(item)

def parseItems(rows: List[str], itemType: str, inputData: InputData):
    """Parses 'Identifier, alrequired' rows into lectures or tutorials."""
    for row in rows:
        values = splitRow(row)
        if len(values) not in (1, 2):
            raise InputError(f"{itemType.capitalize()} row '{row}' must have 2 fields")
        name = normalizeIdentifier(values[0])
        if len(values) == 1:
            inputData.addWarning(f"{name} has no alrequired value, assuming false")
            isAL = False
        elif values[1].lower() in ('true', 'false'):
            isAL = values[1].lower() == 'true'
        else:
            raise InputError(f"alrequired value '{values[1]}' of {name} must be true or false")

        if name in inputData.itemLookup:
            inputData.addWarning(f"{name} is listed twice, keeping the first entry")
            continue
        courseCode, lectureSection, parentLectureName = parseIdentifier(name, itemType)
        addItem(Item(name, courseCode, itemType, isAL, lectureSection, parentLectureName), inputData)

def addSpecialBookings(inputData: InputData):
    """
    H9: if a lecture of CPSC 351 (resp. CPSC 413) is in Lectures, the tutorial CPSC 851 TUT 01
    (resp. CPSC 913 TUT 01) is added with partassign = TU 18:00.
    """
    for lectureCourse, bookingCourse in SPECIAL_BOOKINGS.items():
        if not any(lecture.courseCode == lectureCourse for lecture in inputData.lectures):
            continue
        slot = inputData.getSlot(TUTORIAL, SPECIAL_BOOKING_DAY, SPECIAL_BOOKING_TIME)
        if slot is None:
            raise InputError(f"{lectureCourse} requires the booking {bookingCourse} TUT 01 in tutorial slot TU 18:00, "
                             f"which is not in the input")
        name = f"{bookingCourse} TUT 01"
        booking = inputData.getItem(name)
        if booking is None:
            booking = Item(name, bookingCourse, TUTORIAL)
            addItem(booking, inputData)
        inputData.partialAssignments[booking] = slot

def linkTutorials(inputData: InputData):
    """Fills lectureToTutorials: each tutorial belongs to its named lecture, or to every lecture of its course."""
    for course in inputData.courses:
        course.lectureToTutorials = {lecture: [] for lecture in course.lectures}
        course.tutorialToLectures = {tutorial: [] for tutorial in course.tutorials}
        for tutorial in course.tutorials:
            if tutorial.parentLectureName is None:
                for lecture in course.lectures:
                    course.lectureToTutorials[lecture].append(tutorial)
                    course.tutorialToLectures[tutorial].append(lecture)
                continue
            parent = inputData.getItem(tutorial.parentLectureName)
            if parent is None or not parent.isLecture():
                inputData.addWarning(f"{tutorial.name} belongs to {tutorial.parentLectureName}, which is not listed under Lectures")
                continue
            course.lectureToTutorials[parent].append(tutorial)
            course.tutorialToLectures[tutorial].append(parent)

def lookupItems(values: List[str], row: str, section: str, inputData: InputData) -> Optional[Tuple[Item, Item]]:
    """Looks up the two items of a 'Not compatible' or 'Pair' row. Returns None (with a warning) if the row is unusable."""
    if len(values) != 2:
        raise InputError(f"{section} row '{row}' must have 2 fields")
    a, b = inputData.getItem(values[0]), inputData.getItem(values[1])
    if a is None or b is None:
        missing = values[0] if a is None else values[1]
        inputData.addWarning(f"{section} row '{row}' names {missing}, which is not listed, ignoring the row")
        return None
    if a == b:
        inputData.addWarning(f"{section} row '{row}' names the same item twice, ignoring the row")
        return None
    return (a, b) if a.name < b.name else (b, a)

def parseNotCompatible(rows: List[str], inputData: InputData):
    """Parses 'Identifier, Identifier' rows. Incompatibilities are symmetric, so each pair is stored once."""
    for row in rows:
        pair = lookupItems(splitRow(row), row, "Not compatible", inputData)
        if pair is None:
            continue
        a, b = pair
        inputData.notCompatiblePairs.add(pair)
        inputData.notCompatibleByItem.setdefault(a, set()).add(b)
        inputData.notCompatibleByItem.setdefault(b, set()).add(a)

def parsePairs(rows: List[str], inputData: InputData):
    """Parses 'Identifier, Identifier' rows. Each pair is stored once, so it is only counted once by Eval."""
    for row in rows:
        pair = lookupItems(splitRow(row), row, "Pair", inputData)
        if pair is None:
            continue
        a, b = pair
        inputData.pairs.add(pair)
        inputData.pairsByItem.setdefault(a, set()).add(b)
        inputData.pairsByItem.setdefault(b, set()).add(a)

def lookupItemSlot(item: Item, day: str, timeText: str) -> Tuple[str, str, int]:
    """Key of the slot an item refers to: lectures refer to lecture slots and tutorials to tutorial slots."""
    return (item.itemType, day.strip().upper(), parseTime(timeText))

def parseUnwanted(rows: List[str], inputData: InputData):
    """Parses 'Identifier, Slot day, Slot time' rows into unwanted(a, s)."""
    for row in rows:
        values = splitRow(row)
        if len(values) != 3:
            raise InputError(f"Unwanted row '{row}' must have 3 fields")
        item = inputData.getItem(values[0])
        if item is None:
            inputData.addWarning(f"Unwanted row '{row}' names {values[0]}, which is not listed, ignoring the row")
            continue
        slot = inputData.slotLookup.get(lookupItemSlot(item, values[1], values[2]))
        if slot is None:
            # A slot that is not in the input can not be used anyway
            inputData.addWarning(f"Unwanted row '{row}' names a slot that is not a {item.itemType} slot, ignoring the row")
            continue
        inputData.unwanted.add((item, slot))

def parsePreferences(rows: List[str], inputData: InputData):
    """Parses 'Slot day, Slot time, Identifier, Preference value' rows into preference(a, s)."""
    for row in rows:
        values = splitRow(row)
        if len(values) != 4:
            raise InputError(f"Preference row '{row}' must have 4 fields")
        item = inputData.getItem(values[2])
        if item is None:
            inputData.addWarning(f"Preference row '{row}' names {values[2]}, which is not listed, ignoring the row")
            continue
        slot = inputData.slotLookup.get(lookupItemSlot(item, values[0], values[1]))
        if slot is None:
            inputData.addWarning(f"Preference row '{row}' does not refer to a valid {item.itemType} slot, ignoring the row")
            continue
        if not values[3].isdigit():
            inputData.addWarning(f"Preference row '{row}' has a value that is not a natural number, ignoring the row")
            continue
        if (item, slot) in inputData.preferences:
            inputData.addWarning(f"Preference for {item.name} in {slot.name} is listed twice, keeping the last entry")
        inputData.preferences[(item, slot)] = int(values[3])
        inputData.preferencesByItem.setdefault(item, {})[slot] = int(values[3])

def parsePartialAssignments(rows: List[str], inputData: InputData):
    """
    Parses 'Identifier, Slot day, Slot time' rows into partassign(a). An entry naming an unknown item, or
    a slot of the wrong type, is invalid and terminates the program.
    """
    for row in rows:
        values = splitRow(row)
        if len(values) != 3:
            raise InputError(f"Partial assignment row '{row}' must have 3 fields")
        item = inputData.getItem(values[0])
        if item is None:
            raise InputError(f"Partial assignment row '{row}' names {values[0]}, which is not listed")
        slot = inputData.slotLookup.get(lookupItemSlot(item, values[1], values[2]))
        if slot is None:
            raise InputError(f"Partial assignment row '{row}' assigns a {item.itemType} to a slot that is not a {item.itemType} slot")
        previous = inputData.partialAssignments.get(item)
        if previous is not None and previous is not slot:
            raise InputError(f"{item.name} is partially assigned to both {previous.name} and {slot.name}")
        inputData.partialAssignments[item] = slot

def computeOverlaps(inputData: InputData):
    """Precomputes overlaps(s1, s2) for every pair of slots."""
    for slot1 in inputData.slots:
        for slot2 in inputData.slots:
            inputData.overlapTable[(slot1, slot2)] = slotsOverlap(slot1, slot2)

def parseInputFile(filepath: str) -> InputData:
    """
    Parses the input text file. Made to extract sections like Courses, Slots,
    NotCompatible, Preferences, and other global constraints.
    Raises an InputError if the file is invalid.
    """
    sections = readSections(filepath)
    inputData = InputData()

    # Parse Name
    inputData.name = sections["Name"][0] if sections["Name"] else ""

    # Parse Lecture Slots
    parseSlots(sections["Lecture slots"], LECTURE, inputData)

    # Parse Tutorial Slots
    parseSlots(sections["Tutorial slots"], TUTORIAL, inputData)

    # Parse Lectures
    parseItems(sections["Lectures"], LECTURE, inputData)

    # Parse Tutorials
    parseItems(sections["Tutorials"], TUTORIAL, inputData)

    # Include CPSC 851/913 if CPSC 351/413 is present, then link every tutorial to its lectures
    addSpecialBookings(inputData)
    linkTutorials(inputData)

    # Parse Not Compatible
    parseNotCompatible(sections["Not compatible"], inputData)

    # Parse Unwanted
    parseUnwanted(sections["Unwanted"], inputData)

    # Parse Preferences
    parsePreferences(sections["Preferences"], inputData)

    # Parse Pairs
    parsePairs(sections["Pair"], inputData)

    # Parse Partial Assignments
    parsePartialAssignments(sections["Partial assignments"], inputData)

    # Precompute overlaps between all slot pairs, and the lectures of 5XX courses (H8)
    computeOverlaps(inputData)
    inputData.fiveXXLectures = [lecture for lecture in inputData.lectures if lecture.is5XX()]

    return inputData
