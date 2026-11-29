# Implements single item validity checks (allowed(a) for items that satisfy constraints H4 - H7 and active learning)
# Implements local validation to check individual course consistency (Constraint H2, incompatibility, 5XX courses)
# Implements global validation to check cross-course constraints (Constraint H1, cross-course constraints of H3, 5XX courses, and constraint H9)

class Slot:
    def __init__(self, name, slotType, days, startTime, endTime, maxCap, minCap, alMax=0):
        self.name = name
        self.slotType = slotType
        self.days = days
        self.startTime = startTime
        self.endTime = endTime
        self.maxCap = maxCap
        self.minCap = minCap
        self.alMax = alMax
    
def slotsOverlap(Slot1: Slot, Slot2: Slot) -> bool:
    """"Checks if two slots share the same time during the same day."""
    sharedDays = set(Slot1.days).intersection(set(Slot2.days))
    if not sharedDays:
        return False
    # Check if time intervals overlap
    if Slot1.endTime <= Slot2.startTime or Slot2.endTime <= Slot1.startTime:
        return False
    return True

def checkLocalConstraints(course, gene, inputData):
    """
    Checks Constr_local(c, g):
    - All items should be mapped to allowed slots that satisfy unary rules (including constraints H4-H7 and AL requirements)
    - (H1) Course-level item counts do not exceed slot capacities
    - (H2) Tutorial-lectures should not overlap
    - (H3) Internal incompatibilities within each course
    - (H8) 5XX course constraints
    """
    # Track slot usage within the local course for the H1 check
    slotLectureCount = {}
    slotTutorialCount = {}
    
    for item, slot in gene.items():
        # Unary check
        if slot not in inputData.allowed[item]:
            return False

        # Count items per slot
        if item.isLecture:
            slotLectureCount[slot] = slotLectureCount.get(slot, 0) + 1
        else:
            slotTutorialCount[slot] = slotTutorialCount.get(slot, 0) + 1

        # H1: The course alone cannot exceed capacity of any single slot
        for slot, count in slotLectureCount.items():
            if count > slot.maxCap:
                return False
        for slot, count in slotTutorialCount.items():
            if count > slot.maxCap:
                return False

        # H2: Check for overlapping lecture-tutorial pairs within the same course
        for lecture, tutorials in course.lectureToTutorials.items():
            lectureSlot = gene.get(lecture)
            if lectureSlot:
                for tutorial in tutorials:
                    tutorialSlot = gene.get(tutorial)
                    if tutorialSlot and slotsOverlap(lectureSlot, tutorialSlot):
                        return False

        # H3: notcompatible pairs where both items belong to the same course
        for (a, b) in inputData.notCompatiblePairs:
            if a in gene and b in gene:
                if slotsOverlap(gene[a], gene[b]):
                    return False

        # H8: 5XX course lectures in the same course
        if course.is5XX:
            lectures = course.getLectures()
            for i in range(len(lectures)):
                for j in range(i + 1, len(lectures)):
                    if slotsOverlap(gene[lectures[i]], gene[lectures[j]]):
                        return False
    return True