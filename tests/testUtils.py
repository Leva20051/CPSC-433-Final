# Shared helpers for the unit tests: makes the implementation importable, locates the test data,
# loads input files with their warnings silenced, and writes temporary input files for error cases.
# Run all tests from the repository root with: python3 -m unittest discover tests

import contextlib
import io
import os
import sys
import tempfile

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TESTS_DIR)
DATA_DIR = os.path.join(TESTS_DIR, "data")

# Make the implementation modules (parser.py, constraints.py, ...) importable from the tests
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from parser import InputData, parseInputFile

def dataPath(fileName: str) -> str:
    """Path of a file in tests/data."""
    return os.path.join(DATA_DIR, fileName)

def loadInput(fileName: str) -> InputData:
    """Parses a file in tests/data. Warnings are still recorded in InputData.warnings but not printed."""
    with contextlib.redirect_stderr(io.StringIO()):
        return parseInputFile(dataPath(fileName))

@contextlib.contextmanager
def temporaryInput(content: str):
    """Writes content to a temporary input file and yields its path, deleting the file afterwards."""
    handle, path = tempfile.mkstemp(suffix=".txt", text=True)
    try:
        with os.fdopen(handle, 'w') as f:
            f.write(content)
        yield path
    finally:
        os.remove(path)

def parseText(content: str) -> InputData:
    """Parses input file content given as a string, with warnings silenced."""
    with temporaryInput(content) as path:
        with contextlib.redirect_stderr(io.StringIO()):
            return parseInputFile(path)

def buildInputText(lectureSlots: str = "", tutorialSlots: str = "", lectures: str = "", tutorials: str = "",
                   notCompatible: str = "", unwanted: str = "", preferences: str = "", pairs: str = "",
                   partialAssignments: str = "") -> str:
    """Builds the text of an input file from the rows of each section."""
    return (f"Name:\nGenerated\n\nLecture slots:\n{lectureSlots}\n\nTutorial slots:\n{tutorialSlots}\n\n"
            f"Lectures:\n{lectures}\n\nTutorials:\n{tutorials}\n\nNot compatible:\n{notCompatible}\n\n"
            f"Unwanted:\n{unwanted}\n\nPreferences:\n{preferences}\n\nPair:\n{pairs}\n\n"
            f"Partial assignments:\n{partialAssignments}\n")
