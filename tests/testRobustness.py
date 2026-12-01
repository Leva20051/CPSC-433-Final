"""
Robustness tests: unusual but plausible input files, degenerate instances, and command line behaviour that the
other test files do not cover. The instructor's files may come from Windows, may have no courses at all, and may be
run with unusual options, so none of these should crash.

Tests marked (known gap) fail on the current code. Each one describes behaviour the program should have, and the
failure shows a real bug.

Edge cases covered:
- File format: Windows line endings, UTF-8 byte order mark (known gap), headers in other capitals or with trailing
  spaces, comment lines, blank lines inside a section, tabs around fields, a missing last newline, optional sections
  left out completely, trailing commas on every kind of row
- Degenerate instances: no items at all (known gap), no courses but slots with minimums, tutorial-only courses,
  a lecture without any tutorial slot, a tutorial without any tutorial slot, a slot with capacity 0, slot minimums
  that can never be met
- Command line: options before the positional arguments, huge weights, all weights 0, all penalties 0, --pmax 1,
  --pmax 0 (known gap), --time 0 (known gap), a directory given as the input file, the same seed giving the same
  output in one process and in processes with different hash seeds
"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest

import testUtils
from testUtils import ROOT_DIR, buildInputText, dataPath, parseText, temporaryInput
from instanceGenerator import generateInstanceText
from parser import parseInputFile
from main import main

PROFESSOR_INPUT = os.path.join(ROOT_DIR, "input.txt")

def runMain(argv):
    """Runs main and returns (exit code, stdout, stderr). Exceptions are not caught, so a crash fails the test."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue().strip(), err.getvalue()

@contextlib.contextmanager
def temporaryBytes(content: bytes):
    """Writes raw bytes to a temporary input file and yields its path."""
    handle, path = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(content)
        yield path
    finally:
        os.remove(path)

def parseBytes(content: bytes):
    with temporaryBytes(content) as path:
        with contextlib.redirect_stderr(io.StringIO()):
            return parseInputFile(path)

def itemNames(data) -> list:
    return [item.name for item in data.items]

SHORT_TEXT = open(dataPath("shortExample.txt")).read()

class TestFileFormats(unittest.TestCase):

    def testWindowsLineEndings(self):
        crlf = parseBytes(SHORT_TEXT.replace("\n", "\r\n").encode())
        reference = parseText(SHORT_TEXT)
        self.assertEqual(itemNames(crlf), itemNames(reference))
        self.assertEqual(len(crlf.preferences), len(reference.preferences))
        self.assertEqual(crlf.warnings, [])
        self.assertEqual([slot.timeText for slot in crlf.slots], [slot.timeText for slot in reference.slots])

    def testOldMacLineEndings(self):
        # Python's text mode translates a lone \r too
        data = parseBytes(SHORT_TEXT.replace("\n", "\r").encode())
        self.assertEqual(itemNames(data), itemNames(parseText(SHORT_TEXT)))

    def testUtf8ByteOrderMark(self):
        """(known gap) Notepad can save UTF-8 with a BOM; the file must still parse."""
        data = parseBytes(b"\xef\xbb\xbf" + SHORT_TEXT.encode())
        self.assertEqual(data.name, "ShortExample")
        self.assertEqual(len(data.items), 8)

    def testHeadersInOtherCapitalsAndWithTrailingSpaces(self):
        text = (SHORT_TEXT.replace("Lectures:", "LECTURES:").replace("Pair:", "pair:   ")
                .replace("Not compatible:", "NOT   COMPATIBLE:").replace("Name:", "  Name:"))
        data = parseText(text)
        self.assertEqual(len(data.lectures), 4)
        self.assertEqual(len(data.pairs), 1)
        self.assertEqual(len(data.notCompatiblePairs), 5)
        self.assertEqual(data.name, "ShortExample")

    def testCommentLinesAndBlankLinesInsideSections(self):
        lines = SHORT_TEXT.split("\n")
        text = "\n".join(line + "\n\n# a comment line\n" if line.startswith("CPSC 231 LEC 01,") else line for line in lines)
        data = parseText(text)
        self.assertEqual(itemNames(data), itemNames(parseText(SHORT_TEXT)))
        self.assertEqual(data.warnings, [])

    def testTabsAndNoFinalNewline(self):
        text = SHORT_TEXT.replace(", ", ",\t").rstrip("\n")
        data = parseText(text)
        self.assertEqual(len(data.items), 8)
        self.assertEqual(data.partialAssignments[data.getItem("DATA 201 LEC 01")].name, "MO 8:00")

    def testOptionalSectionsLeftOut(self):
        # Pair: and Partial assignments: are not in the file at all
        text = SHORT_TEXT.split("Pair:")[0]
        data = parseText(text)
        self.assertEqual((data.pairs, data.partialAssignments), (set(), {}))
        self.assertEqual(len(data.items), 8)

    def testTrailingCommasOnEveryKindOfRow(self):
        data = parseText(buildInputText(
            lectureSlots="MO, 8:00, 2, 0, 0,", tutorialSlots="FR, 10:00, 2, 0, 0,",
            lectures="CPSC 231 LEC 01, false,\nCPSC 233 LEC 01, false,", tutorials="CPSC 231 LEC 01 TUT 01, false,",
            notCompatible="CPSC 231 LEC 01, CPSC 233 LEC 01,", unwanted="CPSC 233 LEC 01, MO, 8:00,",
            preferences="MO, 8:00, CPSC 231 LEC 01, 3,", pairs="CPSC 231 LEC 01, CPSC 233 LEC 01,",
            partialAssignments="CPSC 231 LEC 01 TUT 01, FR, 10:00,"))
        self.assertEqual((len(data.items), len(data.notCompatiblePairs), len(data.unwanted), len(data.pairs)), (3, 1, 1, 1))
        self.assertEqual(len(data.preferences), 1)
        self.assertEqual(data.warnings, [])

    def testPreferenceValueZero(self):
        data = parseText(buildInputText(lectureSlots="MO, 8:00, 2, 0, 0", lectures="CPSC 231 LEC 01, false",
                                        preferences="MO, 8:00, CPSC 231 LEC 01, 0"))
        self.assertEqual(list(data.preferences.values()), [0])

class TestDegenerateInstances(unittest.TestCase):

    def testNoItemsAtAll(self):
        """(known gap) Slots but no lectures or tutorials: the only schedule is the empty one; Eval is the minimums."""
        with temporaryInput(buildInputText(lectureSlots="MO, 8:00, 3, 2, 0", tutorialSlots="MO, 8:00, 3, 1, 0")) as path:
            code, out, err = runMain([path, "1", "1", "1", "1", "3", "5", "1", "1", "--seed", "1", "--time", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(out, f"Eval-value: {2 * 3 + 1 * 5}")

    def testCompletelyEmptyFile(self):
        """(known gap) An empty file has no items either; it must not crash."""
        with temporaryInput("") as path:
            code, out, err = runMain([path] + ["1"] * 8 + ["--time", "2"])
        self.assertIn(code, (0, 1))

    def testTutorialOnlyCourses(self):
        text = buildInputText(lectureSlots="MO, 8:00, 1, 0, 0", tutorialSlots="MO, 8:00, 1, 0, 0\nFR, 10:00, 1, 0, 0",
                              tutorials="CPSC 231 TUT 05, false\nCPSC 233 TUT 05, false")
        with temporaryInput(text) as path:
            code, out, err = runMain([path] + ["1"] * 8 + ["--seed", "1", "--time", "2"])
        self.assertEqual(code, 0)
        lines = out.split("\n")
        self.assertEqual(lines[0], "Eval-value: 0")
        # Both tutorials have capacity 1 slots, so they must use different ones
        self.assertEqual(len({line.split(" : ")[1] for line in lines[1:]}), 2)

    def testLecturesWithoutAnyTutorialSlot(self):
        # Fine as long as no lecture has a tutorial
        with temporaryInput(buildInputText(lectureSlots="MO, 8:00, 1, 0, 0", lectures="CPSC 231 LEC 01, false")) as path:
            code, out, err = runMain([path] + ["1"] * 8)
        self.assertEqual((code, out), (0, "Eval-value: 0\nCPSC 231 LEC 01 : MO, 8:00"))

    def testTutorialWithoutAnyTutorialSlot(self):
        text = buildInputText(lectureSlots="MO, 8:00, 1, 0, 0", lectures="CPSC 231 LEC 01, false",
                              tutorials="CPSC 231 LEC 01 TUT 01, false")
        with temporaryInput(text) as path:
            code, out, err = runMain([path] + ["1"] * 8)
        self.assertEqual(code, 1)
        self.assertIn("No valid schedule", out)

    def testZeroCapacitySlotIsNeverUsedAndItsMinimumIsPaid(self):
        text = buildInputText(lectureSlots="MO, 8:00, 0, 2, 0\nMO, 9:00, 2, 0, 0", lectures="CPSC 231 LEC 01, false")
        with temporaryInput(text) as path:
            code, out, err = runMain([path, "1", "0", "0", "0", "4", "1", "1", "1", "--seed", "1", "--time", "2"])
        self.assertEqual(out, "Eval-value: 8\nCPSC 231 LEC 01 : MO, 9:00")

    def testUnreachableMinimumsAreSummedOverAllSlots(self):
        # 1 lecture, three slots with minimums 3, 2 and 1: whatever slot is used, the three slots miss 5 in total
        text = buildInputText(lectureSlots="MO, 8:00, 3, 3, 0\nMO, 9:00, 3, 2, 0\nTU, 9:30, 3, 1, 0",
                              lectures="CPSC 231 LEC 01, false")
        for seed in range(3):
            with temporaryInput(text) as path:
                code, out, err = runMain([path, "1", "0", "0", "0", "2", "1", "1", "1", "--seed", str(seed), "--time", "2"])
            self.assertEqual(out.split("\n")[0], "Eval-value: 10")

class TestCommandLine(unittest.TestCase):

    def testOptionsBeforePositionalArguments(self):
        code, out, err = runMain(["--seed", "2", "--time", "5", PROFESSOR_INPUT] + ["1"] * 8)
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("Eval-value: 12"))

    def testHugeWeights(self):
        # The two minimums of input.txt are each one short: Eval_minfilled = 2 under both valid schedules
        code, out, err = runMain([PROFESSOR_INPUT, "1000000", "0", "0", "0", "1", "1", "1", "1", "--seed", "1"])
        self.assertEqual(out.split("\n")[0], "Eval-value: 2000000")

    def testAllWeightsZero(self):
        code, out, err = runMain([PROFESSOR_INPUT, "0", "0", "0", "0", "5", "5", "5", "5", "--seed", "1"])
        self.assertEqual((code, out.split("\n")[0]), (0, "Eval-value: 0"))

    def testAllPenaltiesZero(self):
        code, out, err = runMain([PROFESSOR_INPUT, "1", "1", "1", "1", "0", "0", "0", "0", "--seed", "1"])
        # Only the preferences remain, and B (10) beats A (13)
        self.assertEqual(out.split("\n")[0], "Eval-value: 10")

    def testPopulationLimitOne(self):
        for seed in range(3):
            code, out, err = runMain([PROFESSOR_INPUT] + ["1"] * 8 + ["--pmax", "1", "--seed", str(seed)])
            self.assertEqual(code, 0)
            self.assertTrue(out.startswith("Eval-value: 12"))

    def testPopulationLimitZero(self):
        """(known gap) --pmax 0 is meaningless: it must be refused as an argument error, not reported as 'No valid
        schedule' for an instance that has valid schedules."""
        try:
            code, out, err = runMain([PROFESSOR_INPUT] + ["1"] * 8 + ["--pmax", "0"])
        except SystemExit:
            return
        self.assertNotIn("No valid schedule", out)

    def testZeroTimeLimit(self):
        """(known gap) T_max = 0 stops the search at once, but pop_0 should still give a valid schedule."""
        code, out, err = runMain([PROFESSOR_INPUT] + ["1"] * 8 + ["--time", "0", "--seed", "1"])
        self.assertEqual(code, 0, out)
        self.assertTrue(out.startswith("Eval-value:"))

    def testDirectoryAsInputFile(self):
        code, out, err = runMain([ROOT_DIR] + ["1"] * 8)
        self.assertEqual(code, 1)
        self.assertIn("Error:", err)

    def testNegativeAndLargeSeeds(self):
        for seed in ["-5", "0", "123456789012345678901234567890"]:
            code, out, err = runMain([PROFESSOR_INPUT] + ["1"] * 8 + ["--seed", seed])
            self.assertEqual(code, 0)

class TestDeterminism(unittest.TestCase):
    """A seed must give the same run every time, also across processes (Python randomizes string hashes)."""

    ARGUMENTS = ["1", "1", "1", "1", "3", "3", "3", "3", "--seed", "7", "--steps", "150", "--stall", "100000",
                 "--time", "60", "--pmax", "8"]

    def testSameSeedTwiceInOneProcess(self):
        with temporaryInput(generateInstanceText(9, 25)) as path:
            first = runMain([path] + self.ARGUMENTS)[1]
            second = runMain([path] + self.ARGUMENTS)[1]
        self.assertEqual(first, second)

    def testSameSeedWithDifferentHashSeeds(self):
        with temporaryInput(generateInstanceText(9, 25)) as path:
            outputs = set()
            for hashSeed in ["1", "2", "3"]:
                result = subprocess.run([sys.executable, os.path.join(ROOT_DIR, "main.py"), path] + self.ARGUMENTS,
                                        capture_output=True, text=True, cwd=ROOT_DIR, env=dict(os.environ, PYTHONHASHSEED=hashSeed))
                self.assertEqual(result.returncode, 0, result.stderr[-300:])
                outputs.add(result.stdout)
        self.assertEqual(len(outputs), 1)

    def testDifferentSeedsCanDiffer(self):
        # A sanity check of the test above: the seed really is used
        with temporaryInput(generateInstanceText(9, 25)) as path:
            outputs = {runMain([path] + self.ARGUMENTS[:8] + ["--seed", str(seed), "--steps", "40", "--pmax", "8"])[1]
                       for seed in range(6)}
        self.assertGreater(len(outputs), 1)

if __name__ == "__main__":
    unittest.main()
