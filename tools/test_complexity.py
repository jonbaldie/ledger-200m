import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from complexity import check, functions


class ComplexityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "example.h"

    def measure(self, body):
        self.path.write_text("static inline void f(int x) {" + body + "}\n")
        return list(functions(self.path))

    def status(self):
        with redirect_stdout(io.StringIO()):
            return check([self.path])

    def test_cyclomatic_limit(self):
        self.assertEqual(self.measure("if (x)" * 8 + "x++;"), [("f", 9, 9)])
        self.assertEqual(self.status(), 0)
        self.assertEqual(self.measure("if (x)" * 9 + "x++;"), [("f", 10, 10)])
        self.assertEqual(self.status(), 1)

    def test_npath_limit(self):
        self.assertEqual(self.measure("if (x) x++;" * 7), [("f", 8, 128)])
        self.assertEqual(self.status(), 0)
        self.assertEqual(self.measure("if (x) x++;" * 8), [("f", 9, 256)])
        self.assertEqual(self.status(), 1)

    def test_loops_and_branches(self):
        body = "while (x && x > 2) { if (x % 2) x--; else x = x > 4 ? 0 : 1; }"
        self.assertEqual(self.measure(body), [("f", 5, 8)])
        self.assertEqual(self.measure("for (; x; x--) if (x || x < 0) break;"), [("f", 4, 5)])
        self.assertEqual(self.measure("do { if (x) x--; } while (x);"), [("f", 3, 3)])

    def test_reject_unsupported_control_flow(self):
        with self.assertRaisesRegex(ValueError, "GotoStmt"):
            self.measure("goto end; end: return;")
        with self.assertRaisesRegex(ValueError, "SwitchStmt"):
            self.measure("switch (x) { case 1: return; }")

    def test_no_definitions(self):
        self.path.write_text("int f(int);\n")
        with self.assertRaisesRegex(ValueError, "no C function"):
            self.status()


if __name__ == "__main__":
    unittest.main()
