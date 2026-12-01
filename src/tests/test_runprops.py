"""
Tests for runprops.py: run-directory layout handling, reference-csv
lookup, and next_runprops.txt writing.

Run from TNO_simulator/src/:

    python -m unittest discover tests -v
"""
import os
import shutil
import sys
import tempfile
import unittest

import commentjson

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

import runprops  # noqa: E402

FIXTURE = os.path.join(SRC_DIR, "tests", "fixture_runprops.txt")


class TestRunpropsText(unittest.TestCase):

    def test_next_run_file(self):
        self.assertEqual(runprops._next_run_file("002"), "003")
        self.assertEqual(runprops._next_run_file("2.009"), "2.010")
        self.assertEqual(runprops._next_run_file("099"), "100")
        self.assertIsNone(runprops._next_run_file("debug"))
        self.assertIsNone(runprops._next_run_file("a.001"))

    def test_set_value_keeps_comments(self):
        text = '{\n    # note\n    "nsteps" : 100,\t# steps\n    "x": 1\n}'
        out = runprops.set_runprops_value(text, "nsteps", 500)
        self.assertIn("# note", out)
        self.assertIn("# steps", out)
        self.assertEqual(commentjson.loads(out)["nsteps"], 500)
        self.assertIsNone(runprops.set_runprops_value(text, "missing", 1))


class ProjectTree(unittest.TestCase):
    """A throwaway project root with runs/, data/ and results/."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        os.makedirs(os.path.join(self.root, "data"))
        with open(os.path.join(self.root, "data", "cat.csv"), "w") as f:
            f.write("Name,x,y,z,H,sep,pa,dm\n")

    def make_run(self, run_file="001", reference_pop="cat.csv"):
        run_dir = os.path.join(self.root, "runs", "Obj", run_file)
        os.makedirs(run_dir)
        with open(FIXTURE) as f:
            text = f.read()
        for key, value in [("objectname", "Obj"), ("run_file", run_file),
                           ("reference_pop", reference_pop)]:
            text = runprops.set_runprops_value(text, key, value)
        with open(os.path.join(run_dir, "runprops.txt"), "w") as f:
            f.write(text)
        return run_dir


class TestLoadRunprops(ProjectTree):

    def test_not_a_run_dir(self):
        self.assertIsNone(runprops.load_runprops(self.root))

    def test_reference_found_in_data_without_results_folder(self):
        cfg = runprops.load_runprops(self.make_run())
        self.assertIsNone(cfg["results_folder"])
        self.assertEqual(cfg["reference_pop_file"],
                         os.path.join(self.root, "data", "cat.csv"))

    def test_run_dir_copy_wins_over_data(self):
        run_dir = self.make_run()
        local = os.path.join(run_dir, "cat.csv")
        shutil.copy(os.path.join(self.root, "data", "cat.csv"), local)
        cfg = runprops.load_runprops(run_dir)
        self.assertEqual(cfg["reference_pop_file"], local)

    def test_synthetic_reference_has_no_file(self):
        cfg = runprops.load_runprops(self.make_run(reference_pop="Pluto"))
        self.assertNotIn("reference_pop_file", cfg)

    def test_results_folder_layout_and_copies(self):
        cfg = runprops.load_runprops(self.make_run(),
                                     make_results_folder=True)
        folder = cfg["results_folder"]
        self.assertEqual(os.path.dirname(folder),
                         os.path.join(self.root, "results", "Obj"))
        self.assertTrue(os.path.exists(os.path.join(folder,
                                                    "runprops.txt")))
        self.assertTrue(os.path.exists(os.path.join(folder, "cat.csv")))

    def test_debug_results_can_be_reloaded(self):
        cfg = runprops.load_runprops(self.make_run(run_file="debug"),
                                     make_results_folder=True)
        folder = cfg["results_folder"]
        self.assertEqual(os.path.dirname(folder),
                         os.path.join(self.root, "results", "debug", "Obj"))
        again = runprops.load_runprops(folder)
        self.assertIsNotNone(again)
        self.assertEqual(again["reference_pop_file"],
                         os.path.join(folder, "cat.csv"))

    def test_null_seed_is_chosen_and_recorded(self):
        run_dir = self.make_run()
        path = os.path.join(run_dir, "runprops.txt")
        with open(path) as f:
            text = runprops.set_runprops_value(f.read(), "numpy_seed", None)
        with open(path, "w") as f:
            f.write(text)
        cfg = runprops.load_runprops(run_dir, make_results_folder=True)
        self.assertIsInstance(cfg["numpy_seed"], int)
        with open(os.path.join(cfg["results_folder"], "runprops.txt")) as f:
            saved = commentjson.load(f)
        self.assertEqual(saved["numpy_seed"], cfg["numpy_seed"])


class TestWriteNextRunprops(ProjectTree):

    def test_continues_from_final_positions(self):
        cfg = runprops.load_runprops(self.make_run(),
                                     make_results_folder=True)
        folder = cfg["results_folder"]
        names = cfg["moon_param_names"]
        with open(os.path.join(folder, "final_positions.csv"), "w") as f:
            f.write(",".join(names) + "\n")
        best = [0.5 + k for k in range(len(names))]

        path = runprops.write_next_runprops(best, names, cfg, folder)
        with open(path) as f:
            nxt = commentjson.load(f)

        self.assertEqual(nxt["run_file"], "002")
        self.assertEqual(float(nxt[f"moon_{names[1]}"]), best[1])
        # Relative to the run directory, so it resolves from a sibling.
        resolved = os.path.normpath(os.path.join(
            cfg["runs_file"], nxt["init_positions_file"]))
        self.assertEqual(resolved,
                         os.path.join(folder, "final_positions.csv"))


if __name__ == "__main__":
    unittest.main()
