"""Contracts for the Colab training notebook.

These pin the behaviours that were missing before: the run must restore the
dataset *and* the checkpoint from Google Drive before training, so a fresh
runtime continues learning instead of restarting (and overwriting) memory.
"""

import json
import re
import unittest
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "ULTRON_TRAINING_COLAB.ipynb"
TRAIN_PATTERN = re.compile(r'TRAIN_SOURCE = r"""(.*?)"""', re.S)


def _load() -> dict:
    return json.loads(NOTEBOOK.read_text())


def _code_cells(nb: dict) -> list:
    return ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]


def _train_source_with_placeholder() -> str:
    """The embedded train.py source, settings placeholder intact."""
    for source in _code_cells(_load()):
        match = TRAIN_PATTERN.search(source)
        if match:
            return match.group(1)
    raise AssertionError("notebook does not define TRAIN_SOURCE")


def _autopilot() -> str:
    """The one cell a user is supposed to run."""
    return _code_cells(_load())[0]


def _train_source() -> str:
    for source in _code_cells(_load()):
        match = TRAIN_PATTERN.search(source)
        if match:
            return match.group(1)
    raise AssertionError("notebook does not define TRAIN_SOURCE")


class TrainingNotebookStructureTests(unittest.TestCase):
    def test_notebook_is_valid_and_every_code_cell_compiles(self) -> None:
        nb = _load()
        self.assertGreaterEqual(len(nb["cells"]), 4)
        for index, source in enumerate(_code_cells(nb)):
            compile(source, f"cell-{index}", "exec")

    def test_embedded_train_script_compiles(self) -> None:
        compile(_train_source(), "train.py", "exec")


class TrainingNotebookDrivePersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train = _train_source()

    def test_checkpoint_is_restored_from_drive_before_resuming(self) -> None:
        restore = self.train.index('restore_checkpoint("latest.pt")')
        resume = self.train.index("resume_metadata = load_memory()")
        self.assertLess(restore, resume, "Drive checkpoint must be restored before load_checkpoint")

    def test_restore_covers_checksum_and_metadata_companions(self) -> None:
        self.assertIn('COMPANIONS = (".sha256", ".metadata.json")', self.train)
        self.assertIn("for suffix in (\"\",) + COMPANIONS:", self.train)
        self.assertIn("shutil.copy2(src, tmp)", self.train)

    def test_resume_passes_expected_dataset_and_split_hashes(self) -> None:
        self.assertIn('expected_dataset_manifest_sha256=report["dataset_manifest_sha256"]', self.train)
        self.assertIn('expected_split_manifest_sha256=report["split_manifest_sha256"]', self.train)

    def test_snapshot_pruning_keeps_the_newest(self) -> None:
        self.assertIn("KEEP_SNAPSHOTS", self.train)
        self.assertIn("prune_snapshots()", self.train)

    def test_refused_resume_never_overwrites_the_drive_memory(self) -> None:
        self.assertIn("PUSH_ALLOWED = False", self.train)
        self.assertIn("if not DRIVE_OK or not PUSH_ALLOWED:", self.train)

    def test_dataset_is_restored_from_drive_before_generating(self) -> None:
        restore = self.train.index('atomic_copy(DRIVE_DATA / name, LOCAL_DATA / name)')
        generate = self.train.index("generate_examples(seed=DATA_SEED")
        self.assertLess(restore, generate, "cached dataset must be preferred over regeneration")

    def test_dataset_cache_never_overwrites_existing_drive_memory(self) -> None:
        self.assertIn('not (DRIVE_DIR / "latest.pt").exists()', self.train)
        self.assertIn("NOT cached over Drive data", self.train)

    def test_dataset_cache_covers_the_full_verified_triple(self) -> None:
        self.assertIn('DATA_FILES = ("train.jsonl", "train.jsonl.manifest.json", "split-ids.json")',
                      self.train)

    def test_drive_backup_happens_on_step_and_exit(self) -> None:
        self.assertIn("push_checkpoint(snapshot)", self.train)
        self.assertIn("finally:", self.train)
        final = self.train[self.train.index("finally:"):]
        self.assertIn('push_checkpoint("checkpoints/latest.pt")', final)

    def test_fresh_start_is_opt_in_and_archives_instead_of_deleting(self) -> None:
        self.assertRegex(_autopilot(), r"FRESH_START\s*=\s*False")
        self.assertIn('"archive-" + stamp', self.train)
        self.assertIn("shutil.move(", self.train)
        self.assertNotIn("rmtree", self.train)

    def test_refused_resume_explains_the_fix(self) -> None:
        self.assertIn("RESUME REFUSED", self.train)
        self.assertIn("FRESH_START = True", self.train)

    def test_training_stays_owner_gated_and_local(self) -> None:
        self.assertIn("training_authorized=True", self.train)
        for forbidden in ("colab.googleapis.com", "googleapis.com/compute", "requests.get"):
            self.assertNotIn(forbidden, self.train)


class TrainingNotebookAutoContinueTests(unittest.TestCase):
    """A finished pass must keep learning instead of ending the session."""

    def setUp(self) -> None:
        self.train = _train_source()

    def test_auto_continue_is_enabled_and_loops(self) -> None:
        self.assertRegex(_autopilot(), r"AUTO_CONTINUE\s*=\s*True")
        self.assertIn("while True:", self.train)
        self.assertIn("run_training_steps(", self.train.split("while True:")[1])

    def test_finished_pass_bumps_epoch_and_resets_the_cursor(self) -> None:
        start = self.train.index("def cursor_for_next_pass(")
        body = self.train[start:self.train.index("if DRIVE_OK:", start)]
        self.assertIn("batch_count", body)
        self.assertIn('cursor["epoch"] = epoch', body)
        self.assertIn('cursor["next_batch_index"] = 0', body)
        self.assertIn('cursor["sampler_state"] = sampler_state', body)
        self.assertIn('sampler_state["next_index"] = 0', body)

    def test_mid_pass_stop_continues_the_same_pass(self) -> None:
        start = self.train.index("def cursor_for_next_pass(")
        body = self.train[start:self.train.index("if DRIVE_OK:", start)]
        self.assertIn('if int(cursor.get("next_batch_index", 0)) >= batch_count:', body)
        self.assertIn("_new_pass", body)

    def test_auto_continue_reloads_verified_memory_each_pass(self) -> None:
        loop = self.train[self.train.index("while True:"):]
        self.assertIn("resume_metadata = load_memory()", loop)
        self.assertIn("cursor_for_next_pass(resume_metadata[\"data_state\"]", loop)

    def test_auto_continue_is_bounded(self) -> None:
        self.assertRegex(_autopilot(), r"TARGET_STEPS\s*=\s*\d+")
        loop = self.train[self.train.index("while True:"):]
        self.assertIn("total_steps >= TARGET_STEPS", loop)
        self.assertIn("time.time() - t0 >= MAX_SECONDS", loop)
        self.assertIn('result["steps_completed"] == 0', loop)
        self.assertIn('if result["stop_reason"] not in ("dataset_exhausted", "step_limit"):', loop)

    def test_each_pass_is_capped_by_the_controller_limit(self) -> None:
        loop = self.train[self.train.index("while True:"):]
        self.assertIn("min(STEPS_THIS_RUN, TARGET_STEPS - total_steps)", loop)
        self.assertIn("max_steps=budget", loop)


class TrainingNotebookAutopilotTests(unittest.TestCase):
    """One cell, one action: mount, fetch, install, inject settings, train."""

    def setUp(self) -> None:
        self.cells = _code_cells(_load())
        self.auto = self.cells[0]

    def test_notebook_exposes_one_main_cell_plus_results(self) -> None:
        self.assertEqual(len(self.cells), 2, "keep the run path to a single cell")

    def test_autopilot_does_every_setup_step_itself(self) -> None:
        self.assertIn("drive.mount(", self.auto)
        self.assertIn('"clone"', self.auto)
        self.assertIn('"pull"', self.auto)
        self.assertIn("import ultron_core", self.auto)
        self.assertIn("runpy.run_path(", self.auto)
        self.assertIn('(REPO / "train.py").write_text(', self.auto)

    def test_autopilot_is_idempotent_when_re_run(self) -> None:
        self.assertIn("if not REPO.exists():", self.auto)
        self.assertIn("--ff-only", self.auto)
        self.assertIn("if not Path(\"/content/drive\").exists():", self.auto)

    def test_every_injected_setting_exists_in_the_settings_dict(self) -> None:
        declared = set(re.findall(r"^\s{4}([A-Z_]+)\s*=", self.auto, re.M))
        injected = set(re.findall(r'SETTINGS_JSON\["([A-Z_]+)"\]', self.train_script))
        self.assertTrue(injected, "script must read its settings from the injected dict")
        self.assertEqual(injected - declared, set(),
                         "settings used by train.py but missing from the cell")

    def test_settings_are_injected_not_duplicated(self) -> None:
        self.assertIn("__ULTRON_SETTINGS__", self.auto)
        self.assertIn('replace("__ULTRON_SETTINGS__", repr(SETTINGS))', self.auto)
        self.assertNotIn("DATASET_ROWS = 5000", self.train_script,
                         "settings must come from the cell, not a second copy")

    def test_autopilot_reports_where_the_brain_is_saved(self) -> None:
        self.assertIn("MyDrive/ULTRON", self.auto)
        self.assertIn("run this cell again", self.auto.lower())

    @property
    def train_script(self) -> str:
        return _train_source_with_placeholder()


class NotebookDriveCodeLinkTests(unittest.TestCase):
    """Every saved brain must record which GitHub commit produced it."""

    def setUp(self) -> None:
        self.auto = _autopilot()
        self.train = _train_source()

    def test_script_records_code_version_for_the_brain(self) -> None:
        self.assertIn("def code_version():", self.train)
        self.assertIn('"rev-parse", "HEAD"', self.train)
        self.assertIn("def write_brain_info(", self.train)
        self.assertIn('DRIVE_DIR / "brain-info.json"', self.train)

    def test_brain_info_describes_the_trained_state(self) -> None:
        for field in ('"code_version"', '"torch_version"', '"settings"',
                      '"dataset_sha256"', '"updated_utc"'):
            self.assertIn(field, self.train, f"brain-info.json must include {field}")

    def test_brain_info_failure_cannot_mark_a_successful_run_as_failed(self) -> None:
        self.assertIn("brain-info.json skipped", self.train)
        finally_block = self.train[self.train.index("finally:"):]
        self.assertIn("except Exception as exc:", finally_block)

    def test_autopilot_mirrors_code_and_commit_to_drive(self) -> None:
        self.assertIn('MyDrive/ULTRON/code', self.auto)
        self.assertIn('(driven / "train.py").write_text(', self.auto)
        self.assertIn('(driven / "version.json").write_text(', self.auto)
        self.assertIn('"code_version": VERSION', self.auto)
        self.assertIn('"rev-parse", "--short", "HEAD"', self.auto)

    def test_script_has_the_imports_its_helpers_need(self) -> None:
        self.assertIsNotNone(re.search(r"^import .*\bsubprocess\b", self.train, re.M))
        self.assertIsNotNone(re.search(r"^import torch$", self.train, re.M))


class NotebookGitHubPublishTests(unittest.TestCase):
    """Optional Drive -> GitHub publishing, off the critical path."""

    def setUp(self) -> None:
        self.auto = _autopilot()
        self.train = _train_source()

    def test_publish_settings_exist_and_are_wired(self) -> None:
        for name in ("PUBLISH_TO_GITHUB", "GITHUB_REPO", "RELEASE_TAG"):
            self.assertIn(name, self.auto, f"{name} must be settable in the cell")
            self.assertIn(f'SETTINGS_JSON["{name}"]', self.train)

    def test_script_uses_the_publisher_and_warns_before_training(self) -> None:
        self.assertIn("from tools.publish_checkpoint_to_github import publish_checkpoint",
                      self.train)
        self.assertIn("print(PUBLIC_WARNING)", self.train)
        warn_at = self.train.index("print(PUBLIC_WARNING)")
        first_step = self.train.index("run_training_steps(")
        self.assertLess(warn_at, first_step, "warn before spending compute")

    def test_publish_happens_in_finally_and_cannot_fail_the_run(self) -> None:
        final = self.train[self.train.index("finally:"):]
        self.assertIn("publish_checkpoint(", final)
        self.assertIn("except Exception as exc:", final)
        self.assertIn("GitHub publish failed", final)

    def test_publish_only_sends_files_that_exist(self) -> None:
        final = self.train[self.train.index("finally:"):]
        self.assertIn('extras = [item for item in extras if item.exists()]', final)

    def test_publishing_is_not_wired_into_the_training_loop(self) -> None:
        loop = self.train[self.train.index("while True:"):self.train.index("finally:")]
        self.assertNotIn("publish_checkpoint(", loop,
                         "publishing per pass would spam the release")


class NotebookAccuracyReportingTests(unittest.TestCase):
    """A session must end with a number, not just a loss curve."""

    def setUp(self) -> None:
        self.auto = _autopilot()
        self.train = _train_source()

    def test_eval_settings_exist_and_are_guarded(self) -> None:
        for name in ("EVAL_SAMPLES", "EVAL_SEED"):
            self.assertIn(name, self.auto)
            self.assertIn(f'SETTINGS_JSON["{name}"]', self.train)
        self.assertIn('if EVAL_SEED == SETTINGS_JSON["DATA_SEED"]', self.train,
                      "a contaminated evaluation must be skipped, never reported")

    def test_accuracy_is_measured_with_the_shared_harness(self) -> None:
        self.assertIn("from tools.evaluate_checkpoint import summarize", self.train)
        self.assertIn("run_model_only_evaluation", self.train)
        self.assertIn("MathTokenizer()", self.train)

    def test_accuracy_runs_after_the_save_and_cannot_mask_it(self) -> None:
        final = self.train[self.train.index("finally:"):]
        save_at = final.index("push_checkpoint(")
        eval_at = final.index("measure_accuracy(")
        self.assertLess(save_at, eval_at, "save first, measure second")
        self.assertIn("accuracy measurement skipped", final)

    def test_brain_info_carries_accuracy_and_session_cost(self) -> None:
        for field in ("accuracy", "elapsed_seconds", "steps_this_session", "device"):
            self.assertIn(f'"{field}"', self.train, f"brain-info must record {field}")
        self.assertIn("write_brain_info(extra)", self.train)

    def test_accuracy_is_bounded(self) -> None:
        self.assertIn("max_new_tokens=24", self.train)

    def test_training_loop_is_unchanged_by_reporting(self) -> None:
        loop = self.train[self.train.index("while True:"):self.train.index("finally:")]
        self.assertNotIn("measure_accuracy(", loop,
                         "evaluating inside the loop would waste the session budget")


if __name__ == "__main__":
    unittest.main()
