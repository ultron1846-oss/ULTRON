"""R3 crash-consistency tests for interrupted checkpoint saves.

Covers the audit's crash windows:
- crash between payload replace and manifest replace (stale manifest),
- crash with both generations corrupt (fail closed, never load garbage),
- SIGKILL before the finally-block (temp residue cleaned by next save),
- interrupted first save with no backup (fail closed).
"""
import tempfile
import unittest
from pathlib import Path

import torch

from ultron_core.checkpoint import _manifest, load_checkpoint, save_checkpoint
from ultron_core.config import NeuroSparseConfig


class _TinyModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([float(value)]))
        self.config = NeuroSparseConfig.foundation()


class CheckpointCrashConsistencyTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "model.pt"
        self.config = NeuroSparseConfig.foundation()

    def tearDown(self):
        self._dir.cleanup()

    def test_stale_manifest_falls_back_to_backup_pair(self):
        """Crash between payload replace and manifest replace: the loader must
        serve the previous checkpoint from the backup pair instead of a
        mismatched new-payload/old-manifest combination."""
        save_checkpoint(self.path, _TinyModel(1.0), self.config, step=1)
        stale_manifest = _manifest(self.path).read_text(encoding="utf-8")
        save_checkpoint(self.path, _TinyModel(2.0), self.config, step=2)
        # Simulate the interrupted window: payload is step 2, manifest still
        # carries the step 1 digest.
        _manifest(self.path).write_text(stale_manifest, encoding="utf-8")
        model = _TinyModel(0.0)
        metadata = load_checkpoint(self.path, model, restore_rng=False)
        self.assertEqual(metadata["step"], 1)
        self.assertEqual(float(model.weight.item()), 1.0)

    def test_corrupt_payload_and_backup_fail_safe(self):
        """With both the live and backup pairs unreadable the loader must raise
        instead of deserializing garbage."""
        save_checkpoint(self.path, _TinyModel(1.0), self.config, step=1)
        with self.path.open("wb") as stream:
            stream.write(b"corrupt")
        with Path(str(self.path) + ".bak").open("wb") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "integrity verification failed"):
            load_checkpoint(self.path, _TinyModel(0.0), restore_rng=False)

    def test_stale_temp_residue_is_cleaned_on_next_save(self):
        """Temp files orphaned by SIGKILL (finally never ran) are removed by
        the next save and do not affect integrity."""
        save_checkpoint(self.path, _TinyModel(1.0), self.config, step=1)
        residue = self.path.parent / f".{self.path.name}.deadbeef.tmp"
        residue.write_bytes(b"crash residue")
        manifest_residue = (
            self.path.parent / f".{_manifest(self.path).name}.deadbeef.tmp"
        )
        manifest_residue.write_text("residue", encoding="utf-8")
        save_checkpoint(self.path, _TinyModel(2.0), self.config, step=2)
        self.assertFalse(residue.exists())
        self.assertFalse(manifest_residue.exists())
        metadata = load_checkpoint(self.path, _TinyModel(0.0), restore_rng=False)
        self.assertEqual(metadata["step"], 2)

    def test_interrupted_first_save_fails_closed(self):
        """No backup exists yet: after an interrupted first save the loader
        must raise, never accept a half-committed state."""
        save_checkpoint(self.path, _TinyModel(1.0), self.config, step=1)
        _manifest(self.path).unlink()
        Path(str(self.path) + ".bak").unlink(missing_ok=True)
        Path(str(_manifest(self.path)) + ".bak").unlink(missing_ok=True)
        with self.assertRaisesRegex(ValueError, "integrity verification failed"):
            load_checkpoint(self.path, _TinyModel(0.0), restore_rng=False)


if __name__ == "__main__":
    unittest.main()
