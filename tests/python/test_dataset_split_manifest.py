"""Manifest-bound split tests use temporary synthetic fixtures only."""
import json,tempfile,unittest
from pathlib import Path
from ultron_core.data_generation import generate_examples,write_dataset
from ultron_core.dataset_split_manifest import prepare_dataset_split_manifest,validate_dataset_split_manifest


def fixture(path,count=90,duplicate=True):
    # Use actual ULTRON output even for integrity fixtures. Seed 1846 yields
    # one naturally repeated prompt in the first 91 arithmetic rows; seed 31
    # is duplicate-free for the bounded 180-row fixtures below.
    seed=1846 if duplicate else 31
    rows=generate_examples(seed,count+(1 if duplicate else 0),topics=("arithmetic",))
    write_dataset(path,rows,seed=seed,topics=("arithmetic",))

class DatasetSplitManifestTests(unittest.TestCase):
    def test_prepare_validate_and_duplicate_prompt_collapse(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); dataset=root/"fixture.jsonl"; split=root/"splits.json"; fixture(dataset)
            result=prepare_dataset_split_manifest(dataset,split,split_seed=4,validation_fraction=.1,test_fraction=.1)
            self.assertEqual(result.dataset_example_count,91); self.assertEqual(result.selected_example_count,90)
            self.assertEqual(sum(result.split_counts.values()),90)
            self.assertTrue(all(result.split_counts[n]>0 for n in ("train","validation","test")))
            self.assertEqual(validate_dataset_split_manifest(dataset,split),result)

    def test_tampered_split_digest_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); dataset=root/"d.jsonl"; split=root/"s.json"; fixture(dataset)
            prepare_dataset_split_manifest(dataset,split,split_seed=4)
            data=json.loads(split.read_text()); data["split_ids"]["train"].pop(); split.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"): validate_dataset_split_manifest(dataset,split)

    def test_dataset_mutation_invalidates_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); dataset=root/"d.jsonl"; split=root/"s.json"; fixture(dataset,duplicate=False)
            prepare_dataset_split_manifest(dataset,split,split_seed=4)
            dataset.write_bytes(dataset.read_bytes()+b" ")
            with self.assertRaises(ValueError): validate_dataset_split_manifest(dataset,split)

    def test_manifest_path_is_immutable_and_changed_split_requires_new_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dataset = root / "fixture.jsonl"
            split = root / "splits-v1.json"
            revised_split = root / "splits-v2.json"
            fixture(dataset, duplicate=False)

            first = prepare_dataset_split_manifest(dataset, split, split_seed=4)
            original_bytes = split.read_bytes()
            repeated = prepare_dataset_split_manifest(dataset, split, split_seed=4)
            self.assertEqual(repeated.split_manifest_sha256, first.split_manifest_sha256)

            with self.assertRaisesRegex(FileExistsError, "immutable"):
                prepare_dataset_split_manifest(dataset, split, split_seed=5)
            self.assertEqual(split.read_bytes(), original_bytes)

            revised = prepare_dataset_split_manifest(dataset, revised_split, split_seed=5)
            self.assertNotEqual(revised.split_manifest_sha256, first.split_manifest_sha256)

    def test_output_cannot_overwrite_dataset_or_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            dataset=Path(d)/"d.jsonl"; fixture(dataset,duplicate=False)
            with self.assertRaisesRegex(ValueError,"must not overwrite"): prepare_dataset_split_manifest(dataset,dataset)
            sidecar=dataset.with_suffix(dataset.suffix+".manifest.json")
            with self.assertRaisesRegex(ValueError,"must not overwrite"): prepare_dataset_split_manifest(dataset,sidecar)

if __name__=="__main__": unittest.main()
