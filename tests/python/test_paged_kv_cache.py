"""Tests for the paged KV cache: waste, prefix sharing, copy-on-write."""

import math
import unittest

import torch

from ultron_core.paged_kv_cache import (
    MemoryReport,
    PageConfig,
    PagedCacheError,
    PagedKVCache,
    block_count,
    contiguous_bytes,
    contiguous_waste_fraction,
    internal_waste,
    paged_bytes,
    wasted_fraction_for_lengths,
)


def tiny_cache(max_blocks: int = 16, block_size: int = 4) -> PagedKVCache:
    return PagedKVCache(PageConfig(block_size=block_size, num_kv_heads=1, head_dim=2), max_blocks)


def tokens(count: int, offset: float = 0.0) -> torch.Tensor:
    return torch.arange(count * 2, dtype=torch.float32).reshape(count, 2) + offset


class GeometryTest(unittest.TestCase):
    def test_block_count_rounds_up(self):
        self.assertEqual(block_count(0, 16), 0)
        self.assertEqual(block_count(1, 16), 1)
        self.assertEqual(block_count(16, 16), 1)
        self.assertEqual(block_count(17, 16), 2)

    def test_internal_waste_is_bounded_by_one_block(self):
        for length in (1, 7, 16, 31, 33, 100):
            with self.subTest(length=length):
                self.assertLess(internal_waste(length, 16), 16)
                self.assertGreaterEqual(internal_waste(length, 16), 0)

    def test_config_rejects_zero_geometry(self):
        for field in ("block_size", "num_kv_heads", "head_dim", "dtype_bytes"):
            with self.subTest(field=field):
                with self.assertRaises(PagedCacheError):
                    PageConfig(**{field: 0})

    def test_byte_accounting_formulas(self):
        config = PageConfig(block_size=16, num_kv_heads=8, head_dim=128, dtype_bytes=2)
        self.assertEqual(config.per_token_bytes, 2 * 8 * 128 * 2)
        self.assertEqual(config.block_bytes, 16 * config.per_token_bytes)
        self.assertEqual(paged_bytes([37, 37], config, layers=2), 2 * 3 * config.block_bytes * 2)
        self.assertEqual(contiguous_bytes([37, 37], config, max_length=512, layers=2),
                         2 * 512 * config.per_token_bytes * 2)


class WasteTest(unittest.TestCase):
    def test_paged_waste_is_an_order_of_magnitude_below_contiguous(self):
        lengths = [37] * 8
        paged = wasted_fraction_for_lengths(lengths, block_size=16)
        contiguous = contiguous_waste_fraction(lengths, max_length=512)
        # 8 sequences x 37 tokens in blocks of 16 -> 24 blocks, 384 slots, 296 used.
        self.assertAlmostEqual(paged, (384 - 296) / 384, places=6)
        self.assertGreater(contiguous, 0.9)
        self.assertGreater(contiguous / paged, 4)

    def test_paged_bytes_beat_contiguous_bytes_on_real_lengths(self):
        config = PageConfig(block_size=16, num_kv_heads=8, head_dim=128)
        lengths = [37] * 8
        self.assertGreater(contiguous_bytes(lengths, config, 512) / paged_bytes(lengths, config), 10)

    def test_waste_fractions_of_empty_inputs_are_zero(self):
        self.assertEqual(wasted_fraction_for_lengths([], 16), 0.0)
        self.assertEqual(contiguous_waste_fraction([], 512), 0.0)


class CacheTest(unittest.TestCase):
    def test_append_and_gather_roundtrip(self):
        cache = tiny_cache()
        cache.allocate(1)
        data = tokens(6)
        cache.append(1, data, data * 2)
        keys, values = cache.gather(1)
        self.assertTrue(torch.equal(keys, data))
        self.assertTrue(torch.equal(values, data * 2))
        self.assertEqual(cache.length(1), 6)
        self.assertEqual(cache.block_table(1), [0, 1])

    def test_gather_excludes_the_unused_tail_of_the_last_block(self):
        cache = tiny_cache()
        cache.allocate(1)
        cache.append(1, tokens(5), tokens(5))

        # Poison the tail of the second block: it must not appear in the gather.
        table = cache.block_table(1)
        cache.keys[table[-1], 1:] = 1e6
        keys, _ = cache.gather(1)
        self.assertEqual(tuple(keys.shape), (5, 2))
        self.assertLess(float(keys.abs().max()), 1e5)

    def test_appending_across_a_block_boundary(self):
        cache = tiny_cache(block_size=4)
        cache.allocate(1)
        cache.append(1, tokens(3), tokens(3))
        cache.append(1, tokens(7, offset=100), tokens(7, offset=200))
        keys, values = cache.gather(1)
        expected = torch.cat([tokens(3), tokens(7, offset=100)])
        self.assertTrue(torch.equal(keys, expected))
        self.assertEqual(cache.block_table(1), [0, 1, 2])

    def test_empty_sequence_gathers_nothing(self):
        cache = tiny_cache()
        cache.allocate(1)
        keys, values = cache.gather(1)
        self.assertEqual(tuple(keys.shape), (0, 2))
        self.assertEqual(tuple(values.shape), (0, 2))

    def test_wrong_width_and_shape_are_rejected(self):
        cache = tiny_cache()
        cache.allocate(1)
        with self.assertRaises(PagedCacheError):
            cache.append(1, torch.zeros(2, 3), torch.zeros(2, 3))
        with self.assertRaises(PagedCacheError):
            cache.append(1, torch.zeros(4), torch.zeros(4))
        with self.assertRaises(PagedCacheError):
            cache.append(99, torch.zeros(2, 2), torch.zeros(2, 2))

    def test_running_out_of_blocks_is_loud(self):
        cache = tiny_cache(max_blocks=1, block_size=4)
        cache.allocate(1)
        with self.assertRaises(PagedCacheError):
            cache.append(1, tokens(5), tokens(5))


class SharingTest(unittest.TestCase):
    def test_sharing_increments_reference_counts(self):
        cache = tiny_cache()
        cache.allocate(1)
        cache.append(1, tokens(9), tokens(9))
        shared = cache.share_prefix(1, 2)
        self.assertEqual(shared, 3)
        for block in cache.block_table(1):
            self.assertEqual(cache.reference_count(block), 2)
        self.assertEqual(cache.report().shared_blocks, 3)

    def test_shared_sequences_read_the_same_tokens(self):
        cache = tiny_cache()
        cache.allocate(1)
        data = tokens(9)
        cache.append(1, data, data)
        cache.share_prefix(1, 2)
        self.assertTrue(torch.equal(cache.gather(1)[0], cache.gather(2)[0]))

    def test_sharing_saves_the_bytes_it_claims(self):
        cache = tiny_cache(block_size=4)
        cache.allocate(1)
        cache.append(1, tokens(8), tokens(8))
        cache.share_prefix(1, 2)
        report = cache.report()
        self.assertEqual(report.blocks, 2)
        self.assertEqual(report.sharing_saving_bytes, 2 * cache.config.block_bytes)
        self.assertEqual(report.waste_fraction, 0.0)

    def test_write_to_a_shared_block_copies_it_first(self):
        cache = tiny_cache(block_size=4)
        cache.allocate(1)
        # Five tokens leave the second block half full, so the child's next
        # write lands inside a shared block and forces a copy.
        parent = tokens(5)
        cache.append(1, parent, parent)
        cache.share_prefix(1, 2)
        first_block, shared_block = cache.block_table(2)

        child = torch.full((1, 2), -1.0)
        cache.append(2, child, child)

        self.assertNotEqual(cache.block_table(2)[1], shared_block)
        self.assertEqual(cache.reference_count(shared_block), 1)
        # The fully shared first block is untouched and still shared.
        self.assertEqual(cache.block_table(2)[0], first_block)
        self.assertEqual(cache.reference_count(first_block), 2)
        self.assertTrue(torch.equal(cache.gather(1)[0], parent))
        self.assertEqual(float(cache.gather(2)[0][-1, 0]), -1.0)

    def test_freeing_the_parent_keeps_the_child_alive(self):
        cache = tiny_cache(block_size=4)
        cache.allocate(1)
        data = tokens(4)
        cache.append(1, data, data)
        cache.share_prefix(1, 2)
        cache.free(1)
        self.assertEqual(cache.report().blocks, 1)
        self.assertTrue(torch.equal(cache.gather(2)[0], data))
        self.assertEqual(cache.reference_count(cache.block_table(2)[0]), 1)

    def test_freeing_everything_reclaims_every_block(self):
        cache = tiny_cache(block_size=4, max_blocks=8)
        cache.allocate(1)
        cache.append(1, tokens(6), tokens(6))
        cache.share_prefix(1, 2)
        cache.free(1)
        cache.free(2)
        report = cache.report()
        self.assertEqual(report.blocks, 0)
        self.assertEqual(report.bytes_allocated, 0)
        self.assertEqual(len(cache._free), 8)

    def test_cannot_share_into_an_existing_sequence(self):
        cache = tiny_cache()
        cache.allocate(1)
        cache.allocate(2)
        with self.assertRaises(PagedCacheError):
            cache.share_prefix(1, 2)
        with self.assertRaises(PagedCacheError):
            cache.share_prefix(99, 5)

    def test_double_free_is_rejected(self):
        cache = tiny_cache()
        cache.allocate(1)
        cache.free(1)
        with self.assertRaises(PagedCacheError):
            cache.free(1)

    def test_reset_returns_to_a_fresh_cache(self):
        cache = tiny_cache()
        cache.allocate(1)
        cache.append(1, tokens(5), tokens(5))
        cache.reset()
        self.assertEqual(cache.sequences(), [])
        self.assertEqual(cache.report().blocks, 0)


class ReportTest(unittest.TestCase):
    def test_report_counts_physical_and_logical_separately(self):
        cache = tiny_cache(block_size=4)
        cache.allocate(1)
        cache.append(1, tokens(5), tokens(5))
        cache.share_prefix(1, 2)
        report = cache.report()
        self.assertEqual(report.blocks, 2)  # physical
        self.assertEqual(report.slots, 16)  # two sequences x two blocks x 4
        self.assertEqual(report.tokens, 10)
        self.assertAlmostEqual(report.waste_fraction, 6 / 16)

    def test_bytes_allocated_matches_blocks(self):
        cache = tiny_cache(block_size=4)
        cache.allocate(1)
        cache.append(1, tokens(9), tokens(9))
        report = cache.report()
        self.assertEqual(report.bytes_allocated, report.blocks * cache.config.block_bytes)
        self.assertEqual(report.blocks, 3)

    def test_reference_count_range_check(self):
        cache = tiny_cache(max_blocks=4)
        with self.assertRaises(PagedCacheError):
            cache.reference_count(4)
        with self.assertRaises(PagedCacheError):
            cache.reference_count(-1)

    def test_memory_report_is_frozen(self):
        report = MemoryReport(
            blocks=1, slots=4, tokens=3, bytes_allocated=16,
            bytes_referenced_extra=0, shared_blocks=0,
        )
        self.assertAlmostEqual(report.waste_fraction, 0.25)
        with self.assertRaises(Exception):
            report.blocks = 2


class AgainstReferenceTest(unittest.TestCase):
    def test_paged_contents_match_a_plain_list_cache(self):
        generator = torch.Generator().manual_seed(0)
        cache = tiny_cache(block_size=8, max_blocks=64)
        reference: dict[int, torch.Tensor] = {}
        for sequence in range(6):
            cache.allocate(sequence)
            reference[sequence] = torch.zeros(0, 2)
        for step in range(12):
            for sequence in range(6):
                if (sequence + step) % 5 == 0:
                    continue  # ragged growth, as real batch decoding has
                new = torch.randn(1, 2, generator=generator)
                cache.append(sequence, new, new)
                reference[sequence] = torch.cat([reference[sequence], new])
        for sequence in range(6):
            keys, _ = cache.gather(sequence)
            self.assertTrue(torch.equal(keys, reference[sequence]))
            self.assertEqual(cache.length(sequence), reference[sequence].shape[0])

    def test_beam_search_sharing_matches_manual_copying(self):
        cache = tiny_cache(block_size=4, max_blocks=64)
        prompt = tokens(6)
        cache.allocate(0)
        cache.append(0, prompt, prompt)
        beams = 4
        for beam in range(1, beams + 1):
            cache.share_prefix(0, beam)
            cache.append(beam, torch.full((2, 2), float(beam)), torch.full((2, 2), float(beam)))
        # Every beam sees the prompt, and no beam sees another beam's tokens.
        for beam in range(1, beams + 1):
            keys, _ = cache.gather(beam)
            self.assertTrue(torch.equal(keys[:6], prompt))
            self.assertEqual(set(keys[6:, 0].tolist()), {float(beam)})
        self.assertEqual(cache.report().blocks, math.ceil(8 / 4) + beams)


if __name__ == "__main__":
    unittest.main()
