"""Warmup and decay must be shaped, monotone where they claim to be, and pure."""

from __future__ import annotations

import unittest

import torch

from ultron_core.schedule import LRSchedule, learning_rate_at, make_scheduler


class ShapeTests(unittest.TestCase):
    def test_warmup_rises_then_decay_falls(self):
        schedule = LRSchedule(warmup_steps=10, total_steps=110, min_ratio=0.1)
        warm = [schedule.multiplier(step) for step in range(10)]
        self.assertEqual(warm, sorted(warm), "warmup must not fall")
        self.assertAlmostEqual(schedule.multiplier(10), 1.0)
        decay = [schedule.multiplier(step) for step in range(10, 111)]
        self.assertEqual(decay, sorted(decay, reverse=True), "decay must not rise")
        self.assertAlmostEqual(schedule.multiplier(110), 0.1, places=6)

    def test_step_zero_is_not_zero(self):
        schedule = LRSchedule(warmup_steps=100, total_steps=1000)
        self.assertGreater(schedule.multiplier(0), 0.0)
        self.assertAlmostEqual(schedule.multiplier(0), 1 / 100)

    def test_past_the_end_it_floors_instead_of_going_negative(self):
        schedule = LRSchedule(warmup_steps=4, total_steps=8, min_ratio=0.2)
        for step in (8, 9, 10_000):
            self.assertAlmostEqual(schedule.multiplier(step), 0.2)

    def test_no_warmup_starts_at_full_rate(self):
        schedule = LRSchedule(warmup_steps=0, total_steps=10, min_ratio=0.5)
        self.assertAlmostEqual(schedule.multiplier(0), 1.0)
        self.assertAlmostEqual(schedule.multiplier(10), 0.5)

    def test_multiplier_is_pure(self):
        schedule = LRSchedule(warmup_steps=3, total_steps=30)
        first = schedule.multiplier(7)
        self.assertEqual(schedule.multiplier(7), first)
        self.assertEqual(schedule.multiplier(7), first)

    def test_describe_reports_the_knobs(self):
        described = LRSchedule(warmup_steps=5, total_steps=50, min_ratio=0.05).describe()
        self.assertEqual(described["warmup_steps"], 5)
        self.assertEqual(described["total_steps"], 50)
        self.assertAlmostEqual(described["min_ratio"], 0.05)
        self.assertAlmostEqual(described["multiplier_at_start"], 1 / 5)


class ValidationTests(unittest.TestCase):
    def test_bad_arguments_are_refused(self):
        with self.assertRaises(TypeError):
            LRSchedule(warmup_steps=True, total_steps=10)
        with self.assertRaises(ValueError):
            LRSchedule(warmup_steps=-1, total_steps=10)
        with self.assertRaises(ValueError):
            LRSchedule(warmup_steps=5, total_steps=0)
        with self.assertRaises(ValueError):
            LRSchedule(warmup_steps=5, total_steps=10, min_ratio=-0.1)
        with self.assertRaises(ValueError):
            LRSchedule(warmup_steps=5, total_steps=10, min_ratio=1.5)
        with self.assertRaises(ValueError):
            LRSchedule(warmup_steps=11, total_steps=10)

    def test_negative_or_non_integer_step_is_refused(self):
        schedule = LRSchedule(warmup_steps=1, total_steps=2)
        with self.assertRaises(ValueError):
            schedule.multiplier(-1)
        with self.assertRaises(TypeError):
            schedule.multiplier(1.5)


class OptimizerTests(unittest.TestCase):
    def test_lambda_lr_follows_the_schedule(self):
        schedule = LRSchedule(warmup_steps=2, total_steps=6, min_ratio=0.0)
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(3))], lr=1.0)
        scheduler = make_scheduler(optimizer, schedule)
        observed = []
        for _ in range(7):
            observed.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertEqual(observed, [schedule.multiplier(step) for step in range(7)])

    def test_learning_rate_at_scales_the_base_rate(self):
        schedule = LRSchedule(warmup_steps=0, total_steps=10, min_ratio=0.5)
        self.assertAlmostEqual(learning_rate_at(3e-4, schedule, 0), 3e-4)
        self.assertAlmostEqual(learning_rate_at(3e-4, schedule, 10), 1.5e-4)
        with self.assertRaises(ValueError):
            learning_rate_at(0.0, schedule, 0)

    def test_each_parameter_group_keeps_its_own_base_rate(self):
        schedule = LRSchedule(warmup_steps=1, total_steps=4, min_ratio=0.0)
        first = torch.nn.Parameter(torch.zeros(2))
        second = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.SGD(
            [{"params": [first], "lr": 1.0}, {"params": [second], "lr": 2.0}],
        )
        scheduler = make_scheduler(optimizer, schedule)
        optimizer.step()
        scheduler.step()
        multiplier = schedule.multiplier(1)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1.0 * multiplier)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 2.0 * multiplier)

    def test_bad_construction_is_refused(self):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=1.0)
        with self.assertRaises(TypeError):
            make_scheduler(optimizer, {"warmup_steps": 1})
        with self.assertRaises(TypeError):
            make_scheduler(object(), LRSchedule())


if __name__ == "__main__":
    unittest.main()
