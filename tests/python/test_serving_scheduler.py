"""Tests for continuous batching: throughput, admission, preemption."""

import unittest

from ultron_core.serving_scheduler import (
    BatchPlan,
    ContinuousBatcher,
    Request,
    SchedulerError,
    SchedulerStats,
    Session,
    WaveBatcher,
    makespan,
    skewed_workload,
    throughput_gain,
    uniform_workload,
    utilisation_gain,
)


def single_batch(*requests: Request) -> list[tuple[int, Request]]:
    return [(request.arrival_step, request) for request in requests]


class RequestTest(unittest.TestCase):
    def test_validates_fields(self):
        with self.assertRaises(SchedulerError):
            Request(request_id=-1, prompt_tokens=1, output_tokens=1)
        with self.assertRaises(SchedulerError):
            Request(request_id=0, prompt_tokens=-1, output_tokens=1)
        with self.assertRaises(SchedulerError):
            Request(request_id=0, prompt_tokens=1, output_tokens=0)

    def test_total_tokens(self):
        self.assertEqual(Request(0, prompt_tokens=7, output_tokens=3).total_tokens, 10)

    def test_session_progress(self):
        session = Session(request=Request(0, prompt_tokens=4, output_tokens=2), prefill_tokens=4)
        self.assertEqual(session.length, 4)
        self.assertFalse(session.done)
        session.generated = 2
        self.assertTrue(session.done)
        self.assertEqual(session.length, 6)


class PlanTest(unittest.TestCase):
    def test_batch_plan_reports_its_size(self):
        plan = BatchPlan(
            step=3, running=(1, 2, 3), admitted=(3,), finished=(), preempted=(), waiting=1
        )
        self.assertEqual(plan.batch_size, 3)
        self.assertEqual(plan.step, 3)


class StatsTest(unittest.TestCase):
    def test_derived_metrics(self):
        stats = SchedulerStats(steps=10, generated=40, slot_steps=80, latencies=[3, 5])
        self.assertAlmostEqual(stats.utilisation, 0.5)
        self.assertAlmostEqual(stats.mean_batch, 4.0)
        self.assertAlmostEqual(stats.mean_latency, 4.0)
        self.assertEqual(stats.as_dict()["generated"], 40.0)

    def test_empty_stats_do_not_divide_by_zero(self):
        stats = SchedulerStats()
        self.assertEqual(stats.utilisation, 0.0)
        self.assertEqual(stats.mean_batch, 0.0)
        self.assertEqual(stats.mean_latency, 0.0)
        self.assertEqual(stats.mean_first_token, 0.0)


class ContinuousTest(unittest.TestCase):
    def test_skewed_workload_beats_wave_batching(self):
        work = skewed_workload(size=32, slots=8)
        continuous = ContinuousBatcher(slots=8).run(work)
        wave = WaveBatcher(slots=8).run(work)
        self.assertGreater(throughput_gain(continuous, wave), 2.5)
        self.assertGreater(utilisation_gain(continuous, wave), 4.0)
        self.assertLess(continuous.steps, wave.steps / 2)
        self.assertEqual(continuous.generated, wave.generated)

    def test_uniform_workload_has_nothing_to_gain(self):
        work = uniform_workload(size=32, length=16)
        continuous = ContinuousBatcher(slots=8).run(work)
        wave = WaveBatcher(slots=8).run(work)
        self.assertAlmostEqual(throughput_gain(continuous, wave), 1.0, places=6)
        self.assertEqual(continuous.steps, wave.steps)

    def test_every_request_finishes_once(self):
        work = skewed_workload(size=16, slots=4)
        stats = ContinuousBatcher(slots=4).run(work)
        self.assertEqual(len(stats.latencies), 16)
        self.assertEqual(stats.admissions, 16)
        self.assertEqual(stats.preemptions, 0)

    def test_batch_never_exceeds_the_slot_count(self):
        work = skewed_workload(size=32, slots=6)
        batcher = ContinuousBatcher(slots=6)
        sizes = []
        pending = [(0, request) for _, request in work]
        batcher.waiting.extend(request for _, request in pending)
        for step in range(400):
            if not batcher.waiting and not batcher.sessions:
                break
            plan = batcher.step(step)
            sizes.append(plan.batch_size)
        self.assertLessEqual(max(sizes), 6)

    def test_arrivals_are_respected(self):
        work = [
            (0, Request(0, prompt_tokens=4, output_tokens=10)),
            (5, Request(1, prompt_tokens=4, output_tokens=10)),
        ]
        stats = ContinuousBatcher(slots=2).run(work)
        self.assertEqual(stats.admissions, 2)
        self.assertEqual(len(stats.latencies), 2)
        # The late request cannot have finished before it arrived.
        self.assertGreaterEqual(stats.steps, 15)

    def test_tight_cache_preempts_and_stays_within_the_budget(self):
        work = skewed_workload(size=16, slots=8)
        stats = ContinuousBatcher(slots=8, max_blocks=40).run(work)
        self.assertGreater(stats.preemptions, 0)
        self.assertGreater(stats.recomputed_tokens, 0)
        self.assertLessEqual(stats.high_water_blocks, 40)
        self.assertEqual(len(stats.latencies), 16)

    def test_reservation_trades_throughput_for_predictability(self):
        work = skewed_workload(size=16, slots=8)
        recompute = ContinuousBatcher(slots=8, max_blocks=40).run(work)
        reserve = ContinuousBatcher(slots=8, max_blocks=40, preemption="none").run(work)
        self.assertEqual(reserve.preemptions, 0)
        self.assertGreater(recompute.preemptions, 0)
        # Reserving the whole run keeps the cache predictable and the batch smaller.
        self.assertGreater(recompute.mean_batch, reserve.mean_batch)
        self.assertLessEqual(reserve.high_water_blocks, 40)
        self.assertEqual(len(reserve.latencies), 16)

    def test_validation(self):
        for kwargs in ({"slots": 0}, {"max_blocks": 0}, {"preemption": "magic"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(SchedulerError):
                    ContinuousBatcher(**kwargs)

    def test_runs_are_deterministic(self):
        work = skewed_workload(size=12, slots=4)
        first = ContinuousBatcher(slots=4).run(list(work))
        second = ContinuousBatcher(slots=4).run(list(work))
        self.assertEqual(first.as_dict(), second.as_dict())


class WaveTest(unittest.TestCase):
    def test_wave_holds_every_slot_until_the_longest_finishes(self):
        work = [
            (0, Request(0, prompt_tokens=4, output_tokens=2)),
            (0, Request(1, prompt_tokens=4, output_tokens=10)),
        ]
        stats = WaveBatcher(slots=2).run(work)
        self.assertEqual(stats.steps, 10)
        self.assertEqual(stats.slot_steps, 20)
        self.assertEqual(stats.generated, 12)
        self.assertAlmostEqual(stats.utilisation, 0.6)

    def test_wave_validation(self):
        with self.assertRaises(SchedulerError):
            WaveBatcher(slots=0)


class HelperTest(unittest.TestCase):
    def test_gain_helpers_reject_empty_baselines(self):
        with self.assertRaises(SchedulerError):
            utilisation_gain(SchedulerStats(generated=1, slot_steps=1), SchedulerStats())
        with self.assertRaises(SchedulerError):
            throughput_gain(SchedulerStats(generated=1, steps=1), SchedulerStats())

    def test_makespan_compares_both_schedulers(self):
        work = skewed_workload(size=16, slots=8)
        continuous = makespan(work, slots=8, continuous=True)
        wave = makespan(work, slots=8, continuous=False)
        self.assertLess(continuous, wave)


if __name__ == "__main__":
    unittest.main()
