"""Tests for the Muon optimizer.

The interesting claims are numerical: the Newton-Schulz step really does move the
update towards orthogonal, the step size does not depend on the matrix aspect
ratio, and the optimizer really does minimise. Each is measured, and the
approximation's *limit* is asserted too - the published coefficients do not reach
exact orthogonality, and a test that pretended otherwise would be lying.
"""

import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.muon import (  # noqa: E402
    Muon,
    MuonError,
    exact_orthogonalise,
    newton_schulz,
    orthogonalisation_error,
    split_parameters,
    step_norm,
    theoretical_step_norm,
)


class NewtonSchulzTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.matrix = torch.randn(64, 32)

    def test_output_shape_is_preserved(self):
        self.assertEqual(newton_schulz(self.matrix).shape, (64, 32))
        self.assertEqual(newton_schulz(self.matrix.T).shape, (32, 64))

    def test_singular_values_land_near_one(self):
        singular = torch.linalg.svdvals(newton_schulz(self.matrix))
        self.assertLess(singular.max().item(), 1.3)
        self.assertGreater(singular.min().item(), 0.6)

    def test_more_steps_are_better_but_never_exact(self):
        errors = [orthogonalisation_error(self.matrix, steps) for steps in (1, 3, 5, 12)]
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        # The published coefficients do not make one a fixed point; the error
        # floors well above zero and the module says so rather than hiding it.
        self.assertGreater(errors[3], 0.1)

    def test_step_norm_matches_the_orthogonal_ideal(self):
        ideal = theoretical_step_norm((64, 32))
        self.assertAlmostEqual(step_norm(self.matrix) / ideal, 0.85, delta=0.15)

    def test_approximation_is_close_to_the_exact_svd(self):
        difference = (newton_schulz(self.matrix, 5) - exact_orthogonalise(self.matrix)).abs()
        self.assertLess(difference.max().item(), 0.2)

    def test_exact_orthogonalise_is_exactly_orthogonal(self):
        orthogonal = exact_orthogonalise(self.matrix)
        gram = orthogonal.T @ orthogonal
        identity = torch.eye(gram.shape[0])
        self.assertLess((gram - identity).abs().max().item(), 1e-4)

    def test_zero_matrix_is_finite(self):
        output = newton_schulz(torch.zeros(8, 8))
        self.assertTrue(torch.isfinite(output).all())

    def test_long_and_wide_agree_on_singular_values(self):
        wide = torch.linalg.svdvals(newton_schulz(self.matrix))
        tall = torch.linalg.svdvals(newton_schulz(self.matrix.T))
        self.assertTrue(torch.allclose(wide.sort().values, tall.sort().values, atol=1e-4))

    def test_rejects_non_matrix(self):
        with self.assertRaises(MuonError):
            newton_schulz(torch.randn(8))

    def test_rejects_zero_steps(self):
        with self.assertRaises(MuonError):
            newton_schulz(self.matrix, steps=0)

    def test_computes_in_float32_from_bfloat16_input(self):
        half = self.matrix.to(torch.bfloat16)
        self.assertEqual(newton_schulz(half).dtype, torch.float32)


class OptimizerTest(unittest.TestCase):
    def test_minimises_a_quadratic(self):
        torch.manual_seed(1)
        weight = torch.randn(8, 8, requires_grad=True)
        target = torch.randn(8, 8)
        optimizer = Muon([weight], lr=0.05)
        first = None
        for step in range(60):
            optimizer.zero_grad()
            loss = ((weight - target) ** 2).sum()
            loss.backward()
            optimizer.step()
            if step == 0:
                first = float(loss.detach())
        final = float(((weight - target) ** 2).sum().detach())
        self.assertLess(final, first)
        self.assertLess(final, 0.5 * first)

    def test_vector_parameters_use_adamw_path(self):
        bias = torch.randn(16, requires_grad=True)
        optimizer = Muon([bias], lr=0.01)
        (bias * 2).sum().backward()
        before = bias.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(bias.detach(), before))
        self.assertIn("exp_avg", optimizer.state[bias])

    def test_matrix_parameters_carry_momentum(self):
        weight = torch.randn(4, 4, requires_grad=True)
        optimizer = Muon([weight], lr=0.01)
        weight.sum().backward()
        optimizer.step()
        self.assertIn("momentum_buffer", optimizer.state[weight])

    def test_step_follows_the_documented_aspect_scaling(self):
        # The update is lr * sqrt(max(1, rows/cols)) * orthogonal(momentum), and
        # the measurement has to agree with that product rather than with a wish.
        torch.manual_seed(2)
        learning_rate = 0.1
        for shape in ((64, 8), (8, 64), (16, 16)):
            with self.subTest(shape=shape):
                weight = torch.randn(*shape, requires_grad=True)
                gradient = torch.randn(*shape)
                optimizer = Muon([weight], lr=learning_rate)
                weight.grad = gradient.clone()
                before = weight.detach().clone()
                optimizer.step()
                expected = learning_rate * max(1.0, shape[0] / shape[1]) ** 0.5 * step_norm(
                    gradient
                )
                observed = (weight.detach() - before).norm().item()
                self.assertAlmostEqual(observed / expected, 1.0, delta=0.05)

    def test_weight_decay_shrinks_the_weights(self):
        weight = torch.full((4, 4), 0.5, requires_grad=True)
        plain = torch.full((4, 4), 0.5, requires_grad=True)
        decayed = Muon([weight], lr=0.1, weight_decay=0.5)
        undecayed = Muon([plain], lr=0.1)
        for optimizer, parameter in ((decayed, weight), (undecayed, plain)):
            parameter.grad = torch.zeros_like(parameter)
            optimizer.step()
        self.assertLess(weight.detach().abs().sum().item(), plain.detach().abs().sum().item())

    def test_constant_gradients_make_nesterov_invisible(self):
        # Documented behaviour, not a bug: with an unchanging gradient both buffers
        # are collinear with it and orthogonalisation discards the magnitude where
        # they differ, so the two settings agree exactly.
        torch.manual_seed(3)
        start = torch.randn(8, 8)
        results = []
        for nesterov in (True, False):
            weight = start.clone().requires_grad_(True)
            optimizer = Muon([weight], lr=0.1, nesterov=nesterov)
            for _ in range(3):
                weight.grad = torch.ones_like(weight)
                optimizer.step()
            results.append(weight.detach().clone())
        self.assertTrue(torch.allclose(results[0], results[1], atol=1e-5))

    def test_turning_gradients_make_nesterov_visible(self):
        torch.manual_seed(4)
        start = torch.randn(8, 8)
        results = []
        for nesterov in (True, False):
            weight = start.clone().requires_grad_(True)
            optimizer = Muon([weight], lr=0.1, nesterov=nesterov)
            torch.manual_seed(5)
            for _ in range(4):
                weight.grad = torch.randn(8, 8)
                optimizer.step()
            results.append(weight.detach().clone())
        self.assertFalse(torch.allclose(results[0], results[1], atol=1e-6))

    def test_state_is_per_parameter(self):
        first = torch.randn(4, 4, requires_grad=True)
        second = torch.randn(4, 4, requires_grad=True)
        optimizer = Muon([first, second], lr=0.01)
        first.sum().backward()
        optimizer.step()
        self.assertIn("momentum_buffer", optimizer.state[first])
        self.assertNotIn("momentum_buffer", optimizer.state[second])

    def test_bad_hyperparameters_are_refused(self):
        weight = torch.randn(4, 4, requires_grad=True)
        for kwargs in ({"lr": 0}, {"lr": -1}, {"momentum": 1.0}, {"weight_decay": 1.0},
                       {"ns_steps": 0}):
            with self.subTest(**kwargs):
                with self.assertRaises(MuonError):
                    Muon([weight], **kwargs)

    def test_sparse_gradients_are_refused(self):
        weight = torch.randn(4, 4, requires_grad=True)
        optimizer = Muon([weight], lr=0.01)
        weight.grad = torch.sparse_coo_tensor(
            torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4)
        )
        with self.assertRaises(MuonError):
            optimizer.step()


class SplitTest(unittest.TestCase):
    def test_hidden_matrices_go_to_muon(self):
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.LayerNorm(16))
        matrices, others = split_parameters(model)
        self.assertEqual(len(matrices), 1)
        self.assertGreaterEqual(len(others), 3)

    def test_embeddings_stay_on_adamw(self):
        model = torch.nn.Sequential(torch.nn.Embedding(10, 4), torch.nn.Linear(4, 2))
        matrices, others = split_parameters(model)
        self.assertEqual(len(matrices), 1)
        names = [id(parameter) for parameter in others]
        self.assertIn(id(model[0].weight), names)

    def test_frozen_parameters_are_skipped(self):
        model = torch.nn.Linear(4, 4)
        model.weight.requires_grad_(False)
        matrices, others = split_parameters(model)
        self.assertEqual(matrices, [])

    def test_non_module_is_refused(self):
        with self.assertRaises(MuonError):
            split_parameters("not a model")


if __name__ == "__main__":
    unittest.main()
