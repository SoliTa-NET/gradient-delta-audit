from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from grad_delta.__main__ import main
from grad_delta.qwen_case import (
    load_fixture, local_linear_reference, make_top_coefficients, sc_ideal_seeds, sc_losses_and_delta,
)


class QwenCaseMathTests(unittest.TestCase):
    def test_historical_fixture_token_identity(self):
        fixture = load_fixture()
        self.assertEqual(len(fixture["prompt_ids"]), 74)
        self.assertEqual(fixture["response_ids"], [21, 151645])

    def test_sc_delta_matches_autograd_of_frozen_losses(self):
        generator = torch.Generator().manual_seed(37)
        logits = torch.randn(3, 37, generator=generator, dtype=torch.float32, requires_grad=True)
        q = torch.softmax(torch.randn(3, 37, generator=generator), dim=-1)
        top = make_top_coefficients(q, logits.detach().log_softmax(-1), 7)
        full, truncated, direct = sc_losses_and_delta(logits, q, top, -0.31)
        expected = torch.autograd.grad(full - truncated, logits)[0].double()
        # The losses use FP32 coefficients and log-softmax, whereas the direct
        # formula promotes the saved finite inputs before doing its arithmetic.
        torch.testing.assert_close(direct, expected, rtol=1e-4, atol=5e-8)

    def test_fp64_local_linear_reference_matches_autograd(self):
        generator = torch.Generator().manual_seed(71)
        x = torch.randn(2, 3, 5, generator=generator, dtype=torch.float64)
        weight = torch.randn(4, 5, generator=generator, dtype=torch.float64, requires_grad=True)
        seed = torch.randn(2, 3, 4, generator=generator, dtype=torch.float64)
        output = F.linear(x, weight)
        expected = torch.autograd.grad(output, weight, grad_outputs=seed)[0]
        torch.testing.assert_close(local_linear_reference(seed, x), expected, rtol=1e-13, atol=1e-13)

    def test_frozen_seed_linearization_does_not_recompute_logsoftmax(self):
        generator = torch.Generator().manual_seed(27)
        old_logits = torch.randn(2, 19, generator=generator)
        new_logits = torch.randn(2, 19, generator=generator, requires_grad=True)
        q = torch.softmax(torch.randn(2, 19, generator=generator), -1)
        top = make_top_coefficients(q, old_logits.log_softmax(-1), 5)
        fixed = sc_ideal_seeds(q, old_logits.log_softmax(-1), top, 0.4)
        recomputed = sc_ideal_seeds(q, new_logits.detach().log_softmax(-1), top, 0.4)
        self.assertGreater(float(torch.linalg.vector_norm(fixed["delta"] - recomputed["delta"])), 1e-5)
        linear_loss = (new_logits * fixed["delta"].float()).sum()
        actual = torch.autograd.grad(linear_loss, new_logits)[0]
        torch.testing.assert_close(actual, fixed["delta"].float())

    def test_recomputed_top_coefficients_change_the_comparison_target(self):
        generator = torch.Generator().manual_seed(48)
        logits = torch.randn(2, 37, generator=generator)
        actor_logp = logits.log_softmax(-1)
        q = logits.softmax(-1)
        changed_logp = (logits + 0.4 * torch.linspace(-1, 1, 37)).log_softmax(-1)
        recomputed = make_top_coefficients(q, actor_logp, 7)
        frozen_from_other_state = make_top_coefficients(q, changed_logp, 7)
        near_zero = sc_ideal_seeds(q, actor_logp, recomputed, 1.0)["delta"]
        changed_target = sc_ideal_seeds(q, actor_logp, frozen_from_other_state, 1.0)["delta"]
        self.assertLess(float(torch.linalg.vector_norm(near_zero)), 1e-6)
        self.assertGreater(float(torch.linalg.vector_norm(changed_target)), 1e-3)

    def test_missing_model_fails_without_writing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "result.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = main(["qwen", "--device", "cpu", "--model", str(Path(directory) / "missing"),
                             "--json", str(report)])
            self.assertEqual(code, 1)
            self.assertFalse(report.exists())


if __name__ == "__main__":
    unittest.main()
