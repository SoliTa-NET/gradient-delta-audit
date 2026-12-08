from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import torch
import torch.nn.functional as F

from grad_delta import audit
from grad_delta.__main__ import main


class AuditTests(unittest.TestCase):
    def test_fixed_mask_analytic_reference_and_loss_baseline(self):
        torch.manual_seed(17)
        x = torch.randn(4, 3, dtype=torch.float64)
        weight = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        last = torch.randn(2, 5, dtype=torch.float64)
        mask = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1],
                             [1, 1, 0, 1, 0], [0, 1, 0, 1, 1]], dtype=torch.float64)
        output = F.linear(F.linear(x, weight) * mask, last)
        a = torch.randn_like(output)
        b = torch.randn_like(output)
        delta = a - b
        reference = ((delta @ last) * mask).T @ x
        loss_a = (output * a).sum()
        loss_b = (output * b).sum()
        existing_grad = torch.full_like(weight, 7.0)
        weight.grad = existing_grad.clone()
        result = audit(output, {"weight": weight}, a, b, delta_seed=delta,
                       loss_a=loss_a, loss_b=loss_b,
                       reference={"weight": reference}, reference_description="analytic fixed-mask VJP",
                       loss_reference_compatible=True,
                       retain_graph=True)
        for name in ("separate_vjp", "delta_seed_vjp", "loss_difference"):
            torch.testing.assert_close(result.gradients[name]["weight"], reference, rtol=1e-12, atol=1e-12)
            self.assertLess(result.report["methods"][name]["aggregate"]["absolute_error_l2"], 1e-12)
        self.assertEqual(result.report["loss_checks"]["status"], "passed_not_a_proof")
        torch.testing.assert_close(weight.grad, existing_grad)
        self.assertFalse(result.gradients["delta_seed_vjp"]["weight"].requires_grad)
        self.assertTrue(torch.autograd.grad(output.sum(), weight)[0].shape == weight.shape)

        def forward(w):
            return F.linear(F.linear(x, w) * mask, last)

        self.assertTrue(torch.autograd.gradcheck(forward, (weight.detach().requires_grad_(True),)))

    def test_separately_rounded_seeds_lose_real_signal(self):
        parameter = torch.tensor([2.0], dtype=torch.float32, requires_grad=True)
        output = parameter * 3.0
        epsilon = 2.0 ** -25
        a = torch.tensor([1.0 + epsilon], dtype=torch.float64)
        b = torch.tensor([1.0], dtype=torch.float64)
        delta = torch.tensor([epsilon], dtype=torch.float64)
        reference = {"p": torch.tensor([3.0 * epsilon], dtype=torch.float64)}
        result = audit(output, {"p": parameter}, a, b, delta_seed=delta,
                       reference=reference, reference_description="exact scalar derivative")
        self.assertEqual(result.gradients["separate_vjp"]["p"].item(), 0.0)
        self.assertAlmostEqual(result.gradients["delta_seed_vjp"]["p"].item(), 3.0 * epsilon)
        self.assertEqual(result.report["methods"]["separate_vjp"]["aggregate"]["relative_error_l2"], 1.0)
        self.assertEqual(result.report["methods"]["delta_seed_vjp"]["aggregate"]["relative_error_l2"], 0.0)
        self.assertGreater(result.report["seeds"]["direct_delta_vs_separate_delta"]["absolute_l2"], 0.0)

    def test_zero_reference_is_undefined_and_missing_delta_cannot_recover_bits(self):
        parameter = torch.tensor([1.0], dtype=torch.float32, requires_grad=True)
        output = parameter.square()
        seed = torch.tensor([1.0], dtype=torch.bfloat16)
        result = audit(output, {"p": parameter}, seed, seed,
                       reference={"p": torch.tensor([0.0], dtype=torch.float64)},
                       reference_description="zero target")
        self.assertEqual(result.gradients["delta_seed_vjp"]["p"].item(), 0.0)
        self.assertIsNone(result.report["methods"]["delta_seed_vjp"]["aggregate"]["relative_error_l2"])
        self.assertIsNone(result.report["comparisons"]["separate_vs_delta_seed"]["relative_l2"])
        self.assertEqual(result.report["seeds"]["delta_source"], "subtracted_from_supplied_seeds")
        self.assertTrue(any("rounded away" in warning for warning in result.report["warnings"]))
        json.dumps(result.report, allow_nan=False)

    def test_missing_reference_does_not_produce_an_error_claim(self):
        parameter = torch.tensor([1.0], dtype=torch.float32, requires_grad=True)
        output = parameter.square()
        a = torch.tensor([1.0 + 2.0 ** -25], dtype=torch.float64)
        b = torch.tensor([1.0], dtype=torch.float64)
        result = audit(output, {"p": parameter}, a, b, delta_seed=a - b)
        self.assertIsNone(result.report["reference"])
        for value in result.report["methods"].values():
            self.assertIsNone(value["aggregate"]["absolute_error_l2"])
            self.assertFalse(value["reference_applied"])
        self.assertGreater(result.report["comparisons"]["separate_vs_delta_seed"]["absolute_l2"], 0.0)
        self.assertTrue(any("not accuracy" in warning for warning in result.report["warnings"]))

    def test_loss_bypassing_output_is_reported_and_not_scored_against_vjp_reference(self):
        parameter = torch.tensor([2.0, -1.0], dtype=torch.float64, requires_grad=True)
        output = parameter * 3.0
        seed = torch.ones_like(output)
        loss_a = output.sum() + parameter.sum()
        loss_b = output.sum()
        result = audit(output, {"p": parameter}, seed, seed,
                       loss_a=loss_a, loss_b=loss_b,
                       reference={"p": torch.zeros_like(parameter)}, reference_description="zero output-boundary VJP",
                       loss_reference_compatible=True)
        self.assertEqual(result.report["loss_checks"]["status"], "inconsistent")
        self.assertFalse(result.report["loss_checks"]["checks"]["loss_a_full_vs_output_boundary"]["passed"])
        self.assertTrue(result.report["loss_checks"]["checks"]["loss_b_full_vs_output_boundary"]["passed"])
        self.assertFalse(result.report["methods"]["loss_difference"]["reference_applied"])
        self.assertIsNone(result.report["methods"]["loss_difference"]["aggregate"]["absolute_error_l2"])
        torch.testing.assert_close(result.gradients["loss_difference"]["p"], torch.ones_like(parameter))

    def test_mismatched_loss_seed_is_not_mislabeled_as_reference_error(self):
        p = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
        y = p.square()
        a, b = torch.tensor([1.0]), torch.tensor([0.0])
        result = audit(y, {"p": p}, a, b, loss_a=(2 * y).sum(), loss_b=(0 * y).sum(),
                       reference={"p": torch.tensor([4.0], dtype=torch.float64)},
                       reference_description="VJP of the supplied seeds", loss_reference_compatible=True)
        self.assertEqual(result.report["loss_checks"]["status"], "inconsistent")
        self.assertFalse(result.report["loss_checks"]["checks"]["seed_a_vs_loss"]["passed"])
        self.assertFalse(result.report["methods"]["loss_difference"]["reference_applied"])

    def test_passing_boundary_checks_does_not_automatically_authorize_loss_reference(self):
        p = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
        y = p * 1e8
        a, b = torch.ones_like(y), torch.ones_like(y)
        # The bypass is tiny relative to either full gradient, but it is the
        # whole true loss difference. A component-relative check can miss it.
        result = audit(y, {"p": p}, a, b, loss_a=y.sum() + 0.5 * p.sum(), loss_b=y.sum(),
                       reference={"p": torch.tensor([0.0], dtype=torch.float64)},
                       reference_description="zero VJP of the supplied seeds")
        self.assertEqual(result.report["loss_checks"]["status"], "passed_not_a_proof")
        self.assertFalse(result.report["loss_checks"]["reference_compatibility_asserted"])
        self.assertFalse(result.report["methods"]["loss_difference"]["reference_applied"])
        self.assertIsNone(result.report["methods"]["loss_difference"]["aggregate"]["absolute_error_l2"])
        self.assertEqual(result.gradients["loss_difference"]["p"].item(), 0.5)
        self.assertEqual(result.gradients["delta_seed_vjp"]["p"].item(), 0.0)

    def test_invalid_inputs_are_rejected_before_backward(self):
        p = torch.tensor([1.0], requires_grad=True)
        y = p.square()
        good = torch.tensor([1.0])
        with self.assertRaisesRegex(ValueError, "same shape"):
            audit(y, {"p": p}, torch.ones(2), good)
        with self.assertRaisesRegex(ValueError, "NaN"):
            audit(y, {"p": p}, torch.tensor([float("nan")]), good)
        with self.assertRaisesRegex(ValueError, "same target tensor"):
            audit(y, {"p": p, "also_p": p}, good, good)
        with self.assertRaisesRegex(ValueError, "reference_description"):
            audit(y, {"p": p}, good, good, reference={"p": good})
        with self.assertRaisesRegex(ValueError, "both loss_a and loss_b"):
            audit(y, {"p": p}, good, good, loss_a=y.sum())
        self.assertEqual(torch.autograd.grad(y.sum(), p)[0].item(), 2.0)

    def test_retention_is_explicit(self):
        p = torch.tensor([2.0], requires_grad=True)
        y = p.square()
        audit(y, [p], torch.ones_like(y), torch.zeros_like(y))
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(y.sum(), p)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 unavailable")
    def test_cuda_bf16_preserves_independent_small_delta(self):
        p = torch.tensor([2.0], dtype=torch.bfloat16, device="cuda", requires_grad=True)
        y = p * 3.0
        eps = 2.0 ** -10
        a = torch.tensor([1.0 + eps], dtype=torch.float64, device="cuda")
        b = torch.tensor([1.0], dtype=torch.float64, device="cuda")
        delta = torch.tensor([eps], dtype=torch.float64, device="cuda")
        result = audit(y, {"p": p}, a, b, delta_seed=delta,
                       reference={"p": torch.tensor([3 * eps], dtype=torch.float64, device="cuda")},
                       reference_description="exact scalar derivative")
        self.assertEqual(result.gradients["separate_vjp"]["p"].item(), 0.0)
        self.assertEqual(result.gradients["delta_seed_vjp"]["p"].item(), 3 * eps)


class DemoTests(unittest.TestCase):
    def test_cli_writes_json_and_svg_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            figure_path = Path(directory) / "curve.svg"
            args = ["demo", "--dtype", "float64", "--scales", "1", "0.01",
                    "--json", str(report_path), "--svg", str(figure_path)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(data["synthetic"])
            self.assertEqual(len(data["rows"]), 2)
            self.assertEqual(data["rows"][0]["audit"]["reference"]["dtypes"]["weight_1"], "float64")
            decomposition = data["rows"][1]["demo_only_error_decomposition"]["separate_vjp"]
            self.assertLessEqual(decomposition["total_absolute_l2"],
                                 decomposition["seed_cast_only_absolute_l2"]
                                 + decomposition["backward_and_output_rounding_absolute_l2"] + 1e-12)
            self.assertTrue(ET.parse(figure_path).getroot().tag.endswith("svg"))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(len(json.loads(report_path.read_text(encoding="utf-8"))["rows"]), 2)


if __name__ == "__main__":
    unittest.main()
