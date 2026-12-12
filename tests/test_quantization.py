import unittest

import torch
from torch import nn

from quant.gptq import GPTQ, MinMaxQuant, rtn_
from quant.w8a8 import quant_act, smooth_ln_fcs


class QuantizationTests(unittest.TestCase):
    def test_minmax_grid_contains_zero(self):
        weights = torch.tensor([
            [0.3, 1.0, 4.0],
            [-3.0, -0.9, -0.5],
            [-1.0, 0.0, 2.0],
            [0.0, 0.0, 0.0],
        ])
        probes = torch.linspace(-8, 8, 1025).expand(weights.shape[0], -1)
        for bits in (3, 4):
            with self.subTest(bits=bits):
                quant = MinMaxQuant(bits).fit(weights)
                for row in quant(probes):
                    self.assertLessEqual(row.unique().numel(), 2 ** bits)
                    self.assertTrue((row == 0).any().item())
                zeros = torch.zeros_like(weights[:, :1])
                torch.testing.assert_close(quant(zeros), zeros, atol=0, rtol=0)

    @torch.no_grad()
    def test_gptq_reduces_correlated_input_error(self):
        generator = torch.Generator().manual_seed(0)
        out_features, in_features, rank = 24, 160, 8
        weight = torch.randn(out_features, in_features, generator=generator)
        basis = torch.randn(rank, in_features, generator=generator)
        signal = torch.randn(512, rank, generator=generator) @ basis
        inputs = signal + 0.1 * torch.randn(signal.shape, generator=generator)
        calibration, evaluation = inputs.chunk(2)
        expected = weight @ evaluation.t()
        layer = nn.Linear(in_features, out_features, bias=False)

        for bits in (3, 4):
            with self.subTest(bits=bits):
                layer.weight.copy_(weight)
                rtn_(layer, bits)
                rtn_error = (expected - layer.weight @ evaluation.t()).square().sum().item()

                errors = []
                for actorder in (False, True):
                    layer.weight.copy_(weight)
                    gptq = GPTQ(layer)
                    for batch in calibration.split(64):
                        gptq.add_batch(batch)
                    gptq.quantize(bits, actorder=actorder)
                    error = (expected - layer.weight @ evaluation.t()).square().sum().item()
                    errors.append(error)

                gptq_error, ordered_error = errors
                self.assertLess(gptq_error, rtn_error)
                self.assertLess(ordered_error, rtn_error)
                self.assertLessEqual(ordered_error, 1.2 * gptq_error)

    @torch.no_grad()
    def test_layernorm_smoothing_preserves_fp32_outputs(self):
        generator = torch.Generator().manual_seed(1)
        ln = nn.LayerNorm(32)
        linears = [nn.Linear(32, 24), nn.Linear(32, 16)]
        ln.weight.copy_(torch.rand(32, generator=generator) + 0.5)
        ln.bias.copy_(torch.randn(32, generator=generator))
        for linear in linears:
            linear.weight.copy_(0.1 * torch.randn(linear.weight.shape, generator=generator))
            linear.bias.copy_(0.1 * torch.randn(linear.bias.shape, generator=generator))
        inputs = torch.randn(2, 12, 32, generator=generator)
        normalized = ln(inputs)
        expected = [linear(normalized) for linear in linears]

        smooth_ln_fcs(ln, linears, normalized.abs().amax(dim=(0, 1)), alpha=0.5)

        smoothed = ln(inputs)
        self.assertFalse(torch.equal(smoothed, normalized))
        for linear, output in zip(linears, expected):
            torch.testing.assert_close(linear(smoothed), output, atol=1e-5, rtol=0)

    def test_per_token_int8_has_at_most_255_levels(self):
        ramp = torch.linspace(-1, 1, 1025)
        scales = torch.tensor([[0.001, 0.25], [0.0, 4.0]])
        inputs = ramp * scales.unsqueeze(-1)

        quantized = quant_act(inputs, "per_token")

        for token, scale in zip(quantized.flatten(0, 1), scales.flatten()):
            self.assertLessEqual(token.unique().numel(), 255)
            self.assertEqual(token[512].item(), 0)
            torch.testing.assert_close(token[[0, -1]], torch.stack((-scale, scale)))
