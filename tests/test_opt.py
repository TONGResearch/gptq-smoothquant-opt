from contextlib import ExitStack
from functools import partial
import unittest

import torch
from torch import nn
from transformers import OPTConfig, OPTForCausalLM

from quant.w8a8 import act_stats


class OPTActivationStatsTests(unittest.TestCase):
    @torch.no_grad()
    def test_variable_length_stats_match_individual_forwards(self):
        samples = [torch.tensor([[2, 4, 5]]), torch.tensor([[2, 6, 7, 8, 9]])]
        prefix = "model.decoder.layers."
        for implementation in ("eager", "sdpa"):
            with self.subTest(implementation=implementation), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(5)
                config = OPTConfig(
                    vocab_size=31,
                    hidden_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    ffn_dim=64,
                    max_position_embeddings=32,
                    use_cache=False,
                    attn_implementation=implementation,
                )
                model = OPTForCausalLM(config).eval()
                self.assertEqual(model.config._attn_implementation, implementation)
                model.model.decoder.layers[1].self_attn_layer_norm.weight.mul_(10)
                captured = {}

                def capture(name, _module, inputs, output):
                    x = inputs[0].abs().flatten(0, -2)
                    captured.setdefault(name, []).append((x, output.abs().max()))

                with ExitStack() as hooks:
                    for name, module in model.named_modules():
                        if name.startswith(prefix) and isinstance(module, nn.Linear):
                            handle = module.register_forward_hook(partial(capture, name))
                            hooks.callback(handle.remove)
                    for sample in samples:
                        model(sample)

                q_proj = captured[prefix + "1.self_attn.q_proj"]
                per_text = torch.stack([(x >= 6).float().mean(dim=0) for x, _ in q_proj]).mean(dim=0)
                pooled = (torch.cat([x for x, _ in q_proj]) >= 6).float().mean(dim=0)
                self.assertFalse(torch.equal(per_text, pooled))

                actual = act_stats(model, samples, torch.device("cpu"), keep_tokens=True)

                self.assertEqual(actual.keys(), captured.keys())
                for name, records in captured.items():
                    with self.subTest(linear=name):
                        inputs, outputs = zip(*records)
                        abs_inputs = torch.cat(inputs)
                        torch.testing.assert_close(actual[name]["in_ch"], abs_inputs.amax(dim=0))
                        torch.testing.assert_close(actual[name]["out"], torch.stack(outputs).max())
                        if name.endswith(("q_proj", "fc1")):
                            expected = (abs_inputs >= 6).float().mean(dim=0)
                            torch.testing.assert_close(actual[name]["tok_ch"], expected)
