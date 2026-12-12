import io
import unittest

import torch
from transformers import OPTConfig, OPTForCausalLM

from quant.opt import quantize


def tiny_opt(seed):
    config = OPTConfig(
        vocab_size=64,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        attn_implementation="eager",
        use_cache=False,
        eos_token_id=None,  # Exercise all eight steps even with random weights.
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return OPTForCausalLM(config).half().eval()


def greedy(model, ids):
    return model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids),
        max_new_tokens=8, do_sample=False, num_beams=1, use_cache=True,
    )


class DemoTests(unittest.TestCase):
    @torch.no_grad()
    def test_rtn_state_dict_preserves_weights_and_tokens(self):
        model = tiny_opt(seed=7)
        weight = model.model.decoder.layers[0].fc1.weight
        original = weight.clone()
        quantize(model, None, torch.device("cpu"), method="rtn", bits=4)
        self.assertFalse(torch.equal(weight, original))

        ids = torch.tensor([[2, 5, 13, 21]])
        expected = greedy(model, ids)
        restored = tiny_opt(seed=19)
        with io.BytesIO() as checkpoint:
            torch.save(model.state_dict(), checkpoint)
            checkpoint.seek(0)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            restored.load_state_dict(state, strict=True)

        torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
        self.assertTrue(torch.equal(greedy(restored, ids), expected))

    @torch.no_grad()
    def test_cached_greedy_matches_full_prefix_argmax(self):
        model = tiny_opt(seed=11)
        ids = torch.tensor([[2, 7, 11, 17, 23]])
        lengths = []

        def record_length(module, args):
            lengths.append(args[0].shape[1])

        with model.model.decoder.layers[0].register_forward_pre_hook(record_length):
            cached = greedy(model, ids)
        self.assertEqual(lengths, [ids.shape[1]] + [1] * 7)

        prefix = ids
        for _ in range(8):
            logits = model(prefix, use_cache=False).logits[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)
            prefix = torch.cat((prefix, next_id), dim=1)
        self.assertTrue(torch.equal(cached, prefix))
