"""Smoke tests for residual-fingerprint. No downloads: uses a toy model and a tiny random Llama built from config."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import residual_microbatch as rm
import residual_preserve as rp
import residual_scanner as rs

torch.manual_seed(0)


class Toy(nn.Module):
    def __init__(self, vocab=50, dim=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def get_input_embeddings(self):
        return self.emb


class FakeTokenizer:
    """Whitespace tokenizer stand-in: maps words to small ids."""

    def encode(self, text, add_special_tokens=False):
        return [10 + (abs(hash(w)) % 30) for w in text.split()]


def tiny_llama(tie=False):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tie,
    )
    return LlamaForCausalLM(cfg)


class TestPreserve(unittest.TestCase):
    def _train(self, model, ids, restore=True, lm=False):
        idx, snap, exclude = rp.apply_residual_preservation(model, ids, sink_dims=[3])
        opt = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
        w = model.get_input_embeddings().weight
        before = w.detach().clone()
        for _ in range(5):
            x = torch.randint(0, w.shape[0], (4, 6))
            loss = model(x, labels=x).loss if lm else model.get_input_embeddings()(x).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if restore:
                rp.restore_residual_rows(model, idx, snap)
        return idx, snap, exclude, (w.detach() - before).norm(dim=1)

    def test_freeze_and_restore(self):
        toy = Toy()
        idx, snap, exclude, drift = self._train(toy, [2, 7])
        self.assertTrue(torch.all(drift[idx] == 0))
        others = [i for i in range(50) if i not in (2, 7)]
        self.assertGreater(float(drift[others].min()), 0)
        self.assertEqual(exclude["sink_dims"], {3})
        self.assertTrue(rp.check_no_remediation(toy, idx, snap)["rows_ok"])

    def test_check_detects_drift_without_restore(self):
        toy = Toy()
        idx, snap, _, drift = self._train(toy, [2, 7], restore=False)
        self.assertGreater(float(drift[idx].max()), 0)
        with self.assertRaises(ValueError):
            rp.check_no_remediation(toy, idx, snap)

    def test_row_requires_grad_is_not_a_freeze(self):
        w = Toy().get_input_embeddings().weight
        with self.assertRaises(RuntimeError):
            w[2].requires_grad = False


class TestMicrobatch(unittest.TestCase):
    def test_residual_id_inserted_as_id(self):
        tok = FakeTokenizer()
        with tempfile.TemporaryDirectory() as d:
            rows = rm.generate_microbatch([127572], ["residual The"], n_samples=2,
                                          out_path=str(Path(d) / "mb.jsonl"), tokenizer=tok, suffix="x")
            for r in rows:
                ctx = tok.encode("residual The")
                self.assertEqual(r["input_ids"], ctx + [127572] + tok.encode("x"))
            sweep = rm.generate_survivability_sweep([127572], ["residual The value"], tok, n_samples=1,
                                                    out_path=str(Path(d) / "sw.jsonl"))
            for r in sweep:
                self.assertEqual(r["input_ids"][r["prefix_len"]], 127572)
            lines = (Path(d) / "mb.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)
            json.loads(lines[0])


class TestScanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.model = tiny_llama()
        except ImportError:
            raise unittest.SkipTest("transformers not installed")
        cls.L = (0, 1, 2)

    def test_low_norm_scan_sorted(self):
        out = rs.scan_low_norm_embeddings(self.model, quantile=0.05)
        l2 = [r["l2"] for r in out]
        self.assertEqual(l2, sorted(l2))
        self.assertTrue(all(r["measured"] for r in out))

    def test_sinks_measured(self):
        out = rs.scan_residual_sinks(self.model, torch.tensor([[5]]), layers_to_check=self.L)
        self.assertEqual([r["layer_idx0"] for r in out], list(self.L))
        for r in out:
            self.assertTrue(r["measured"])
            self.assertEqual(r["primary_dim"], r["dims"][0])
            self.assertLessEqual(sum(r["energy_frac"]), 1.0 + 1e-4)

    def test_bad_layers_raise_without_leaking_hooks(self):
        # transformers >= 5 keeps its own hidden-state capture hooks, so compare against the count before.
        before = [len(l._forward_hooks) for l in self.model.model.layers]
        for bad in ((0, 6), (-1,)):
            with self.assertRaises(ValueError):
                rs.scan_residual_sinks(self.model, torch.tensor([[5]]), layers_to_check=bad)
            with self.assertRaises(ValueError):
                rs.rescaling_fingerprint_at_layers(self.model, torch.tensor([[5]]), layers_to_check=bad)
        self.assertEqual([len(l._forward_hooks) for l in self.model.model.layers], before)

    def test_rescaling_keeps_direction_fractions(self):
        out = rs.rescaling_fingerprint_at_layers(self.model, torch.tensor([[5]]), layers_to_check=self.L)
        for r in out:
            self.assertEqual(r["primary_dim_before"], r["primary_dim_after"])
            self.assertAlmostEqual(r["primary_frac_before"], r["primary_frac_after"], places=4)

    def test_unknown_mode_criterion_raises(self):
        with self.assertRaises(ValueError):
            rs.classify_residual_mode(self.model, 5, mode_criterion="layer40_entropy")

    def test_build_fingerprint(self):
        # Warm up: probe_residual_signature asks for hidden states, and transformers >= 5 then
        # keeps one capture hook per layer. That is the library's hook, not a leak from this package.
        with torch.no_grad():
            self.model(torch.tensor([[5]]), output_hidden_states=True)
        before = [len(l._forward_hooks) for l in self.model.model.layers]
        recs = rs.build_token_fingerprint(self.model, 5, tokenizer=FakeTokenizer(),
                                          prefix_texts=["residual The"], layers_to_check=self.L)
        types = [r.get("type", "mode") for r in recs]
        for t in ("mode", "hidden_signature", "residual_sink", "rescaling_fingerprint", "prefix_survivability"):
            self.assertIn(t, types)
        self.assertEqual(recs[0]["mode_criterion"], "entropy_last_logits")
        self.assertEqual([len(l._forward_hooks) for l in self.model.model.layers], before)
        with tempfile.TemporaryDirectory() as d:
            rs.save_fingerprint(recs, str(Path(d) / "fp.jsonl"))
            self.assertEqual(len((Path(d) / "fp.jsonl").read_text().strip().splitlines()), len(recs))

    def test_tied_embeddings_stay_frozen(self):
        m = tiny_llama(tie=True)
        self.assertIs(m.lm_head.weight, m.get_input_embeddings().weight)
        idx, snap, _, drift = TestPreserve()._train(m, [5, 9], lm=True)
        self.assertTrue(torch.all(drift[idx] == 0))
        self.assertTrue(rp.check_no_remediation(m, idx, snap)["rows_ok"])


if __name__ == "__main__":
    unittest.main()
