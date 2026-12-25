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
        mode = next(r for r in recs if "mode_criterion" in r)  # v3.2 puts a metadata record first
        self.assertEqual(mode["mode_criterion"], "entropy_last_logits")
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


# ---------------------------------------------------------------------------
# v3.2
# ---------------------------------------------------------------------------

import copy

import residual_analysis as ra


class RoundtripTokenizer:
    """Toy tokenizer: id 1 decodes to text that re-encodes to [1]; 2 splits; 3 vanishes."""

    table = {1: "a", 2: "bc", 3: ""}

    def decode(self, ids):
        return self.table.get(int(ids[0]), "w%d" % int(ids[0]))

    def encode(self, text, add_special_tokens=False):
        if text == "a":
            return [1]
        if text == "bc":
            return [7, 8]
        if text == "":
            return []
        return [int(text[1:])]

    def get_vocab(self):
        return {"a": 1, "bc": 2, "": 3}


def tiny_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2,
    ))


class TestAnalysisV32(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.model = tiny_llama().eval()
            cls.qwen = tiny_qwen2().eval()
        except ImportError:
            raise unittest.SkipTest("transformers not installed")
        cls.L = (0, 1, 2)

    def test_sink_attribution_sums_to_layer_output(self):
        for m in (self.model, self.qwen):
            recs = ra.attribute_sink_writers(m, torch.tensor([[1, 2, 3, 4]]), [0, 5, 9], layers=self.L)
            self.assertEqual([r["layer_idx0"] for r in recs], list(self.L))
            for r in recs:
                self.assertEqual(r["type"], "sink_attribution")
                self.assertTrue(r["measured"])
                for i, pd in enumerate(r["per_dim"]):
                    total = r["layer_input"][i]["signed_sum"] + pd["attention"]["signed_sum"] + pd["mlp"]["signed_sum"]
                    self.assertAlmostEqual(total, r["layer_output"][i]["signed_sum"], places=4)
                    self.assertIn(pd["larger_writer"], ("attention", "mlp", "tie"))
        with self.assertRaises(ValueError):
            ra.attribute_sink_writers(self.model, [[1]], [999], layers=(0,))

    def test_attention_sink(self):
        m = tiny_llama().eval()
        m.set_attn_implementation("eager")
        ids = torch.tensor([[1, 2, 3, 4]])
        recs = ra.measure_attention_sink(m, ids, 0)
        self.assertEqual(len(recs), 3)
        for r in recs:
            self.assertEqual(r["type"], "attention_sink")
            self.assertEqual(len(r["per_head"]), r["n_heads"])
            self.assertGreaterEqual(r["max_over_heads"], r["mean_over_heads"])
            self.assertTrue(0 <= r["mean_over_heads"] <= 1)
        # Last position: every query before it puts 0 mass there, so the mean is smaller than at position 0.
        last = ra.measure_attention_sink(m, ids, -1)
        self.assertEqual(last[0]["token_position"], 3)
        with self.assertRaises(ValueError):
            ra.measure_attention_sink(m, ids, 10)
        sdpa = tiny_llama().eval()
        sdpa.set_attn_implementation("sdpa")
        with self.assertRaises(RuntimeError):
            ra.measure_attention_sink(sdpa, ids, 0)

    def test_lm_head_norms(self):
        untied = tiny_llama(tie=False)
        r = ra.lm_head_row_norms(untied, [5])[0]
        self.assertEqual(r["type"], "lm_head_norm")
        self.assertFalse(r["embeddings_tied"])
        self.assertNotIn("identical_to_input_embedding", r)
        self.assertAlmostEqual(r["lm_head_l2"], float(untied.lm_head.weight[5].norm()), places=5)
        tied = tiny_llama(tie=True)
        r = ra.lm_head_row_norms(tied, [5])[0]
        self.assertTrue(r["embeddings_tied"])
        self.assertTrue(r["identical_to_input_embedding"])
        self.assertEqual(r["lm_head_l2"], r["input_embedding_l2"])
        scan = ra.scan_low_norm_lm_head(untied, quantile=0.05)
        l2 = [x["lm_head_l2"] for x in scan]
        self.assertEqual(l2, sorted(l2))
        self.assertEqual(scan[0]["rank_smallest"], 1)

    def test_tokenizer_roundtrip(self):
        recs = ra.tokenizer_roundtrip(RoundtripTokenizer(), [1, 2, 3])
        self.assertEqual([r["roundtrip"] for r in recs], ["exact", "other_ids", "empty"])
        self.assertEqual(recs[1]["reencoded_ids"], [7, 8])
        self.assertTrue(all(r["type"] == "tokenizer_roundtrip" and r["measured"] for r in recs))

    def test_metadata_and_build_includes_it(self):
        md = ra.fingerprint_metadata(self.model, RoundtripTokenizer(), revision="abc")
        self.assertEqual(md["type"], "metadata")
        self.assertEqual(md["revision"], "abc")
        self.assertEqual(md["dtype"], "float32")
        self.assertEqual(len(md["state_dict_sha256"]), 64)
        self.assertEqual(md["state_dict_sha256"], ra.fingerprint_metadata(self.model)["state_dict_sha256"])
        self.assertEqual(md["tokenizer_vocab_size"], 3)
        recs = rs.build_token_fingerprint(self.model, 5, layers_to_check=self.L)
        self.assertEqual(recs[0]["type"], "metadata")
        recs2 = rs.build_token_fingerprint(self.model, 5, layers_to_check=self.L, include_metadata=False)
        self.assertNotEqual(recs2[0].get("type"), "metadata")

    def test_compare_fingerprints(self):
        a = rs.build_token_fingerprint(self.model, 5, tokenizer=None, prefix_texts=None, layers_to_check=self.L)
        same = ra.compare_fingerprints(a, copy.deepcopy(a))
        self.assertEqual(same["n_changed"], 0)
        self.assertEqual(same["n_kept"], len(a))
        b = copy.deepcopy(a)
        sink = next(r for r in b if r.get("type") == "residual_sink")
        sink["primary_energy_frac"] = sink["primary_energy_frac"] + 0.1
        b = [r for r in b if r.get("type") != "hidden_signature"] + [{"type": "attention_sink", "layer_idx0": 0}]
        rep = ra.compare_fingerprints(a, b)
        self.assertEqual(rep["n_changed"], 1)
        self.assertIn("primary_energy_frac", rep["changed"][0]["deltas"])
        self.assertAlmostEqual(rep["changed"][0]["deltas"]["primary_energy_frac"]["delta"], 0.1, places=5)
        self.assertEqual([r["type"] for r in rep["only_in_a"]], ["hidden_signature"])
        self.assertEqual([r["type"] for r in rep["only_in_b"]], ["attention_sink"])
        with tempfile.TemporaryDirectory() as d:
            pa, pb = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            rs.save_fingerprint(a, str(pa))
            rs.save_fingerprint(b, str(pb))
            rep2 = ra.compare_fingerprints(str(pa), pb)
        self.assertEqual(rep2["n_changed"], 1)

    def test_compare_flags_different_models(self):
        a = [ra.fingerprint_metadata(self.model)]
        b = [ra.fingerprint_metadata(self.qwen)]
        rep = ra.compare_fingerprints(a, b)
        self.assertIn("different model weights (state_dict hash)", rep["metadata_flags"])

    def test_prefixed_sinks_are_distinguished(self):
        class Tok:
            def encode(self, text, add_special_tokens=False):
                return [3, 4] if text == "x y" else [6]

            def get_vocab(self):
                return {"x": 3}

        recs = rs.build_token_fingerprint(self.model, 5, tokenizer=Tok(), prefix_texts=["x y", "z"], layers_to_check=self.L)
        rep = ra.compare_fingerprints(recs, copy.deepcopy(recs))
        self.assertEqual(rep["n_changed"], 0)
        self.assertEqual(rep["n_kept"], len(recs))

    def test_compare_quantized(self):
        q = ra.fake_quantize_int8_per_row(self.model)
        self.assertFalse(torch.equal(q.get_input_embeddings().weight, self.model.get_input_embeddings().weight))
        rep = ra.compare_quantized(self.model, q, [5], layers_to_check=self.L)
        self.assertTrue(rep["quantized_comparison"])
        self.assertGreater(rep["n_changed"], 0)
        self.assertIn("different model weights (state_dict hash)", rep["metadata_flags"])
        qd = torch.ao.quantization.quantize_dynamic(copy.deepcopy(self.model), {torch.nn.Linear}, dtype=torch.qint8)
        rep = ra.compare_quantized(self.model, qd, [5], layers_to_check=self.L)
        self.assertGreater(rep["n_changed"], 0)
        # Same model on both sides: nothing changes.
        rep = ra.compare_quantized(self.model, self.model, [5], layers_to_check=self.L)
        self.assertEqual(rep["n_changed"], 0)
        # Callable side, e.g. a wrapper around a model loaded by another runtime.
        rep = ra.compare_quantized(self.model, lambda ids: ra.lm_head_row_norms(q, ids), [5], layers_to_check=self.L)
        self.assertGreater(rep["n_only_in_a"], 0)


if __name__ == "__main__":
    unittest.main()
