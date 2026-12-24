"""tools/test_glm_loop_oracle.py - ref/glm_loop.py against Transformers' logits on tiny random glm_loop models.

Transformers is only run, as a second implementation to compare outputs with; skipped where it (or a version with
glm_loop) is not installed.  Each reading the architecture diagram leaves open is a LoopOptions value: the default
must match, and every other one must miss.

    python -m unittest tools.test_glm_loop_oracle
"""
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ref"))

from glm_loop import GlmLoop, LoopOptions  # noqa: E402

try:
    import torch
    from safetensors.numpy import load_file
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers import CONFIG_MAPPING
    READY = "glm_loop_text" in CONFIG_MAPPING
except ImportError:
    READY = False

# (indexer top-k, second-pass window, tokens): no selection, selection, window longer than the text, both binding
CASES = ((64, 4, 3), (64, 4, 24), (6, 4, 24), (6, 128, 24), (6, 4, 60), (3, 9, 60))
MISREADINGS = (LoopOptions(gate_norm="output"), LoopOptions(gate_norm="none"), LoopOptions(window="exclusive"),
               LoopOptions(prefix="outside"))


def tiny_config(top_k: int, window: int):
    # 32 indexer heads, as in the model: with a few heads many scores are exactly 0 and ties decide the selection
    types = ["full", "full", "full", "shared"] + ["full", "shared", "shared", "shared"] * 2
    return AutoConfig.for_model(
        "glm_loop_text", vocab_size=97, hidden_size=48, intermediate_size=64, moe_intermediate_size=24,
        num_hidden_layers=12, num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1, n_routed_experts=8,
        num_experts_per_tok=2, routed_scaling_factor=2.5, kv_lora_rank=16, q_lora_rank=24, qk_rope_head_dim=8,
        qk_nope_head_dim=12, qk_head_dim=20, v_head_dim=16, first_k_dense_replace=2, norm_topk_prob=True,
        max_position_embeddings=4096, rms_norm_eps=1e-5, index_topk=top_k, index_head_dim=16, index_n_heads=32,
        rope_interleave=True, indexer_rope_interleave=True, indexer_types=types,
        layer_types=["indexed_attention"] * 12, mlp_layer_types=["dense"] * 2 + ["sparse"] * 10,
        loop_prelude_layers=4, loop_layers=4, loop_coda_layers=4, loop_cycles=2, loop_swa_window=window,
        num_nextn_predict_layers=0, tie_word_embeddings=False, pad_token_id=0, eos_token_id=1,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0,
                         "mrope_section": [1, 1, 2]})


def published_names(state: dict) -> dict:
    """Transformers' saved names -> the names of the published checkpoint."""
    ren = (("model.loop_damp_gates.", "loop_region_gate_1_"),
           ("self_attn.indexers_proj", "self_attn.indexer.weights_proj"))
    out = {}
    for k, v in state.items():
        for a, b in ren:
            k = k.replace(a, b)
        out[k] = v
    return out


def make(top_k: int, window: int, tokens: int):
    cfg = tiny_config(top_k, window)
    torch.manual_seed(1)
    m = AutoModelForCausalLM.from_config(cfg, experts_implementation="eager").double().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() > 1:
                p.normal_(0, p.shape[-1] ** -0.5)
        for name, p in m.named_parameters():
            if "loop_damp_gates" in name:
                p.normal_(0, 0.3)
            elif name == "model.norm.weight":
                p.uniform_(0.5, 1.5)
        ids = torch.randint(2, 97, (1, tokens))
        logits = m(input_ids=ids, use_cache=False).logits[0].numpy().T
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        state = {}
        for f in pathlib.Path(d).glob("*.safetensors"):
            state.update(load_file(f))
    return cfg, published_names(state), ids[0].numpy(), logits


def rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@unittest.skipUnless(READY, "Transformers with glm_loop is not installed")
class GlmLoopOracle(unittest.TestCase):
    def test_matches_transformers(self):
        for case in CASES:
            with self.subTest(case=case):
                cfg, state, ids, want = make(*case)
                self.assertLess(rel(GlmLoop(cfg.to_dict(), state).forward(ids), want), 5e-6)

    def test_misreadings_miss(self):
        cfg, state, ids, want = make(6, 4, 24)
        for o in MISREADINGS:
            with self.subTest(o=o):
                self.assertGreater(rel(GlmLoop(cfg.to_dict(), state, loop=o).forward(ids), want), 1e-2)


if __name__ == "__main__":
    unittest.main()
