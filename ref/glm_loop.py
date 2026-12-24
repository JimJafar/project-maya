"""ref/glm_loop.py - the glm-loop (GLM-5.4 744B, Loop Transformer) reference forward pass, numpy float64.

GLM-5.4 is GLM-5.3's decoder block (ref/glm_dsa.py) under a different layer schedule.  Sources: the model's
config.json, its tensor names and shapes, and the architecture diagram in the model card (GLM-5 repository,
resources/model_54.png).  Per token, with P prelude, L loop and C coda layers (26 / 28 / 24):

  x0 = prelude(embed)                               layers [0, P)
  h1 = loop layers on x0, as in GLM-5.3             layers [P, P + L); each keeps its KV latent and selection
  x1 = x0 + b1 (h1 - x0)                            b1 = sigmoid(W_gate1 norm(x0) + bias1), one scalar per token
  h2 = the same loop layers on x1, no indexer       two-bank attention, below
  x2 = x1 + b2 (h2 - x1)                            b2 = sigmoid(W_gate2 norm(x1) + bias2)
  logits = head(coda(x2))                           layers [P + L, P + L + C)

Two-bank attention (pass 2, layer il): one softmax over
  bank 1  pass 1's KV latents of the same layer, at the cells pass 1 selected (the "prefix")
  bank 2  pass 2's own KV latents, in a sliding window of `loop_swa_window` positions
The value read is the sum over both banks.

`LoopOptions` names the readings the diagram leaves open, so that each can be checked against a second
implementation's logits (tools/test_glm_loop_oracle.py).

Weights come from a Hugging Face state dict (name -> array), so a tiny random model can be compared directly, or
from a glm-loop GGUF (GlmLoop.from_gguf), which the engine's tests use:

    python ref/glm_loop.py MODEL.gguf --tokens 1,2,3 --logits-out F.f32       (float32, one row per token)
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from glm_dsa_load import GgufAny  # noqa: E402
from glm_dsa import F64, GlmDsa, GlmDsaConfig, Options, join_heads, rms_norm, sigmoid, split_heads  # noqa: E402

_NAMES = {
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
    "attn_q_a": "self_attn.q_a_proj", "attn_q_a_norm": "self_attn.q_a_layernorm", "attn_q_b": "self_attn.q_b_proj",
    "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa", "attn_kv_a_norm": "self_attn.kv_a_layernorm",
    "attn_output": "self_attn.o_proj",
    "indexer.attn_q_b": "self_attn.indexer.wq_b", "indexer.attn_k": "self_attn.indexer.wk",
    "indexer.k_norm": "self_attn.indexer.k_norm", "indexer.proj": "self_attn.indexer.weights_proj",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate_shexp": "mlp.shared_experts.gate_proj", "ffn_up_shexp": "mlp.shared_experts.up_proj",
    "ffn_down_shexp": "mlp.shared_experts.down_proj",
}


@dataclasses.dataclass(frozen=True)
class LoopOptions:
    gate_norm: str = "plain"          # "plain": RMS norm without a weight; "output": the final norm's weight; "none"
    window: str = "inclusive"         # "inclusive": W cells ending at t; "exclusive": W cells before t, plus t
    prefix: str = "all"               # "all": every selected cell; "outside": only those older than the window


def config_from_hf(t: dict) -> GlmDsaConfig:
    """GLM-5.3's geometry record from a glm_loop text config."""
    n, a = t["num_hidden_layers"], "glm-dsa."
    kv = {
        "block_count": n, "embedding_length": t["hidden_size"], "context_length": t["max_position_embeddings"],
        "attention.head_count": t["num_attention_heads"], "attention.head_count_kv": 1,
        "attention.q_lora_rank": t["q_lora_rank"], "attention.kv_lora_rank": t["kv_lora_rank"],
        "rope.dimension_count": t["qk_rope_head_dim"],
        "attention.key_length_mla": t["qk_nope_head_dim"] + t["qk_rope_head_dim"],
        "attention.value_length_mla": t["v_head_dim"], "rope.freq_base": t["rope_parameters"]["rope_theta"],
        "attention.layer_norm_rms_epsilon": t["rms_norm_eps"], "vocab_size": t["vocab_size"],
        "expert_count": t["n_routed_experts"], "expert_used_count": t["num_experts_per_tok"],
        "expert_feed_forward_length": t["moe_intermediate_size"], "feed_forward_length": t["intermediate_size"],
        "expert_shared_count": t["n_shared_experts"], "leading_dense_block_count": t["first_k_dense_replace"],
        "expert_weights_scale": t["routed_scaling_factor"], "expert_weights_norm": t["norm_topk_prob"],
        "attention.indexer.head_count": t["index_n_heads"], "attention.indexer.key_length": t["index_head_dim"],
        "attention.indexer.top_k": t["index_topk"],
        "attention.indexer.types": [x == "full" for x in t["indexer_types"]],
    }
    return GlmDsaConfig({"general.architecture": "glm-dsa", **{a + k: v for k, v in kv.items()}})


class GlmLoop(GlmDsa):
    def __init__(self, text_config: dict, state: dict, opts: Options | None = None, loop: LoopOptions | None = None):
        t = text_config
        if t["loop_prelude_layers"] + t["loop_layers"] + t["loop_coda_layers"] != t["num_hidden_layers"]:
            raise ValueError("prelude + loop + coda layers != num_hidden_layers")
        self.g = None
        self._setup(config_from_hf(t), t["loop_prelude_layers"], t["loop_layers"], t["loop_cycles"],
                    t["loop_swa_window"], opts, loop)
        self.state = {}
        for k, v in state.items():
            for p in ("model.language_model.", "language_model.", "model."):
                if k.startswith(p):
                    k = k[len(p):]
                    break
            self.state[k] = np.asarray(v, dtype=F64)

    def _setup(self, cfg, start: int, n_loop: int, cycles: int, window: int, opts, loop) -> None:
        self.cfg, self.prelude, self.n_loop, self.swa = cfg, start, n_loop, window
        self.opts, self.loop = opts or Options(), loop or LoopOptions()
        if cycles != 2:
            raise NotImplementedError("only two loop cycles are described for glm-loop")
        if not cfg.is_full(start):
            raise ValueError("the first loop layer must own an indexer")
        self.cache_on, self._cache, self.dumps = True, {}, {}
        self.collect, self._had = False, None
        self._pass, self._bank = 0, {}

    @classmethod
    def from_gguf(cls, path, opts: Options | None = None, loop: LoopOptions | None = None) -> "GlmLoop":
        m = object.__new__(cls)
        m.g = GgufAny(path)
        md = m.g.metadata
        if md.get("general.architecture") != "glm-loop":
            raise ValueError(f"general.architecture is {md.get('general.architecture')!r}, expected 'glm-loop'")
        u = {k[len("glm-loop."):]: v for k, v in md.items() if k.startswith("glm-loop.")}
        cfg = GlmDsaConfig({**{k: v for k, v in md.items() if not k.startswith("glm-loop.")},
                            **{"glm-dsa." + k: v for k, v in u.items()}, "general.architecture": "glm-dsa"})
        m._setup(cfg, int(u["loop.start"]), int(u["loop.end"]) - int(u["loop.start"]), int(u["loop.count"]),
                 int(u["attention.sliding_window"]), opts, loop)
        return m

    def close(self) -> None:
        if self.g is not None:
            self.g.close()

    # ---- weights, under glm_dsa's names
    def W(self, name: str) -> np.ndarray:
        if self.g is not None:
            return super().W(name)
        return self.state[{"token_embd.weight": "embed_tokens.weight", "output_norm.weight": "norm.weight",
                           "output.weight": "lm_head.weight"}.get(name, name)]

    def L(self, il: int, base: str, suffix: str = "weight") -> np.ndarray:
        if self.g is not None:
            return super().L(il, base, suffix)
        c, p = self.cfg, f"layers.{il}."
        if base == "exp_probs_b":
            return self.state[p + "mlp.gate.e_score_correction_bias"]
        if base in ("attn_k_b", "attn_v_b"):
            w = self.state[p + "self_attn.kv_b_proj.weight"].reshape(c.n_head, c.qk_nope + c.v_mla, c.kv_lora)
            return w[:, : c.qk_nope].transpose(0, 2, 1) if base == "attn_k_b" else w[:, c.qk_nope:]
        return self.state[f"{p}{_NAMES[base]}.{suffix}"]

    def has(self, il: int, base: str, suffix: str = "weight") -> bool:
        if self.g is not None:
            return super().has(il, base, suffix)
        return f"layers.{il}.{_NAMES.get(base, base)}.{suffix}" in self.state

    def expert(self, il: int, base: str, e: int) -> np.ndarray:
        if self.g is not None:
            return super().expert(il, base, e)
        part = {"ffn_gate_exps": "gate_proj", "ffn_up_exps": "up_proj", "ffn_down_exps": "down_proj"}[base]
        return self.state[f"layers.{il}.mlp.experts.{e}.{part}.weight"]

    # ---- the loop
    def _bank_scores(self, h, qr, il, pos):
        """Absorbed queries, rope queries and this pass's KV latents of layer il."""
        c = self.cfg
        q = split_heads(self.L(il, "attn_q_b") @ qr, c.k_mla, c.n_head)
        kv = self.L(il, "attn_kv_a_mqa") @ h
        c_kv = rms_norm(kv[: c.kv_lora], self.L(il, "attn_kv_a_norm"), c.rms_eps)
        q_abs = np.einsum("hjn,nht->jht", self.L(il, "attn_k_b"), q[: c.qk_nope])
        return q_abs, self._rope(q[c.qk_nope:], pos), c_kv, self._rope(kv[c.kv_lora:], pos)

    def window_mask(self, T: int) -> np.ndarray:
        d = np.arange(T)[:, None] - np.arange(T)[None, :]
        return (d >= 0) & (d < self.swa + (self.loop.window == "exclusive"))

    def attention(self, h, qr, il, pos, sel):
        if self._pass == 0:
            return super().attention(h, qr, il, pos, sel)
        q_abs, q_pe, c_kv, k_pe = self._bank_scores(h, qr, il, pos)
        if self._pass == 1:
            self._bank[il] = (c_kv, k_pe, sel)
            return super().attention(h, qr, il, pos, sel)
        c = self.cfg
        c1, k1, sel1 = self._bank[il]
        near = self.window_mask(h.shape[1])
        old = sel1 & ~near if self.loop.prefix == "outside" else sel1
        keys, rope, mask = np.hstack([c1, c_kv]), np.hstack([k1, k_pe]), np.hstack([old, near])
        ctx = np.empty_like(q_abs)
        for hh in range(c.n_head):
            s = (q_abs[:, hh].T @ keys + q_pe[:, hh].T @ rope) / math.sqrt(c.k_mla)
            s[~mask] = -np.inf
            s -= s.max(axis=1, keepdims=True)
            p = np.exp(s)
            ctx[:, hh] = ((p / p.sum(axis=1, keepdims=True)) @ keys.T).T
        return self.L(il, "attn_output") @ join_heads(np.einsum("hvj,jht->vht", self.L(il, "attn_v_b"), ctx))

    def block(self, x, il, pos, prev_sel, dense=False):
        if self._pass != 2:
            return super().block(x, il, pos, prev_sel, dense)
        c = self.cfg
        h = rms_norm(x, self.L(il, "attn_norm"), c.rms_eps)
        qr = rms_norm(self.L(il, "attn_q_a") @ h, self.L(il, "attn_q_a_norm"), c.rms_eps)
        x = x + self.attention(h, qr, il, pos, None)
        h2 = rms_norm(x, self.L(il, "ffn_norm"), c.rms_eps)
        return x + (self.moe_ffn(h2, il) if c.is_moe(il) else self.dense_ffn(h2, il)), None

    def gate(self, cycle: int, x: np.ndarray) -> np.ndarray:
        """The damping factor of a cycle (1 or 2), one per token, from the state that enters it."""
        kind = self.loop.gate_norm
        if kind != "none":
            w = self.W("output_norm.weight") if kind == "output" else np.ones(x.shape[0])
            x = rms_norm(x, w, self.cfg.rms_eps)
        if self.g is not None:
            w, b = (self.W(f"loop_gate_{cycle - 1}.{s}") for s in ("weight", "bias"))
        else:
            w, b = (self.state[f"loop_region_gate_1_{cycle - 1}.{s}"] for s in ("weight", "bias"))
        return sigmoid(w.reshape(1, -1) @ x + b.reshape(1, 1))

    def forward(self, tokens, pos0: int = 0) -> np.ndarray:
        c, a = self.cfg, self.prelude
        b = a + self.n_loop
        self.dumps, self._bank = {}, {}
        x = self.embed(tokens)
        pos = self.positions(x.shape[1], pos0)
        x = self.run_layers(x, 0, a, pos)
        for cycle in (1, 2):
            self._pass, h, sel = cycle, x, None
            for il in range(a, b):
                h, sel = self.block(h, il, pos, sel)
            self._pass = 0
            x = x + self.gate(cycle, x) * (h - x)
        x = self.run_layers(x, b, c.n_layer, pos)
        self.h_nextn = rms_norm(x, self.W("output_norm.weight"), c.rms_eps)
        return self.W("output.weight") @ self.h_nextn


def main() -> int:
    ap = argparse.ArgumentParser(description="glm-loop reference logits")
    ap.add_argument("model")
    ap.add_argument("--tokens", required=True, help="comma-separated ids")
    ap.add_argument("--logits-out", required=True)
    a = ap.parse_args()
    m = GlmLoop.from_gguf(a.model)
    logits = m.forward([int(t) for t in a.tokens.split(",")])
    logits.T.astype("<f4").tofile(a.logits_out)
    m.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
