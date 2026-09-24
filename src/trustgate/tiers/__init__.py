"""Decision tiers. Every tier returns raw (pre-temperature) logits so the auditor controls calibration.

    tier.predict(texts, question, y=None) -> {"logits": float32 [N, K], "act_prob": [N] or None, "seconds": float}
"""


def build_tier(cfg: dict, n_labels: int):
    m = cfg["model"]
    if m["backend"] == "laya":
        from .laya_tier import LayaTier
        return LayaTier(m["repo"], subfolder=m.get("subfolder"), device=m.get("device"),
                        batch_size=m.get("batch_size", 64), precision=m.get("precision", "auto"),
                        head_max_len=m.get("head_max_len"), max_len=m.get("max_len"))
    if m["backend"] == "hf_llm":
        from .hf_llm_tier import HFLLMTier
        return HFLLMTier(m["repo"], elicitation=m.get("elicitation", "scores"),
                         quantization=m.get("quantization", "4bit"), device=m.get("device", "cuda"),
                         sc_samples=m.get("sc_samples", 3), sc_temperature=m.get("sc_temperature", 1.0),
                         gen_batch_size=m.get("gen_batch_size", 16), max_new_tokens=m.get("max_new_tokens", 16),
                         seed=cfg.get("seed", 13))
    if m["backend"] == "mock":
        from .mock_tier import MockTier
        return MockTier(n_labels, seed=cfg.get("seed", 13), accuracy=m.get("mock_accuracy", 0.85),
                        overconfidence=m.get("mock_overconfidence", 2.5))
    raise ValueError(f"unknown backend {m['backend']!r}")
