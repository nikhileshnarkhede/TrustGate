"""Laya tier: exact raw logits, not the rounded probabilities of the public API.

`Agent.predict_batch` rounds probabilities to 4 decimals and applies the checkpoint's temperature.
Both break NLL and temperature fitting, so we call the same internal steps predict_batch uses
(_check_question, _to_internal, _encode_state, collate_items, _forward) and keep the logits.
These are private, so laya is pinned to 0.3.10 and a parity check against the public API runs
on every prediction job.

Inference runs under torch.inference_mode(): _forward itself does not disable autograd (the public
predict_batch does), and without it activations are kept for backprop and an 8 GB GPU runs out.
Laya silently moves the model to CPU on out-of-memory; that would mix fp16 GPU and fp32 CPU outputs
across splits, so a device change mid-run is treated as an error.

precision="fp32" runs the model in float32. Under bf16/fp16 autocast the logits depend on how much
padding a batch carries (reductions are reordered), which moves probabilities by ~1e-2. Research runs
should use fp32 so every number is independent of batch composition.

head_max_len / max_len override Laya's token budgets (defaults 192 / 512). Options share the
head_max_len budget; when they overflow it, every option is cut to (head_max_len - 16) // K tokens.
option_tokens() records what the model actually saw.
"""
import platform
import time

import numpy as np

PINNED = "0.3.10"


class LayaTier:
    def __init__(self, repo, subfolder=None, device=None, batch_size=64, precision="auto",
                 head_max_len=None, max_len=None):
        import laya
        import torch

        if laya.__version__ != PINNED:
            raise RuntimeError(f"laya {laya.__version__} installed; TrustGate is pinned to {PINNED} "
                               f"(it reads raw logits through private methods). pip install laya=={PINNED}")
        t0 = time.perf_counter()
        self.agent = laya.load(repo, device=device, subfolder=subfolder)
        if precision == "fp32":
            self.agent.model.float()
            self.agent.dtype = torch.float32     # autocast is then a no-op; Laya reads agent.dtype per call
        elif precision != "auto":
            raise ValueError(f"precision must be 'auto' or 'fp32', got {precision!r}")
        if head_max_len:
            self.agent.cfg["head_max_len"] = int(head_max_len)
        if max_len:
            self.agent.cfg["max_len"] = int(max_len)
        self.load_seconds = time.perf_counter() - t0
        self.repo, self.subfolder, self.batch_size, self.precision = repo, subfolder, batch_size, precision
        self.version = laya.__version__
        self.device0 = str(self.agent.device)
        print(f"[laya] loaded on {self.device0} ({self.agent.dtype}) in {self.load_seconds:.1f}s | "
              f"head_max_len={self.agent.cfg.get('head_max_len')} max_len={self.agent.cfg.get('max_len')}",
              flush=True)

    def _internal(self, question):
        qid = "q"
        self.agent._check_question(qid, question)
        return [qid], {qid: self.agent._to_internal(question)}

    def _check_device(self):
        if str(self.agent.device) != self.device0:
            raise RuntimeError(
                f"Laya moved from {self.device0} to {self.agent.device} mid-run (GPU out of memory). "
                f"Outputs would mix precisions. Free GPU memory (close Ollama or other GPU apps; check "
                f"nvidia-smi) or lower model.batch_size in the config, then rerun --stages predict.")

    def option_tokens(self, question) -> dict:
        """Token count per option before and after Laya's head-budget truncation, and the text kept."""
        from laya.common import render_options

        _, internal = self._internal(question)
        tok, hm = self.agent.tok, int(self.agent.cfg.get("head_max_len", 192))
        opts = render_options(internal["q"])
        ids = [tok(" " + o, add_special_tokens=False)["input_ids"][:48] for o in opts]
        need = [1 + len(i) for i in ids]                      # +1 for the [MASK] marker
        per = max(4, (hm - 16) // len(opts)) if hm - sum(need) < 16 else None
        kept = [i[:per - 1] if per else i for i in ids]
        return {"head_max_len": hm, "truncated": per is not None, "tokens_per_option_cap": per,
                "requested": need, "used": [1 + len(i) for i in kept],
                "seen_text": [tok.decode(i).strip() for i in kept]}

    def predict(self, texts, question, y=None):
        import torch
        from laya.common import collate_items

        ids, internal = self._internal(question)
        k = len(question["criteria"])
        logits, act = [], []
        n_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        t0 = time.perf_counter()
        with torch.inference_mode():
            for bi, s in enumerate(range(0, len(texts), self.batch_size)):
                part = texts[s:s + self.batch_size]
                items = [self.agent._encode_state(t, ids, internal) for t in part]
                batch = collate_items(items, self.agent.tok.pad_token_id)
                lg, ac = self.agent._forward(batch)      # one question per state -> one row per state
                self._check_device()
                logits.append(lg[:, :k])
                act.append(ac[:, 0])
                if (bi + 1) % 20 == 0 or bi + 1 == n_batches:
                    print(f"  batch {bi + 1}/{n_batches}", flush=True)
        seconds = time.perf_counter() - t0
        return {"logits": np.concatenate(logits).astype(np.float32),
                "act_prob": np.concatenate(act).astype(np.float32), "seconds": seconds}

    def shipped_temperature(self, k: int) -> float:
        """The temperature Laya itself would apply to a k-option choice question (after clamping)."""
        from laya.common import QTYPES, temp_bucket

        a = self.agent
        return float(a.temperature_by_options.get(temp_bucket(QTYPES["choice"], k), a.temperature[QTYPES["choice"]]))

    def parity_check(self, texts, question, logits) -> float:
        """Max |p_ours - p_public| on a few states. Public probabilities are rounded to 1e-4."""
        k = len(question["criteria"])
        t = self.shipped_temperature(k)
        z = logits / t
        ours = np.exp(z - z.max(1, keepdims=True))
        ours /= ours.sum(1, keepdims=True)
        public = self.agent.predict_batch(list(texts), {"q": question})
        keys = list(question["criteria"].keys())
        pub = np.array([[r["answers"]["q"]["probabilities"][kk] for kk in keys] for r in public])
        return float(np.abs(ours - pub).max())

    def latency_probe(self, texts, question, n=50) -> dict:
        """Single-state latency, the number a production router pays per ticket."""
        texts = list(texts)[:n]
        if not texts:
            return {}
        self.agent.predict(texts[0], {"q": question})              # warm-up
        ms = []
        for t in texts:
            t0 = time.perf_counter()
            self.agent.predict(t, {"q": question})
            ms.append((time.perf_counter() - t0) * 1000)
        self._check_device()
        return {"n": len(ms), "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}

    def describe(self) -> dict:
        import torch

        a = self.agent
        dev = str(a.device)
        gpu = torch.cuda.get_device_name(a.device) if a.device.type == "cuda" else None
        return {"backend": "laya", "laya_version": self.version, "repo": self.repo, "subfolder": self.subfolder,
                "device": dev, "gpu": gpu, "dtype": str(a.dtype), "precision": self.precision,
                "torch": torch.__version__, "python": platform.python_version(),
                "load_seconds": round(self.load_seconds, 2), "batch_size": self.batch_size,
                "head_max_len": a.cfg.get("head_max_len"), "max_len": a.cfg.get("max_len"),
                "temperature_raw": a.temperature_raw, "temperature_by_options_raw": a.temperature_by_options_raw}
