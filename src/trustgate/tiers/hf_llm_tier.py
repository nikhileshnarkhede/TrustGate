"""Local open-weights LLM tier via Hugging Face transformers (default Qwen/Qwen3-8B, 4-bit NF4 on one GPU).

All prompt, trie and parsing logic lives in llm_common (unit-tested without torch); this file only runs
the model. Elicitation is chosen per experiment (scores | verbalized | self_consistency) and every method
returns log-probabilities over the K options, so the same auditor evaluates it exactly like Laya.

scores runs one forward pass per trie level for each item (no padding, so numbers do not depend on
batch composition). Ids are prefix free (A..Z, or zero-padded 01..77); if a custom id set were not, each id
would be scored with the end-of-turn token appended. verbalized and self_consistency generate in left-padded batches.
"""
import platform
import time

import numpy as np

from . import llm_common as L


class HFLLMTier:
    def __init__(self, repo, elicitation="scores", quantization="4bit", device="cuda", sc_samples=3,
                 sc_temperature=1.0, gen_batch_size=16, max_new_tokens=16, seed=13):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if elicitation not in L.ASK:
            raise ValueError(f"elicitation must be one of {sorted(L.ASK)}, got {elicitation!r}")
        t0 = time.perf_counter()
        self.torch, self.tf_version = torch, transformers.__version__
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {}
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True)
        elif quantization == "fp16":
            kw["dtype"] = torch.float16
        else:
            raise ValueError(f"quantization must be '4bit' or 'fp16', got {quantization!r}")
        self.model = AutoModelForCausalLM.from_pretrained(repo, device_map=device, **kw).eval()
        self.device = self.model.device
        self.repo, self.mode, self.quantization = repo, elicitation, quantization
        self.sc_samples, self.sc_temperature = int(sc_samples), float(sc_temperature)
        self.gen_batch_size, self.max_new_tokens, self.seed = int(gen_batch_size), int(max_new_tokens), int(seed)
        self.load_seconds = time.perf_counter() - t0
        self.stats = {"items": 0, "unparsed_answers": 0, "missing_confidence": 0, "examples": []}
        print(f"[llm] {repo} ({quantization}) on {self.device} in {self.load_seconds:.1f}s | "
              f"elicitation={elicitation}", flush=True)

    # ------------------------------------------------------------ helpers
    def _render(self, msgs, prefill=""):
        try:
            s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return s + prefill

    def _encode(self, s):
        return list(self.tok(s, add_special_tokens=False)["input_ids"])

    def _next_logprobs(self, seqs, chunk=8):
        """Next-token log-probs after each sequence; at most `chunk` full prompts per forward pass (8 GB GPU)."""
        torch = self.torch
        rows = []
        with torch.inference_mode():
            for s in range(0, len(seqs), chunk):
                ids = torch.tensor(seqs[s:s + chunk], device=self.device)
                try:
                    out = self.model(input_ids=ids, logits_to_keep=1)
                except TypeError:
                    out = self.model(input_ids=ids)
                rows.append(torch.log_softmax(out.logits[:, -1, :].float(), dim=-1).cpu().numpy())
        return np.concatenate(rows)

    def _score_item(self, text, question, ids):
        prompt = self._render(L.messages(text, question, ids, "scores"), L.SCORE_PREFILL)
        p = self._encode(prompt)
        end = "" if L.prefix_free(ids) else self.tok.eos_token      # "1" must not absorb "10".."19"
        conts, levels = L.answer_trie(p, [self._encode(prompt + " " + i + end) for i in ids])
        dist = {}
        for nodes in levels.values():
            dist.update(zip(nodes, self._next_logprobs([p + list(n) for n in nodes])))
        return L.score_from_trie(conts, dist)

    def _generate(self, prompts, sample):
        torch = self.torch
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        kw = {"max_new_tokens": self.max_new_tokens, "pad_token_id": self.tok.pad_token_id}
        if sample:
            kw.update(do_sample=True, temperature=self.sc_temperature, top_p=1.0, top_k=0,
                      num_return_sequences=self.sc_samples)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            out = self.model.generate(**enc, **kw)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _note(self, text, answer):
        if len(self.stats["examples"]) < 20:
            self.stats["examples"].append({"text": text, "answer": answer})

    # ------------------------------------------------------------ tier interface
    def predict(self, texts, question, y=None):
        k = len(question["criteria"])
        ids = L.option_ids(k)
        self.torch.manual_seed(self.seed)
        rows, t0, n = [], time.perf_counter(), len(texts)
        if self.mode == "scores":
            for i, t in enumerate(texts):
                rows.append(self._score_item(t, question, ids))
                if (i + 1) % 200 == 0 or i + 1 == n:
                    print(f"  item {i + 1}/{n}", flush=True)
        else:
            for s in range(0, n, self.gen_batch_size):
                part = texts[s:s + self.gen_batch_size]
                prompts = [self._render(L.messages(t, question, ids, self.mode)) for t in part]
                outs = self._generate(prompts, sample=self.mode == "self_consistency")
                for j, t in enumerate(part):
                    if self.mode == "verbalized":
                        o = outs[j]
                        c, conf = L.parse_id(o, ids), L.parse_confidence(o)
                        self.stats["unparsed_answers"] += c is None
                        self.stats["missing_confidence"] += conf is None
                        p = L.verbalized_probs(c, conf, k)
                        self._note(t, o)
                    else:
                        samples = outs[j * self.sc_samples:(j + 1) * self.sc_samples]
                        choices = [L.parse_id(o, ids) for o in samples]
                        self.stats["unparsed_answers"] += sum(c is None for c in choices)
                        p = L.sc_probs(choices, k)
                        self._note(t, samples)
                    rows.append(np.log(p))
                done = min(s + self.gen_batch_size, n)
                if done % 200 < self.gen_batch_size or done == n:
                    print(f"  item {done}/{n}", flush=True)
        self.stats["items"] += n
        return {"logits": np.asarray(rows, dtype=np.float32), "act_prob": None,
                "seconds": time.perf_counter() - t0}

    def shipped_temperature(self, k):
        return 1.0

    def option_tokens(self, question):
        return {}

    def parity_check(self, texts, question, logits):
        return 0.0                                  # no second public API to compare against

    def latency_probe(self, texts, question, n=20) -> dict:
        texts = list(texts)[:n]
        if not texts:
            return {}
        ids = L.option_ids(len(question["criteria"]))

        def one(t):
            if self.mode == "scores":
                self._score_item(t, question, ids)
            else:
                self._generate([self._render(L.messages(t, question, ids, self.mode))],
                               sample=self.mode == "self_consistency")
        one(texts[0])                               # warm-up
        ms = []
        for t in texts:
            t0 = time.perf_counter()
            one(t)
            ms.append((time.perf_counter() - t0) * 1000)
        return {"n": len(ms), "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}

    def describe(self) -> dict:
        torch = self.torch
        gpu = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None
        d = {"backend": "hf_llm", "repo": self.repo, "elicitation": self.mode, "quantization": self.quantization,
             "device": str(self.device), "gpu": gpu, "torch": torch.__version__, "transformers": self.tf_version,
             "python": platform.python_version(), "load_seconds": round(self.load_seconds, 2),
             "prompt_system": L.SYSTEM, "prompt_ask": L.ASK[self.mode]}
        if self.mode == "self_consistency":
            d.update(sc_samples=self.sc_samples, sc_temperature=self.sc_temperature)
        return d
