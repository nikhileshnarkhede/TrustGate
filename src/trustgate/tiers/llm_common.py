"""Model-agnostic parts of the LLM tier (no torch): option ids, prompts, answer-token tries, parsing,
and the conversion of each elicitation method into a probability vector over the K options.

Three elicitation methods, each saved as its own experiment so the same auditor evaluates all of them:
  scores            exact P(option id | prompt) from the model's next-token distribution, renormalised over
                    the K ids (multi-token ids are scored through a token trie). The LLM analogue of Laya.
  verbalized        the model answers "<id> | <confidence 0-100>"; confidence goes on the chosen option and
                    the rest is spread uniformly.
  self_consistency  n sampled answers; probability = smoothed vote share.
"""
import re

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SYSTEM = "You are a precise classifier. Pick the single best option for the message."
ASK = {
    "scores": "Reply with the option identifier only.",
    "self_consistency": "Reply with the option identifier only.",
    "verbalized": ("Reply exactly in the form '<identifier> | <confidence>', where confidence is a number "
                   "from 0 to 100: your probability that the answer is correct."),
}
SCORE_PREFILL = "Answer:"          # scored continuations are " <id>"


def option_ids(k: int) -> list:
    """A..Z for up to 26 options, else zero-padded numbers (01..77): equal length, so prefix free and
    cheap to score (no end-of-answer token, at most 10 sequences per trie level)."""
    if k <= 26:
        return list(LETTERS[:k])
    w = len(str(k))
    return [str(i + 1).zfill(w) for i in range(k)]


def prefix_free(ids: list) -> bool:
    """True if no id is a proper prefix of another ("1" vs "12" is not prefix free). Scoring ids that are not
    prefix free needs an end-of-answer token after each id, or "1" absorbs the probability of "10".."19"."""
    return not any(a != b and b.startswith(a) for a in ids for b in ids)


def user_prompt(text: str, question: dict, ids: list, mode: str) -> str:
    lines = []
    for i, (name, desc) in zip(ids, question["criteria"].items()):
        lines.append(f"{i}. {name.replace('_', ' ')}" + (f": {desc}" if desc else ""))
    return (f"{question['instructions']}\n\nOptions:\n" + "\n".join(lines)
            + f'\n\nMessage: "{text}"\n\n{ASK[mode]}')


def messages(text: str, question: dict, ids: list, mode: str) -> list:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(text, question, ids, mode)}]


# ---------------------------------------------------------------- exact option scoring
def answer_trie(prompt_tokens: list, candidate_tokens: list):
    """candidate_tokens[i] = tokenisation of prompt + " <id_i>". Returns the continuation of each candidate and
    the internal trie nodes grouped by depth; every node needs one next-token distribution."""
    p = len(prompt_tokens)
    conts = []
    for full in candidate_tokens:
        if list(full[:p]) != list(prompt_tokens):
            raise ValueError("an option id merges with the prompt when tokenised; change SCORE_PREFILL")
        c = tuple(full[p:])
        if not c:
            raise ValueError("empty continuation for an option id")
        conts.append(c)
    if len(set(conts)) != len(conts):
        raise ValueError("two option ids tokenise identically")
    for a in conts:
        for b in conts:
            if a != b and b[:len(a)] == a:
                raise ValueError("one option id's tokens are a prefix of another's; append an end-of-answer token")
    levels = {}
    for n in {c[:i] for c in conts for i in range(len(c))}:
        levels.setdefault(len(n), []).append(n)
    return conts, {d: sorted(v) for d, v in sorted(levels.items())}


def score_from_trie(conts: list, dist: dict) -> np.ndarray:
    """Joint log-probability of each continuation; dist maps trie node -> next-token log-probs."""
    return np.array([sum(float(dist[c[:i]][c[i]]) for i in range(len(c))) for c in conts])


# ---------------------------------------------------------------- generated answers
def parse_id(s: str, ids: list):
    """Index of the first option id in a generated answer, or None."""
    s = (s or "").strip()
    if ids[0].isalpha():
        for m in re.finditer(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", s):
            if m.group(1) in ids:
                return ids.index(m.group(1))
        return None
    for m in re.finditer(r"(?<!\d)(\d{1,3})(?!\d)", s):         # "7" and "07" both mean option 07
        v = int(m.group(1))
        if 1 <= v <= len(ids):
            return v - 1
    return None


def parse_confidence(s: str):
    """Confidence after '|' as a fraction in [0, 1], or None."""
    m = re.search(r"\|\s*(\d{1,3}(?:\.\d+)?)", s or "")
    return None if m is None else min(float(m.group(1)), 100.0) / 100.0


def verbalized_probs(choice, conf, k: int) -> np.ndarray:
    """Chosen option gets the stated confidence (kept above 1/k so it stays the argmax); rest uniform.
    An unparseable answer gives the uniform distribution."""
    if choice is None:
        return np.full(k, 1.0 / k)
    c = float(np.clip(conf if conf is not None else 1.0 / k, 1.0 / k + 1e-6, 1.0 - 1e-4))
    p = np.full(k, (1.0 - c) / (k - 1))
    p[choice] = c
    return p


def sc_probs(choices: list, k: int, alpha: float = 0.05) -> np.ndarray:
    """Smoothed vote share of n sampled answers. Ties go to the answer sampled first."""
    valid = [c for c in choices if c is not None]
    if not valid:
        return np.full(k, 1.0 / k)
    counts = np.bincount(valid, minlength=k).astype(float)
    counts[valid[0]] += 1e-6
    return (counts + alpha) / (counts.sum() + alpha * k)
