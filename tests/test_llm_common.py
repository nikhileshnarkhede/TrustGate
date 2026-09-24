import numpy as np
import pytest

from trustgate.tiers import llm_common as L


class CharTok:
    """Toy tokenizer: one token per character."""
    def __call__(self, s):
        return [ord(ch) for ch in s]


def test_option_ids():
    assert L.option_ids(3) == ["A", "B", "C"]
    assert L.option_ids(30)[0] == "01" and L.option_ids(30)[-1] == "30"
    assert L.prefix_free(L.option_ids(77)) and L.prefix_free(L.option_ids(26))


def test_trie_scoring_multi_token():
    tok, prompt, end = CharTok(), "Answer:", "$"
    ids = ["1", "2", "12"]
    assert not L.prefix_free(ids) and L.prefix_free(list("ABC"))
    conts, levels = L.answer_trie(tok(prompt), [tok(prompt + " " + i + end) for i in ids])
    assert sorted(levels) == [0, 1, 2, 3]     # root, " ", " 1", " 12"
    rng = np.random.default_rng(0)
    dist = {n: np.log(rng.dirichlet(np.ones(256))) for d in levels for n in levels[d]}
    s = L.score_from_trie(conts, dist)
    sp, one, two, dol = ord(" "), ord("1"), ord("2"), ord("$")
    exp_1 = dist[()][sp] + dist[(sp,)][one] + dist[(sp, one)][dol]
    exp_12 = dist[()][sp] + dist[(sp,)][one] + dist[(sp, one)][two] + dist[(sp, one, two)][dol]
    assert s[0] == pytest.approx(exp_1) and s[2] == pytest.approx(exp_12)


def test_trie_rejects_prefix_ambiguity():
    tok, prompt = CharTok(), "Answer:"
    with pytest.raises(ValueError):
        L.answer_trie(tok(prompt), [tok(prompt + " " + i) for i in ["1", "12"]])


def test_trie_rejects_merged_prompt():
    with pytest.raises(ValueError):
        L.answer_trie([1, 2, 3], [[1, 2, 9, 4]])


def test_parse_id_and_confidence():
    assert L.parse_id("B", list("ABCD")) == 1
    assert L.parse_id("Answer: C | 80", list("ABCD")) == 2
    assert L.parse_id("none", list("ABCD")) is None
    assert L.parse_id("12 | 70", L.option_ids(29)) == 11
    assert L.parse_id("7", L.option_ids(77)) == 6 and L.parse_id("07 | 60", L.option_ids(77)) == 6
    assert L.parse_id("99", L.option_ids(77)) is None
    assert L.parse_confidence("C | 85") == pytest.approx(0.85)
    assert L.parse_confidence("C") is None


def test_verbalized_keeps_choice_as_argmax():
    p = L.verbalized_probs(2, 0.05, 10)       # stated confidence below 1/k
    assert p.argmax() == 2 and p.sum() == pytest.approx(1.0)
    assert np.allclose(L.verbalized_probs(None, 0.9, 4), 0.25)


def test_self_consistency_votes_and_ties():
    p = L.sc_probs([1, 1, 3], 5)
    assert p.argmax() == 1 and p.sum() == pytest.approx(1.0)
    assert L.sc_probs([3, 0, 4], 5).argmax() == 3   # three-way tie -> first sampled
