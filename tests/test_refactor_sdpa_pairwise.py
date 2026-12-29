"""Tests for the shared SDPA function, cross-entropy, and the itertools.pairwise refactor."""

import math
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cs336_basics import train_bpe as train_bpe_module
from cs336_basics.optimizer import compute_cross_entropy
from cs336_basics.tokenizer import Tokenizer, encode_file_stream
from cs336_basics.train_bpe import count_pretokens, train_bpe
from cs336_basics.transformer import (
    MultiHeadSelfAttention,
    scaled_dot_product_attention,
)

from .adapters import run_cross_entropy, run_scaled_dot_product_attention

END = "<|endoftext|>"


def _qkv(lead: tuple[int, ...], seq: int = 5, d_k: int = 4, d_v: int = 7) -> tuple:
    g = torch.Generator().manual_seed(0)
    return tuple(torch.randn(*lead, seq, d, generator=g) for d in (d_k, d_k, d_v))


def _reference_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = torch.where(mask, scores, torch.tensor(float("-inf")))
    return torch.softmax(scores, dim=-1) @ v


@pytest.mark.parametrize("lead", [(), (3,), (2, 3)])
@pytest.mark.parametrize("masked", [False, True])
def test_sdpa_matches_reference(lead: tuple[int, ...], masked: bool) -> None:
    q, k, v = _qkv(lead)
    mask = None
    if masked:
        g = torch.Generator().manual_seed(1)
        mask = torch.rand(*lead, 5, 5, generator=g) > 0.5
        mask |= torch.eye(5, dtype=torch.bool)  # every query attends to something
    out = scaled_dot_product_attention(q, k, v, mask)
    assert out.shape == (*lead, 5, 7)
    torch.testing.assert_close(out, _reference_sdpa(q, k, v, mask))
    torch.testing.assert_close(run_scaled_dot_product_attention(q, k, v, mask), out)


def test_sdpa_causal_mask_matches_torch_and_blocks_future() -> None:
    q, k, v = _qkv((2, 3))
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    out = scaled_dot_product_attention(q, k, v, mask)
    torch.testing.assert_close(
        out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    )
    torch.testing.assert_close(out[..., 0, :], v[..., 0, :])
    v2 = v.clone()
    v2[..., 3:, :] += 100.0
    out2 = scaled_dot_product_attention(q, k, v2, mask)
    torch.testing.assert_close(out2[..., :3, :], out[..., :3, :])


def test_sdpa_does_not_modify_inputs() -> None:
    q, k, v = _qkv((2,))
    copies = [t.clone() for t in (q, k, v)]
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    mask_copy = mask.clone()
    scaled_dot_product_attention(q, k, v, mask)
    for before, after in zip(copies, (q, k, v)):
        assert torch.equal(before, after)
    assert torch.equal(mask, mask_copy)


@pytest.mark.parametrize("masked", [False, True])
def test_mhsa_method_delegates_to_function(masked: bool) -> None:
    torch.manual_seed(0)
    mhsa = MultiHeadSelfAttention(d_model=8, num_heads=2, theta=10000.0, max_seq_len=8)
    q, k, v = _qkv((2, 2))
    mask = torch.ones(5, 5, dtype=torch.bool).tril() if masked else None
    assert torch.equal(
        mhsa._scaled_dot_product_attention(q, k, v, mask),
        scaled_dot_product_attention(q, k, v, mask),
    )


@pytest.mark.parametrize("scale", [1.0, 1e4])
def test_cross_entropy_matches_torch(scale: float) -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 11, generator=g) * scale
    targets = torch.randint(0, 11, (6,), generator=g)
    loss = compute_cross_entropy(logits, targets)
    assert loss.ndim == 0 and torch.isfinite(loss)
    torch.testing.assert_close(loss, F.cross_entropy(logits, targets))
    torch.testing.assert_close(run_cross_entropy(logits, targets), loss)


def test_cross_entropy_extreme_logits_and_gradient() -> None:
    logits = torch.tensor([[1e4, -1e4, 0.0], [-1e4, 1e4, 0.0]], requires_grad=True)
    targets = torch.tensor([0, 0])  # one right, one maximally wrong
    loss = compute_cross_entropy(logits, targets)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    torch.testing.assert_close(loss.detach(), torch.tensor(1e4))


def _naive_bpe(text_words: Counter, n_merges: int) -> list[tuple[bytes, bytes]]:
    words = {tuple(bytes([b]) for b in w): c for w, c in text_words.items()}
    merges = []
    for _ in range(n_merges):
        counts: Counter = Counter()
        for word, c in words.items():
            for i in range(len(word) - 1):
                counts[(word[i], word[i + 1])] += c
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], p))
        merges.append(best)
        new_words = {}
        for word, c in words.items():
            out: list[bytes] = []
            i = 0
            while i < len(word):
                if word[i : i + 2] == best:
                    out.append(best[0] + best[1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            new_words[tuple(out)] = c
        words = new_words
    return merges


def test_train_bpe_hand_computed(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("aaaa", encoding="utf-8")
    vocab, merges = train_bpe(str(path), 259, [END])
    assert merges == [(b"a", b"a"), (b"aa", b"aa")]
    assert vocab[256] == END.encode()
    assert vocab[257] == b"aa" and vocab[258] == b"aaaa"


@pytest.mark.parametrize("text", ["", "a"])
def test_train_bpe_no_pairs(tmp_path: Path, text: str) -> None:
    path = tmp_path / "a.txt"
    path.write_text(text, encoding="utf-8")
    vocab, merges = train_bpe(str(path), 300, [END])
    assert merges == [] and len(vocab) == 257


def test_train_bpe_matches_naive_reference(tmp_path: Path) -> None:
    text = "low low low lower lowest newer newer wider new a I"
    path = tmp_path / "a.txt"
    path.write_text(text, encoding="utf-8")
    words = Counter(
        m.group().encode() for m in train_bpe_module.GPT2_PAT.finditer(text)
    )
    _, merges = train_bpe(str(path), 257 + 15, [END])
    assert len(merges) == 15
    assert merges == _naive_bpe(words, 15)


def test_count_pretokens_multi_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Several chunks exercise pairwise(boundaries): no byte lost or counted twice."""
    path = tmp_path / "a.txt"
    path.write_text(f"hello world{END}" * 40, encoding="utf-8")
    monkeypatch.setattr(train_bpe_module, "CHUNK_BYTES", 100)
    counts = count_pretokens(str(path), [END], num_processes=2)
    assert counts == Counter({b"hello": 40, b" world": 40})


def _tokenizer(tmp_path: Path) -> Tokenizer:
    path = tmp_path / "train.txt"
    path.write_text("the cat sat on the mat. the hat! " * 5, encoding="utf-8")
    vocab, merges = train_bpe(str(path), 280, [END])
    return Tokenizer(vocab, merges, [END])


@pytest.mark.parametrize(
    "text", ["", "a", "th", "the", "the cat", "héllo 🙂\n\n  x", f"the{END}{END}mat"]
)
def test_tokenizer_round_trip(tmp_path: Path, text: str) -> None:
    tok = _tokenizer(tmp_path)
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert list(tok.encode_iterable(iter(text))) == ids
    if len(text) <= 1:
        assert len(ids) == len(text)


def test_tokenizer_applies_merges_in_rank_order() -> None:
    vocab = {i: bytes([i]) for i in range(256)}
    vocab.update({256: b"bc", 257: b"ab", 258: b"abc"})
    merges = [(b"b", b"c"), (b"a", b"b"), (b"a", b"bc")]
    tok = Tokenizer(vocab, merges)
    assert tok.encode("abc") == [258]
    assert tok.encode("ab") == [257]
    assert tok.encode("abab") == [257, 257]


def test_encode_file_stream_chunks(tmp_path: Path) -> None:
    tok = _tokenizer(tmp_path)
    text = f"the cat sat.{END}the mat!{END}" * 10
    src, dst = tmp_path / "in.txt", tmp_path / "out.npy"
    src.write_text(text, encoding="utf-8")
    n = encode_file_stream(tok, str(src), str(dst), num_processes=2, chunk_bytes=50)
    ids = np.load(dst)
    assert n == len(ids)
    assert ids.tolist() == tok.encode(text)


@pytest.mark.parametrize("seq", [[], [1], [1, 2], [1, 1, 1], list(range(10))])
def test_pairwise_equals_sliced_zip(seq: list[int]) -> None:
    assert list(pairwise(seq)) == list(zip(seq, seq[1:]))  # noqa: RUF007
    assert list(pairwise(seq)) == list(zip(seq[:-1], seq[1:]))  # noqa: RUF007
