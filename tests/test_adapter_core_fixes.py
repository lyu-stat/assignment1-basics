"""Tests for the data loading, SiLU, attention, adapter and encode_file_stream fixes."""

import io
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cs336_basics.tokenizer import Tokenizer, encode_file_stream
from cs336_basics.training_loop import data_loading
from cs336_basics.transformer import MultiHeadSelfAttention, PositionWiseFeedForward, silu

from .adapters import (
    run_load_checkpoint,
    run_multihead_self_attention,
    run_multihead_self_attention_with_rope,
    run_save_checkpoint,
    run_silu,
)

D_MODEL, NUM_HEADS = 16, 4


@pytest.mark.parametrize("length,context_length", [(10, 4), (6, 5), (9, 1)])
def test_data_loading_covers_every_valid_start(length: int, context_length: int) -> None:
    np.random.seed(0)
    x = np.arange(100, 100 + length, dtype=np.uint16)  # value identifies position
    inputs, targets = data_loading(x, 2000, context_length, torch.device("cpu"))
    starts = inputs[:, 0] - 100
    # every start 0..len-L-1, including the last one, and nothing outside
    assert set(starts.tolist()) == set(range(length - context_length))
    offsets = torch.arange(context_length)
    assert torch.equal(inputs, 100 + starts[:, None] + offsets)
    assert torch.equal(targets, inputs + 1)
    assert inputs.shape == targets.shape == (2000, context_length)
    assert inputs.dtype == targets.dtype == torch.long
    assert inputs.device.type == targets.device.type == "cpu"


def test_silu_matches_torch() -> None:
    torch.manual_seed(0)
    x = torch.cat([torch.randn(50) * 5, torch.tensor([0.0, -100.0, 100.0])])
    torch.testing.assert_close(silu(x), F.silu(x))
    torch.testing.assert_close(run_silu(x), F.silu(x))


def test_ffn_matches_manual_swiglu() -> None:
    torch.manual_seed(0)
    ffn = PositionWiseFeedForward(D_MODEL, 24)
    x = torch.randn(2, 5, D_MODEL)
    expected = (F.silu(x @ ffn.weight1.T) * (x @ ffn.weight3.T)) @ ffn.weight2.T
    torch.testing.assert_close(ffn(x), expected)


def _weights(seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {f"w_{n}.weight": torch.randn(D_MODEL, D_MODEL, generator=gen) * 0.25 for n in "qkvo"}


def _reference_causal_mhsa(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    batch, seq, _ = x.shape
    d_k = D_MODEL // NUM_HEADS
    q, k, v = (x @ w[f"w_{n}.weight"].T for n in "qkv")
    out = torch.zeros(batch, seq, D_MODEL)
    for b in range(batch):
        for h in range(NUM_HEADS):
            head = slice(h * d_k, (h + 1) * d_k)
            for t in range(seq):
                scores = k[b, : t + 1, head] @ q[b, t, head] / math.sqrt(d_k)
                out[b, t, head] = torch.softmax(scores, dim=0) @ v[b, : t + 1, head]
    return out @ w["w_o.weight"].T


def _mhsa(theta: float | None, w: dict[str, torch.Tensor], max_seq_len: int = 8) -> MultiHeadSelfAttention:
    module = MultiHeadSelfAttention(D_MODEL, NUM_HEADS, theta, max_seq_len)
    module.load_state_dict(dict(w))  # separate q/k/v keys, strict
    return module


@pytest.mark.parametrize("seq_len", [1, 6, 8])
def test_mhsa_without_rope_matches_reference(seq_len: int) -> None:
    torch.manual_seed(1)
    w = _weights()
    x = torch.randn(2, seq_len, D_MODEL)
    module = _mhsa(None, w)
    assert module.rope is None
    expected = _reference_causal_mhsa(x, w)
    torch.testing.assert_close(module(x), expected)
    adapter_out = run_multihead_self_attention(
        D_MODEL, NUM_HEADS, w["w_q.weight"], w["w_k.weight"], w["w_v.weight"], w["w_o.weight"], x
    )
    torch.testing.assert_close(adapter_out, expected)


def test_separate_qkv_keys_are_fused_in_q_k_v_order() -> None:
    w = _weights()
    module = _mhsa(None, w)
    expected = torch.cat([w["w_q.weight"], w["w_k.weight"], w["w_v.weight"]], dim=0)
    assert torch.equal(module.w_qkv.weight.detach(), expected)
    assert torch.equal(module.w_o.weight.detach(), w["w_o.weight"])


@pytest.mark.parametrize("theta", [None, 10000.0])
def test_mhsa_is_causal(theta: float | None) -> None:
    torch.manual_seed(2)
    module = _mhsa(theta, _weights())
    x = torch.randn(1, 6, D_MODEL)
    changed = x.clone()
    changed[:, 4:] = torch.randn(1, 2, D_MODEL)
    torch.testing.assert_close(module(x)[:, :4], module(changed)[:, :4])


def test_rope_only_applied_when_theta_given() -> None:
    torch.manual_seed(3)
    w = _weights()
    x = torch.randn(2, 6, D_MODEL)
    plain, rope = _mhsa(None, w), _mhsa(10000.0, w)
    assert rope.rope is not None
    plain_out, rope_out = plain(x), rope(x)
    # Position 0 only attends to itself, so rotation cannot matter there; later positions differ.
    torch.testing.assert_close(plain_out[:, 0], rope_out[:, 0])
    for t in range(1, 6):
        assert not torch.allclose(plain_out[:, t], rope_out[:, t])
    torch.testing.assert_close(plain(x[:, :1]), rope(x[:, :1]))


def test_rope_adapter_loads_separate_keys_and_rotates_q_and_k() -> None:
    torch.manual_seed(4)
    w = _weights()
    x = torch.randn(2, 6, D_MODEL)
    positions = torch.arange(6).expand(2, 6)
    out = run_multihead_self_attention_with_rope(
        D_MODEL, NUM_HEADS, 8, 10000.0, w["w_q.weight"], w["w_k.weight"], w["w_v.weight"], w["w_o.weight"], x, positions
    )

    d_k = D_MODEL // NUM_HEADS

    def rotate(t: torch.Tensor) -> torch.Tensor:
        t = t.view(2, 6, NUM_HEADS, d_k).transpose(1, 2)
        angles = torch.arange(6)[:, None] / (10000.0 ** (torch.arange(0, d_k, 2) / d_k))
        cos, sin = angles.cos(), angles.sin()
        even, odd = t[..., ::2], t[..., 1::2]
        return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)

    q, k = rotate(x @ w["w_q.weight"].T), rotate(x @ w["w_k.weight"].T)
    v = (x @ w["w_v.weight"].T).view(2, 6, NUM_HEADS, d_k).transpose(1, 2)
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = attn.transpose(1, 2).reshape(2, 6, D_MODEL) @ w["w_o.weight"].T
    torch.testing.assert_close(out, expected)


def test_checkpoint_adapters_round_trip() -> None:
    def make(seed: int) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model(torch.randn(5, 4)).sum().backward()
        optimizer.step()
        return model, optimizer

    model, optimizer = make(0)
    buffer = io.BytesIO()
    run_save_checkpoint(model, optimizer, 123, buffer)
    buffer.seek(0)
    new_model, new_optimizer = make(1)
    iteration = run_load_checkpoint(buffer, new_model, new_optimizer)

    assert type(iteration) is int and iteration == 123
    for name, value in model.state_dict().items():
        assert torch.equal(new_model.state_dict()[name], value)
    old, new = optimizer.state_dict(), new_optimizer.state_dict()
    assert old["param_groups"] == new["param_groups"]
    assert old["state"].keys() == new["state"].keys()
    for index, state in old["state"].items():
        for name, value in state.items():
            assert torch.equal(new["state"][index][name], value)


def _tokenizer(special_tokens: list[str] | None) -> Tokenizer:
    vocab = {i: bytes([i]) for i in range(256)}
    merges = [(b"t", b"h"), (b"th", b"e"), (b" ", b"the"), (b"a", b"t")]
    for a, b in merges:
        vocab[len(vocab)] = a + b
    return Tokenizer(vocab, merges, special_tokens)


@pytest.mark.parametrize("special_tokens", [["<|endoftext|>"], None], ids=["parallel", "serial"])
def test_encode_file_stream_empty_file(tmp_path, special_tokens: list[str] | None) -> None:
    source, out = tmp_path / "empty.txt", tmp_path / "empty.npy"
    source.write_bytes(b"")
    assert encode_file_stream(_tokenizer(special_tokens), str(source), str(out), num_processes=2) == 0
    ids = np.load(out)
    assert ids.dtype == np.uint16 and ids.shape == (0,)
    assert not (tmp_path / "empty.npy.tmp.bin").exists()


@pytest.mark.parametrize("special_tokens", [["<|endoftext|>"], None], ids=["parallel", "serial"])
def test_encode_file_stream_matches_encode(tmp_path, special_tokens: list[str] | None) -> None:
    text = "".join(f"the cat sat at the mat {i} é世\n<|endoftext|>" for i in range(40))
    source, out = tmp_path / "text.txt", tmp_path / "text.npy"
    source.write_bytes(text.encode("utf-8"))
    tokenizer = _tokenizer(special_tokens)
    count = encode_file_stream(tokenizer, str(source), str(out), num_processes=2, chunk_bytes=100)
    ids = np.load(out)
    expected = tokenizer.encode(text)
    assert ids.dtype == np.uint16
    assert ids.tolist() == expected
    assert count == len(expected)
    assert not (tmp_path / "text.npy.tmp.bin").exists()
