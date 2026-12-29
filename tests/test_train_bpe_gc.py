"""train_bpe disables the cyclic GC while training and restores it afterwards."""

import gc
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cs336_basics import train_bpe as train_bpe_module

SPECIAL_TOKENS = ["<|endoftext|>"]
VOCAB_SIZE = 270
CORPUS = "low low low lower lowest<|endoftext|>" "newer newest wider widest<|endoftext|>" "the theme there, then 123!\n"


@pytest.fixture(autouse=True)
def restore_gc() -> Iterator[None]:
    """Keep GC state changes from leaking into other tests, even on failure."""
    was_enabled = gc.isenabled()
    yield
    if was_enabled:
        gc.enable()
    else:
        gc.disable()


@pytest.fixture
def corpus_path(tmp_path: Path) -> str:
    path = tmp_path / "corpus.txt"
    path.write_text(CORPUS, encoding="utf-8")
    return str(path)


def set_gc(enabled: bool) -> None:
    if enabled:
        gc.enable()
    else:
        gc.disable()


@pytest.mark.parametrize("enabled", [True, False])
def test_gc_state_restored_after_success(corpus_path: str, enabled: bool) -> None:
    set_gc(enabled)
    vocab, merges = train_bpe_module.train_bpe(corpus_path, VOCAB_SIZE, SPECIAL_TOKENS)
    assert gc.isenabled() is enabled
    # Training really ran
    assert merges
    assert len(vocab) == 256 + len(SPECIAL_TOKENS) + len(merges)


@pytest.mark.parametrize("enabled", [True, False])
def test_gc_state_restored_when_input_missing(tmp_path: Path, enabled: bool) -> None:
    set_gc(enabled)
    with pytest.raises(FileNotFoundError):
        train_bpe_module.train_bpe(str(tmp_path / "missing.txt"), VOCAB_SIZE, SPECIAL_TOKENS)
    assert gc.isenabled() is enabled


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_gc_state_restored_when_training_raises(
    corpus_path: str,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    error: type[BaseException],
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise error("boom")

    monkeypatch.setattr(train_bpe_module, "count_pretokens", fail)
    set_gc(enabled)
    with pytest.raises(error, match="boom"):
        train_bpe_module.train_bpe(corpus_path, VOCAB_SIZE, SPECIAL_TOKENS)
    assert gc.isenabled() is enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_gc_disabled_during_training(corpus_path: str, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    real_count_pretokens = train_bpe_module.count_pretokens
    real_heappop = train_bpe_module.heappop
    seen_pretokenize: list[bool] = []
    seen_merge_loop: list[bool] = []

    def spy_count_pretokens(*args: Any, **kwargs: Any) -> Counter[bytes]:
        seen_pretokenize.append(gc.isenabled())
        return real_count_pretokens(*args, **kwargs)

    def spy_heappop(heap: list[Any]) -> Any:
        seen_merge_loop.append(gc.isenabled())
        return real_heappop(heap)

    monkeypatch.setattr(train_bpe_module, "count_pretokens", spy_count_pretokens)
    monkeypatch.setattr(train_bpe_module, "heappop", spy_heappop)
    set_gc(enabled)
    train_bpe_module.train_bpe(corpus_path, VOCAB_SIZE, SPECIAL_TOKENS)

    assert seen_pretokenize == [False]
    assert seen_merge_loop and not any(seen_merge_loop)
    assert gc.isenabled() is enabled


def test_output_same_as_with_gc_enabled(corpus_path: str) -> None:
    gc.enable()
    expected = train_bpe_module._train_bpe(corpus_path, VOCAB_SIZE, SPECIAL_TOKENS)
    actual = train_bpe_module.train_bpe(corpus_path, VOCAB_SIZE, SPECIAL_TOKENS)
    assert actual == expected
