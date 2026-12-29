import json
import os
import random
import time
from collections.abc import Iterable, Iterator
from itertools import pairwise
from multiprocessing import Pool

import numpy as np
import regex as re
from tqdm import tqdm

from cs336_basics.train_bpe import find_chunk_boundaries, gpt2_bytes_to_unicode

GPT2_PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


class Tokenizer:
    """A simple Byte Pair Encoding (BPE) tokenizer."""

    # Clear the pre-token cache when it grows past this many entries
    MAX_CACHE_SIZE = 1 << 20
    # encode_iterable buffers at least this many characters before encoding
    STREAM_BUFFER_CHARS = 1 << 16

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        """Initializes the Tokenizer with vocabulary, merges, and special tokens.

        Args:
            vocab (dict[int, bytes]): vocabulary mapping token IDs to byte sequences
            merges (list[tuple[bytes, bytes]]): list of byte pair merges
            special_tokens (list[str] | None, optional): list of special tokens. Defaults to None.
        """
        self.vocab = dict(vocab)  # copy: don't modify the caller's dict
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.token2id = {v: k for k, v in self.vocab.items()}

        # Add special tokens to the vocabulary if missing
        next_id = max(self.vocab) + 1
        for token in self.special_tokens:
            b = token.encode("utf-8")
            if b not in self.token2id:
                self.vocab[next_id] = b
                self.token2id[b] = next_id
                next_id += 1
        self.vocab_size = len(self.vocab)

        # Longest first, so overlapping special tokens match the longest one
        if self.special_tokens:
            self.special_pat = re.compile(
                "(" + "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)) + ")"
            )
        else:
            self.special_pat = None

        # Integer-id representation of the merges:
        # (id_a, id_b) -> (rank, id of merged token)
        self.byte_ids = [self.token2id[bytes([b])] for b in range(256)]
        self.merge_map = {}
        for rank, (a, b) in enumerate(merges):
            merged = self.token2id.get(a + b)
            if merged is not None:
                self.merge_map[(self.token2id[a], self.token2id[b])] = (rank, merged)

        # Cache: pre-token string -> list of token ids
        self.cache: dict[str, list[int]] = {}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        """Creates a Tokenizer instance from vocabulary and merges files.

        Args:
            vocab_filepath (str): filepath to the vocabulary file
            merges_filepath (str): filepath to the merges file
            special_tokens (list[str] | None, optional): list of special tokens. Defaults to None.

        Returns:
            Tokenizer: an instance of the Tokenizer class
        """
        # Files are saved with GPT-2's byte-to-unicode mapping; invert it.
        u2b = {u: b for b, u in gpt2_bytes_to_unicode().items()}

        def to_bytes(s: str) -> bytes:
            return bytes(u2b[ch] for ch in s)

        with open(vocab_filepath, encoding="utf-8") as vf:
            saved_vocab = json.load(vf)
        # Convert string keys back to integers, and string values back to bytes
        saved_vocab = {int(k): to_bytes(v) for k, v in saved_vocab.items()}

        with open(merges_filepath, encoding="utf-8") as mf:
            saved_merges = json.load(mf)
        saved_merges = [(to_bytes(t1), to_bytes(t2)) for t1, t2 in saved_merges]

        return cls(
            saved_vocab,
            saved_merges,
            special_tokens,
        )

    def _apply_bpe_merges(self, pretoken: str) -> list[int]:
        """Apply BPE merges to one pre-token and return its token ids (cached).

        Args:
            pretoken (str): a pre-token produced by the regex pre-tokenizer

        Returns:
            list[int]: the token ids after applying BPE merges
        """
        cached = self.cache.get(pretoken)
        if cached is not None:
            return cached

        byte_ids = self.byte_ids
        merge_map = self.merge_map
        ids = [byte_ids[b] for b in pretoken.encode("utf-8")]

        while len(ids) > 1:
            # Find the adjacent pair with the lowest merge rank
            best = None
            for pair in pairwise(ids):
                entry = merge_map.get(pair)
                if entry is not None and (best is None or entry[0] < best[1][0]):
                    best = (pair, entry)
            if best is None:
                break

            # Merge every occurrence of that pair, left to right
            (a, b), (_, merged) = best
            new_ids = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    new_ids.append(merged)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        if len(self.cache) >= self.MAX_CACHE_SIZE:
            self.cache.clear()
        self.cache[pretoken] = ids
        return ids

    def _special_prefix_len(self, text: str) -> int:
        """Length of the longest suffix of text that is a proper prefix of a special
        token (it may become a special token once more text arrives)."""
        best = 0
        for token in self.special_tokens:
            for k in range(min(len(token) - 1, len(text)), best, -1):
                if text.endswith(token[:k]):
                    best = k
                    break
        return best

    def _encode_text(self, text: str, out: list[int], final: bool = True) -> str:
        """Encode text, appending token ids to out.

        If final is False, the trailing part whose tokenization could still change
        when more text is appended (the last pre-token, and any partial special
        token) is not encoded but returned, so that the caller can prepend it to
        the next piece of text.

        Args:
            text (str): text to encode
            out (list[int]): list to append token ids to
            final (bool): whether no more text follows

        Returns:
            str: the unencoded remainder ("" if final)
        """
        tail = ""
        if not final:
            hold = self._special_prefix_len(text)
            if hold:
                text, tail = text[:-hold], text[-hold:]

        # With a capturing group, split alternates [text, special, text, ...]
        parts = self.special_pat.split(text) if self.special_pat else [text]
        apply_bpe_merges = self._apply_bpe_merges
        last = len(parts) - 1
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                out.append(self.token2id[part.encode("utf-8")])
                continue
            if final or idx != last:
                for m in GPT2_PAT.finditer(part):
                    out.extend(apply_bpe_merges(m.group()))
            else:
                # A pre-token is final only if more text cannot change it: the
                # character after it must exist (greedy runs, \s+(?!\S)), and so
                # must 3 characters from its start (contractions 'll, 've, 're).
                # Hold back everything from the first non-final pre-token.
                n = len(part)
                for m in GPT2_PAT.finditer(part):
                    if m.end() >= n or m.start() + 3 > n:
                        tail = part[m.start() :] + tail
                        break
                    out.extend(apply_bpe_merges(m.group()))
        return tail

    def encode(self, text: str) -> list[int]:
        """Encodes a string into a list of token IDs using BPE.

        Args:
            text (str): input string to encode

        Returns:
            list[int]: list of token IDs
        """
        token_ids: list[int] = []
        self._encode_text(text, token_ids, final=True)
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Encodes an iterable of strings into a flat iterator of token IDs.

        The result equals encode("".join(iterable)), while only buffering a small
        amount of text at a time.

        Args:
            iterable (Iterable[str]): iterable of input strings to encode

        Returns:
            Iterator[int]: flat iterator of token IDs
        """
        pieces: list[str] = []
        size = 0
        for text in iterable:
            pieces.append(text)
            size += len(text)
            if size >= self.STREAM_BUFFER_CHARS:
                out: list[int] = []
                tail = self._encode_text("".join(pieces), out, final=False)
                yield from out
                pieces, size = [tail], len(tail)
        out = []
        self._encode_text("".join(pieces), out, final=True)
        yield from out

    def decode(self, ids: list[int]) -> str:
        """Decodes a list of token IDs back into a string.

        Malformed UTF-8 is replaced with U+FFFD.

        Args:
            ids (list[int]): list of token IDs to decode

        Returns:
            str: decoded string
        """
        vocab = self.vocab
        return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


def encode_and_return_compression_ratio(tokenizer: Tokenizer, sample: list[str]) -> float:
    """Encodes the input documents and returns the compression ratio.

    Args:
        tokenizer (Tokenizer): the tokenizer to use
        sample (list[str]): input documents to encode

    Returns:
        float: compression ratio (bytes / tokens)
    """
    original_length = sum(len(doc.encode("utf-8")) for doc in sample)
    encoded_length = sum(len(tokenizer.encode(doc)) for doc in sample)
    return original_length / encoded_length if encoded_length > 0 else 0.0


def sample_documents(filepath: str, special_token: str, n: int) -> list[str]:
    """Samples n documents from a text file.

    Args:
        filepath (str): the path to the text file
        special_token (str): the token that separates documents
        n (int): number of documents to sample

    Returns:
        list[str]: list of sampled documents
    """
    with open(filepath, encoding="utf-8") as f:
        content = f.read()
    documents = content.split(special_token)
    random.seed(42)
    return random.sample(documents, n)


def measure_throughput_bytes_per_sec(tokenizer: Tokenizer, filepath: str) -> tuple[int, float]:
    """Measure the throughput of Tokenizer in bytes per second.

    Args:
        tokenizer (Tokenizer): BPE tokenizer instance
        filepath (str): path to the text file to be tokenized

    Returns:
        int: total bytes processed
        float: bytes processed per second
    """
    total_bytes = os.path.getsize(filepath)

    def lines_with_progress(f, pbar):
        for line in f:
            pbar.update(len(line.encode("utf-8")))
            yield line

    t0 = time.perf_counter()
    with (
        open(filepath, encoding="utf-8") as f,
        tqdm(total=total_bytes, desc="Tokenizing", unit="B", unit_scale=True) as pbar,
    ):
        for _ in tokenizer.encode_iterable(lines_with_progress(f, pbar)):
            pass
    elapsed_time = time.perf_counter() - t0
    bytes_per_second = total_bytes / elapsed_time if elapsed_time > 0 else 0.0
    return total_bytes, bytes_per_second


# Per-worker tokenizer, built once by the Pool initializer
_WORKER_TOKENIZER: Tokenizer | None = None


def _init_worker(vocab, merges, special_tokens) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = Tokenizer(vocab, merges, special_tokens)


def _encode_chunk(args: tuple[str, int, int]) -> np.ndarray:
    """Encode the bytes [start, end) of a file (chunk starts at a special token)."""
    filepath, start, end = args
    with open(filepath, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    assert _WORKER_TOKENIZER is not None, "call _init_worker first"
    return np.array(_WORKER_TOKENIZER.encode(text), dtype=np.uint16)


def encode_file_stream(
    tokenizer: Tokenizer,
    filepath: str,
    output_filepath: str,
    num_processes: int | None = None,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> int:
    """Encode a text file into a .npy file of uint16 token IDs.

    The file is split at special tokens into chunks that are encoded in parallel;
    the token IDs are streamed to disk, so memory stays bounded.

    Args:
        tokenizer (Tokenizer): the tokenizer to use
        filepath (str): path to the text file to be encoded
        output_filepath (str): path of the output .npy file
        num_processes (int | None): number of worker processes. Defaults to os.cpu_count().
        chunk_bytes (int): target chunk size in bytes

    Returns:
        int: number of tokens written
    """
    assert tokenizer.vocab_size <= 2**16, "Token IDs do not fit in uint16"
    num_processes = num_processes or os.cpu_count() or 1
    file_size = os.path.getsize(filepath)
    raw_path = output_filepath + ".tmp.bin"

    with open(raw_path, "wb") as raw:
        args: list[tuple[str, int, int]] = []
        if tokenizer.special_tokens:
            num_chunks = max(1, -(-file_size // chunk_bytes))
            with open(filepath, "rb") as f:
                boundaries = find_chunk_boundaries(f, num_chunks, tokenizer.special_tokens[0].encode("utf-8"))
            args = [(filepath, s, e) for s, e in pairwise(boundaries)]
        if tokenizer.special_tokens and args:  # args is empty for an empty file
            with (
                Pool(
                    processes=min(num_processes, len(args)),
                    initializer=_init_worker,
                    initargs=(
                        tokenizer.vocab,
                        tokenizer.merges,
                        tokenizer.special_tokens,
                    ),
                ) as pool,
                tqdm(total=file_size, desc="Encoding", unit="B", unit_scale=True) as pbar,
            ):
                # imap keeps chunk order
                for (_, s, e), ids in zip(args, pool.imap(_encode_chunk, args)):
                    ids.tofile(raw)
                    pbar.update(e - s)
        elif not tokenizer.special_tokens:
            # No special token to split on: stream serially
            with open(filepath, encoding="utf-8") as f:
                buf = []
                for token_id in tokenizer.encode_iterable(f):
                    buf.append(token_id)
                    if len(buf) >= 1 << 20:
                        np.array(buf, dtype=np.uint16).tofile(raw)
                        buf.clear()
                np.array(buf, dtype=np.uint16).tofile(raw)

    # Convert the raw stream into a .npy file, block by block
    if os.path.getsize(raw_path) == 0:  # np.memmap can't map an empty file
        np.save(output_filepath, np.zeros(0, dtype=np.uint16))
        os.remove(raw_path)
        return 0
    raw_ids = np.memmap(raw_path, dtype=np.uint16, mode="r")
    num_tokens = len(raw_ids)
    out = np.lib.format.open_memmap(output_filepath, mode="w+", dtype=np.uint16, shape=(num_tokens,))
    block = 1 << 26
    for i in range(0, num_tokens, block):
        out[i : i + block] = raw_ids[i : i + block]
    out.flush()
    del out, raw_ids
    os.remove(raw_path)
    return num_tokens


def save_numpy_array(array: np.ndarray, output_filepath: str) -> None:
    """Save a NumPy array to a .npy file.

    Args:
        array (np.ndarray): the NumPy array to save
        output_filepath (str): path of the output .npy file
    """
    np.save(output_filepath, array)


if __name__ == "__main__":
    SPECIAL_TOKENS = ["<|endoftext|>"]
    TOKENIZER_DIR = "cs336_basics/trained_tokenizer"
    OUTPUT_DIR = "cs336_basics/encoded_token_ids"

    # Each dataset is encoded with the tokenizer trained on it.
    DATASETS = {
        "TinyStories": {
            "train": "data/TinyStoriesV2-GPT4-train.txt",
            "valid": "data/TinyStoriesV2-GPT4-valid.txt",
        },
        "OWT": {
            "train": "data/owt_train.txt",
            "valid": "data/owt_valid.txt",
        },
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0_all = time.perf_counter()
    for name, splits in DATASETS.items():
        bpe_tokenizer = Tokenizer.from_files(
            f"{TOKENIZER_DIR}/bpe_vocab_{name}.json",
            f"{TOKENIZER_DIR}/bpe_merges_{name}.json",
            SPECIAL_TOKENS,
        )
        print(f"=== {name} (vocab size {bpe_tokenizer.vocab_size}) ===")

        # Encode each split and save token IDs
        for split, input_path in splits.items():
            output_path = f"{OUTPUT_DIR}/{name}_{split}.npy"
            t0 = time.perf_counter()
            n_tokens = encode_file_stream(bpe_tokenizer, input_path, output_path)
            dt = time.perf_counter() - t0
            print(
                f"Encoded {input_path} -> {output_path}: {n_tokens} tokens "
                f"in {dt:.2f} s ({os.path.getsize(input_path) / dt / 1e6:.2f} MB/s)"
            )

        # Compression ratio on 10 sampled validation documents
        cohort = sample_documents(splits["valid"], SPECIAL_TOKENS[0], 10)
        compression_ratio = encode_and_return_compression_ratio(bpe_tokenizer, cohort)
        print(f"{name} compression ratio: {compression_ratio:.2f} bytes/token")

        # Single-process throughput on the validation file
        tot_bytes, bps = measure_throughput_bytes_per_sec(bpe_tokenizer, splits["valid"])
        print(f"{name} valid: processed {tot_bytes} bytes at {bps / 1e6:.2f} MB/s (single process)")

    print(f"All datasets done in {time.perf_counter() - t0_all:.2f} s.")
