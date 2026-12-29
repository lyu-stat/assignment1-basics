import argparse
import gc
import json
import math
import os
import time
from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from itertools import pairwise
from multiprocessing import Pool
from typing import BinaryIO

import regex as re
from tqdm import tqdm

# GPT-2 pre-tokenizer regex
GPT2_PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
# Target size of one pre-tokenization chunk. Small chunks keep per-worker memory
# bounded and balance load across workers.
CHUNK_BYTES = 16 * 1024 * 1024


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.

    Args:
        file (BinaryIO): Opened file object in binary mode
        desired_num_chunks (int): Desired number of chunks to split the file into
        split_special_token (bytes): Special token to use as a safe boundary

    Returns:
        list[int]: List of byte offsets representing chunk boundaries
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    # For each interior boundary guess (not the first or the last),
    # read ahead in 4KB blocks to find the nearest safe boundary.
    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def gpt2_bytes_to_unicode() -> dict[int, str]:
    """GPT-2's mapping of the 256 byte values to printable unicode characters.

    Only used to serialize the vocab/merges as readable text: printable bytes map to
    themselves, the other 68 (control chars, space, ...) map to chr(256 + n), so
    space becomes 'Ġ' and newline becomes 'Ċ'. Training itself works on raw bytes.

    Returns:
        dict[int, str]: mapping from byte value to a printable unicode character.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def pre_tokenize(
    file_path: str,
    start: int,
    end: int,
    special_tokens: list[str],
) -> Counter[bytes]:
    """Pre-tokenize a single chunk of text.

    The regex runs on the decoded text (not on byte-mapped text), so Unicode
    letters/punctuation are classified correctly.

    Args:
        file_path (str): path of the text file
        start (int): starting point of the chunk within the text
        end (int): end point of the chunk within the text
        special_tokens (list[str]): the list of special tokens to separate documents

    Returns:
        Counter[bytes]: counts of each pre-token, as UTF-8 bytes
    """
    with open(file_path, "rb") as file:
        file.seek(start)
        # Chunk boundaries sit on special tokens, so the chunk is valid UTF-8.
        text = file.read(end - start).decode("utf-8")

    # Split on special tokens so that no merging can occur across documents
    if special_tokens:
        special_pat = "|".join(re.escape(t) for t in sorted(special_tokens, key=len, reverse=True))
        segments = re.split(special_pat, text)
    else:
        segments = [text]

    # Count the frequency of pre-tokens (finditer: don't store all pre-tokens)
    counts: Counter[str] = Counter()
    for seg in segments:
        for pretoken in GPT2_PAT.finditer(seg):
            counts[pretoken.group()] += 1

    return Counter({pretoken.encode("utf-8"): c for pretoken, c in counts.items()})


def _pre_tokenize_star(args: tuple) -> Counter[bytes]:
    """Unpack arguments for Pool.imap_unordered."""
    return pre_tokenize(*args)


def count_pretokens(input_path: str, special_tokens: list[str], num_processes: int | None = None) -> Counter[bytes]:
    """Count pre-tokens of the whole file, in parallel over many small chunks.

    Args:
        input_path (str): path of the text file
        special_tokens (list[str]): special tokens; the first one is used as chunk boundary
        num_processes (int | None): number of worker processes. Defaults to os.cpu_count().

    Returns:
        Counter[bytes]: counts of each pre-token, as UTF-8 bytes
    """
    num_processes = num_processes or os.cpu_count() or 1
    file_size = os.path.getsize(input_path)

    # Many more chunks than processes: bounded memory per worker + load balancing.
    num_chunks = max(1, math.ceil(file_size / CHUNK_BYTES))
    if num_chunks > 1:
        num_chunks = max(num_chunks, 4 * num_processes)

    if special_tokens and num_chunks > 1:
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, num_chunks, special_tokens[0].encode("utf-8"))
    else:
        boundaries = [0, file_size]

    args = [(input_path, start, end, special_tokens) for start, end in pairwise(boundaries)]

    # Small files: skip the cost of starting worker processes
    if len(args) == 1:
        return _pre_tokenize_star(args[0])

    pretoken_counts: Counter[bytes] = Counter()
    with Pool(processes=min(num_processes, len(args))) as pool:
        for result in pool.imap_unordered(_pre_tokenize_star, args):
            pretoken_counts.update(result)
    return pretoken_counts


class _Desc:
    """Wrapper that reverses ordering, so the min-heap pops the lexicographically
    largest pair first among pairs with equal counts."""

    __slots__ = ("key",)

    def __init__(self, key: tuple[bytes, bytes]):
        self.key = key

    def __lt__(self, other: "_Desc") -> bool:
        return self.key > other.key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Desc) and self.key == other.key


def train_bpe(
    input_path: str, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a BPE tokenizer on the given text document.

    Args:
        input_path (str): path of the text file
        vocab_size (int): maximum size of the vocabulary
        special_tokens (list[str]): list of special tokens to separate documents

    Returns:
        dict[int, bytes]: the vocabulary mapping
        list[tuple[bytes, bytes]]]: list of merges performed
    """
    # The training loop holds tens of millions of live lists/sets/tuples and allocates
    # constantly, so Python's cyclic GC keeps re-scanning them: about 2/3 of the merge
    # time on OWT. Nothing here creates reference cycles, so turn GC off meanwhile.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _train_bpe(input_path, vocab_size, special_tokens)
    finally:
        if gc_was_enabled:
            gc.enable()


def _train_bpe(
    input_path: str, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """train_bpe without the GC handling; see train_bpe for arguments."""
    ## Pre-tokenize
    pretoken_counts = count_pretokens(input_path, special_tokens)

    ## Initialize vocabulary with single-byte tokens and special tokens.
    # Tokens are integer ids; a single byte b has id b.
    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    # Each distinct pre-token is a "word": a mutable list of token ids + its count.
    words = [list(pretoken) for pretoken in pretoken_counts]
    word_counts = list(pretoken_counts.values())

    # Initial pair counts and pair -> words index
    pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
    pair_to_words: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    for w, (word, count) in enumerate(zip(words, word_counts)):
        for pair in pairwise(word):
            pair_counts[pair] += count
            pair_to_words[pair].add(w)

    # Max-heap of (count, tie-break by bytes). Entries may be stale; they are
    # validated lazily when popped. The stored count is always an upper bound
    # of the real count, because we only push when a count increases.
    heap = [(-c, _Desc((vocab[a], vocab[b])), (a, b)) for (a, b), c in pair_counts.items()]
    heapify(heap)

    merges = []
    num_merges = vocab_size - len(vocab)
    for _ in tqdm(range(num_merges), desc="BPE_training"):
        ## Pop the best valid pair
        best = None
        while heap:
            neg_c, desc, pair = heappop(heap)
            c = pair_counts.get(pair, 0)
            if c == -neg_c:
                best = pair
                break
            if c > 0:  # stale (count went down): re-insert with the real count
                heappush(heap, (-c, desc, pair))
        if best is None:
            break

        a, b = best
        new_id = len(vocab)
        vocab[new_id] = vocab[a] + vocab[b]
        merges.append((vocab[a], vocab[b]))

        ## Merge the pair in every word that contains it; only the pairs
        ## adjacent to each merge position change.
        increased = set()
        for w in pair_to_words.pop(best):
            word = words[w]
            n = len(word)
            if n < 2:
                continue
            count = word_counts[w]
            new_word: list[int] = []
            i = 0
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    # Left neighbour (already-merged token if the previous one merged)
                    if new_word:
                        left = new_word[-1]
                        pair_counts[(left, a)] -= count
                        pair_counts[(left, new_id)] += count
                        increased.add((left, new_id))
                        pair_to_words[(left, new_id)].add(w)
                    # Right neighbour (not yet processed)
                    if i + 2 < n:
                        right = word[i + 2]
                        pair_counts[(b, right)] -= count
                        pair_counts[(new_id, right)] += count
                        increased.add((new_id, right))
                        pair_to_words[(new_id, right)].add(w)
                    new_word.append(new_id)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            words[w] = new_word

        # The merged pair no longer exists anywhere
        pair_counts.pop(best, None)

        # Push only pairs whose count increased (decreases are fixed lazily)
        for pair in increased:
            c = pair_counts.get(pair, 0)
            if c > 0:
                heappush(heap, (-c, _Desc((vocab[pair[0]], vocab[pair[1]])), pair))

    return vocab, merges


def save_vocab_and_merges(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    output_dir: str,
    vocab_filename: str,
    merges_filename: str,
) -> None:
    """Save the vocabulary and merges to JSON files, using GPT-2's byte-to-unicode
    mapping so every token is printable (e.g. b" the" -> "Ġthe").

    Args:
        vocab (dict[int, bytes]): vocabulary mapping
        merges (list[tuple[bytes, bytes]]): list of merges performed
        output_dir (str): directory to save the vocab and merges files
        vocab_filename (str): name of the vocab file
        merges_filename (str): name of the merges file
    """
    b2u = gpt2_bytes_to_unicode()

    def to_str(token: bytes) -> str:
        return "".join(b2u[b] for b in token)

    os.makedirs(output_dir, exist_ok=True)
    vocab_path = os.path.join(output_dir, vocab_filename)
    merges_path = os.path.join(output_dir, merges_filename)

    # Save vocab
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            {index: to_str(token) for index, token in vocab.items()},
            f,
            ensure_ascii=False,
            indent=4,
        )

    # Save merges
    with open(merges_path, "w", encoding="utf-8") as f:
        json.dump(
            [[to_str(t1), to_str(t2)] for t1, t2 in merges],
            f,
            ensure_ascii=False,
            indent=4,
        )


if __name__ == "__main__":
    END_TOKEN = "<|endoftext|>"
    # name -> (training file, vocab size)
    DATASETS = {
        "TinyStories": ("TinyStoriesV2-GPT4-train.txt", 10000),
        "OWT": ("owt_train.txt", 32000),
    }

    parser = argparse.ArgumentParser(description="Train BPE tokenizers.")
    parser.add_argument("--data_dir", default="data", help="Directory of training files.")
    parser.add_argument(
        "--output_dir",
        default="cs336_basics/trained_tokenizer",
        help="Directory for bpe_vocab_<name>.json and bpe_merges_<name>.json.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="Which tokenizers to train (default: all).",
    )
    cli_args = parser.parse_args()

    t0_all = time.perf_counter()
    for name in cli_args.datasets:
        train_file, vocab_size = DATASETS[name]
        train_path = os.path.join(cli_args.data_dir, train_file)
        print(f"=== {name}: {train_path}, vocab size {vocab_size} ===")

        t0 = time.perf_counter()
        trained_vocab, trained_merges = train_bpe(train_path, vocab_size, [END_TOKEN])
        print(f"Trained in {time.perf_counter() - t0:.1f} s")

        longest = max(trained_vocab.values(), key=len)
        print(f"Longest token ({len(longest)} bytes): {longest!r}")

        vocab_filename = f"bpe_vocab_{name}.json"
        merges_filename = f"bpe_merges_{name}.json"
        save_vocab_and_merges(
            trained_vocab,
            trained_merges,
            cli_args.output_dir,
            vocab_filename,
            merges_filename,
        )
        print(f"Saved {os.path.join(cli_args.output_dir, vocab_filename)}")
        print(f"Saved {os.path.join(cli_args.output_dir, merges_filename)}")

    print(f"All done in {time.perf_counter() - t0_all:.1f} s.")
