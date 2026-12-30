"""This script generate text from a trained transformer language model."""

import argparse
import os
import re

import torch

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import TransformerLM, softmax

TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_tokenizer")
EOS_TOKEN = "<|endoftext|>"


def sample_next_token(logits: torch.Tensor, temperature: float = 1.0, p: float = 1.0) -> torch.Tensor:
    """Sample the next token id from the logits with temperature and top-p sampling.

    Runs on the logits' device and returns a tensor, so there is no CPU-GPU sync.

    Args:
        logits (torch.Tensor): next-token logits of shape (vocab_size,).
        temperature (float): temperature; 0 means greedy decoding (argmax).
        p (float): top-p threshold: sample from the smallest set of most likely
            tokens whose total probability is at least p.

    Returns:
        torch.Tensor: the sampled token id, a 0-d long tensor.
    """
    if temperature == 0:
        return torch.argmax(logits)
    probs = softmax(logits, dim=-1, temperature=temperature)  # (vocab_size,)
    if p >= 1:  # No filtering (the float32 cumulative sum would drop tiny tail probabilities)
        return torch.multinomial(probs, num_samples=1).squeeze(0)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    # Keep a token if the tokens before it hold less than p of the mass; the most
    # likely token is always kept.
    mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
    keep = mass_before < p
    keep[0] = True
    filtered_probs = sorted_probs.masked_fill(~keep, 0.0)  # multinomial re-normalizes
    sampled_index = torch.multinomial(filtered_probs, num_samples=1)  # Index in sorted order
    return sorted_indices[sampled_index].squeeze(0)  # Index in the original vocab


@torch.no_grad()
def generate_ids(
    model: TransformerLM,
    prompt_ids: list[int],
    max_length: int,
    temperature: float = 1.0,
    p: float = 1.0,
    eos_id: int | None = None,
    use_kv_cache: bool = True,
) -> list[int]:
    """Generate token ids that continue the prompt.

    The model sees at most its last context_length tokens. Without the KV cache
    that window slides by one token every step. With it, each step feeds only the
    newest token; when the cache is full it is rebuilt from the last
    context_length // 2 tokens, so long generations stay cheap.

    Args:
        model (TransformerLM): transformer language model.
        prompt_ids (list[int]): token ids of the prompt (at least one).
        max_length (int): maximum number of tokens to generate.
        temperature (float): temperature for sampling; 0 means greedy.
        p (float): threshold for top-p sampling.
        eos_id (int | None): generation stops at this token, which is not returned.
        use_kv_cache (bool): reuse the keys and values of earlier tokens.

    Returns:
        list[int]: the generated token ids, without the prompt and without eos_id.
    """
    if not prompt_ids:
        raise ValueError("The prompt must encode to at least one token.")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    context_length = model.context_length
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, seq_len)
    generated: list[torch.Tensor] = []

    try:
        kv_caches = None
        if use_kv_cache:  # Prefill: run the prompt once and cache its keys and values
            kv_caches = model.new_kv_caches()
            logits = model(ids[:, -context_length:], kv_caches=kv_caches)
        for step in range(max_length):
            if not use_kv_cache:
                logits = model(ids[:, -context_length:])  # (1, seq_len, vocab_size)
            next_id = sample_next_token(logits[0, -1], temperature, p)
            if eos_id is not None and next_id.item() == eos_id:  # One sync per token
                break
            generated.append(next_id)
            ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
            if kv_caches is not None and step + 1 < max_length:
                if kv_caches[0].length < context_length:
                    logits = model(next_id.view(1, 1), kv_caches=kv_caches)  # Only the new token
                else:  # Cache full: rebuild it from the most recent half of the context
                    kv_caches = model.new_kv_caches()
                    logits = model(ids[:, -(context_length // 2 or 1) :], kv_caches=kv_caches)
    finally:
        model.train(was_training)

    return torch.stack(generated).tolist() if generated else []


def generate_text(
    prompt: str,
    tokenizer: Tokenizer,
    model: TransformerLM,
    max_length: int,
    temperature: float = 1.0,
    p: float = 1.0,
    eos_token: str = EOS_TOKEN,
    use_kv_cache: bool = True,
) -> str:
    """Generate completions from the trained language model given
    the user-provided prompt.

    Args:
        prompt (str): user-provided prompt.
        tokenizer (Tokenizer): tokenizer to encode/decode text.
        model (TransformerLM): transformer language model.
        max_length (int): maximum number of the generated tokens.
        temperature (float): temperature parameter for sampling; 0 means greedy.
        p (float): threshold parameter for top-p sampling.
        eos_token (str): end-of-sequence token; generation stops there and it is
            not included in the output.
        use_kv_cache (bool): reuse the keys and values of earlier tokens.

    Returns:
        str: decoded completions.
    """
    eos_id = tokenizer.token2id.get(eos_token.encode("utf-8"))
    new_ids = generate_ids(
        model,
        tokenizer.encode(prompt),
        max_length,
        temperature=temperature,
        p=p,
        eos_id=eos_id,
        use_kv_cache=use_kv_cache,
    )
    # Decode all ids at once: a multi-byte character can span several tokens
    return tokenizer.decode(new_ids)


def infer_model_config(state_dict: dict[str, torch.Tensor]) -> dict:
    """Infer the shape-related TransformerLM arguments from a model state dict.

    Used for checkpoints saved before the model config was stored in them.
    num_heads, theta and context_length cannot be read from the weights.

    Args:
        state_dict (dict[str, torch.Tensor]): the model's state dict.

    Returns:
        dict: vocab_size, d_model, num_layers, d_ff and tie_weights.
    """
    vocab_size, d_model = state_dict["token_embedding.weight"].shape
    layer_ids = {int(m.group(1)) for k in state_dict if (m := re.match(r"layers\.(\d+)\.", k))}
    output_weight = state_dict.get("output_projection.weight")
    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "num_layers": len(layer_ids),
        "d_ff": state_dict["layers.0.ffn.weight1"].shape[0],
        # Old tied checkpoints stored a duplicate output projection equal to the embedding
        "tie_weights": output_weight is None or torch.equal(output_weight, state_dict["token_embedding.weight"]),
    }


def load_model(
    checkpoint_path: str,
    device: torch.device,
    num_heads: int | None = None,
    context_length: int | None = None,
    theta: float = 1e4,
) -> TransformerLM:
    """Build a TransformerLM from a checkpoint and load its weights.

    New checkpoints store the model config. For older ones the shapes are read
    from the weights, and num_heads and context_length must be given.

    Args:
        checkpoint_path (str): path to a checkpoint saved by save_checkpoint.
        device (torch.device): device to put the model on.
        num_heads (int | None): number of heads, for checkpoints without a config.
        context_length (int | None): context length, for checkpoints without a config.
        theta (float): RoPE theta, for checkpoints without a config.

    Returns:
        TransformerLM: the model, in eval mode.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model_state_dict"]
    config = checkpoint.get("model_config")
    if config is None:
        if num_heads is None or context_length is None:
            raise ValueError("This checkpoint has no stored model config: pass --num_heads and --context_length.")
        config = {
            **infer_model_config(state_dict),
            "num_heads": num_heads,
            "context_length": context_length,
            "theta": theta,
        }
    model = TransformerLM(**config)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description="Generate text from a trained Transformer LM.")
    parser.add_argument("--prompt", type=str, required=True, help="The prompt text to start generation.")
    parser.add_argument(
        "--model_checkpoint",
        type=str,
        required=True,
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="TinyStories",
        help="Dataset the tokenizer was trained on: loads bpe_vocab_<dataset>.json and bpe_merges_<dataset>.json.",
    )
    parser.add_argument(
        "--tokenizer_dir",
        type=str,
        default=TOKENIZER_DIR,
        help="Directory of the trained tokenizer files. Defaults to cs336_basics/trained_tokenizer.",
    )
    parser.add_argument("--max_length", type=int, default=100, help="Maximum number of tokens to generate.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature parameter for sampling; 0 means greedy decoding.",
    )
    parser.add_argument("--top_p", type=float, default=1.0, help="Top-p threshold for nucleus sampling.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed, for reproducible samples.")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of completions to generate.")
    parser.add_argument(
        "--no_kv_cache",
        action="store_true",
        help="Recompute the whole context every step instead of using the KV cache.",
    )
    # Only for checkpoints saved before the model config was stored in them
    parser.add_argument("--num_heads", type=int, default=None, help="Number of heads (old checkpoints only).")
    parser.add_argument(
        "--context_length", type=int, default=None, help="Context length of the model (old checkpoints only)."
    )
    parser.add_argument("--theta", type=float, default=1e4, help="Theta for RoPE (old checkpoints only).")
    return parser.parse_args()


def main() -> None:
    """Generate text from a trained model checkpoint."""
    args = parse_args()  # Before loading anything, so --help is instant
    if args.seed is not None:
        torch.manual_seed(args.seed)

    # Load tokenizer
    tokenizer = Tokenizer.from_files(
        os.path.join(args.tokenizer_dir, f"bpe_vocab_{args.dataset}.json"),
        os.path.join(args.tokenizer_dir, f"bpe_merges_{args.dataset}.json"),
        [EOS_TOKEN],
    )

    # Load model from checkpoint
    generation_device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = load_model(
        args.model_checkpoint,
        generation_device,
        num_heads=args.num_heads,
        context_length=args.context_length,
        theta=args.theta,
    )
    if tokenizer.vocab_size > model.vocab_size:
        raise ValueError(
            f"The {args.dataset} tokenizer has {tokenizer.vocab_size} tokens but the model only "
            f"{model.vocab_size}: wrong --dataset for this checkpoint?"
        )

    # Generate text
    for i in range(args.num_samples):
        output_text = generate_text(
            prompt=args.prompt,
            tokenizer=tokenizer,
            model=model,
            max_length=args.max_length,
            temperature=args.temperature,
            p=args.top_p,
            use_kv_cache=not args.no_kv_cache,
        )
        print(f"Generated Text{f' {i + 1}' if args.num_samples > 1 else ''}:")
        print(output_text)


if __name__ == "__main__":
    main()
