import math

import numpy as np
import torch
from einops import rearrange
from torch import nn


class Linear(nn.Module):
    """Perform a linear transformation y = xW^T.
    Mimics the interface of nn.Linear but without bias.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
    ):
        """Initialize the Linear layer.

        Args:
            in_features (int): dimension of the input features.
            out_features (int): dimension of the output features.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        std = np.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Linear layer.

        Args:
            x (torch.Tensor): input tensor of shape (..., in_features).

        Returns:
            torch.Tensor: output tensor of shape (..., out_features).
        """
        return x @ self.weight.T


class Embedding(nn.Module):
    """Perform an embedding lookup.
    Mimics the interface of nn.Embedding.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        std: float = 1.0,
    ):
        """Initialize the Embedding layer.

        Args:
            num_embeddings (int): size of the vocabulary.
            embedding_dim (int): dimension of the embedding vectors.
            std (float, optional): init std, truncated at ±3 std. Defaults to 1.0 (the spec).
                Use a smaller value (e.g. 1/sqrt(embedding_dim)) when the weight is tied
                to the LM head, otherwise the initial logits are ~sqrt(d_model) too large.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim)))
        nn.init.trunc_normal_(self.weight, mean=0, std=std, a=-3 * std, b=3 * std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup embeddings for the given token IDs.

        Args:
            token_ids (torch.Tensor): token ids of shape (batch_size, sequence_length).

        Returns:
            torch.Tensor: embeddings of shape (batch_size, sequence_length, embedding_dim).
        """
        token_ids_long = token_ids.to(torch.long)
        return self.weight[token_ids_long]  # Advanced indexing. For each entry in token_ids_long, treat it as a
        # row index into self.weight. PyTorch indexing operator onlly accepts torch.long (int64).


class RMSNorm(nn.Module):
    """RMSNorm layer."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
    ):
        """Initialize the RMSNorm layer.

        Args:
            d_model (int): dimension of the model.
            eps (float, optional): epsilon value for numerical stability. Defaults to 1e-5.
        """
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones((d_model,)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the RMSNorm layer.

        Args:
            x (torch_Tensor): input tensor of shape (batch_size, sequence_length, d_model).

        Returns:
            torch.Tensor: output tensor of shape (batch_size, sequence_length, d_model).
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)  # Prevent overflow when squaring
        x_mean_squared = torch.mean(x**2, dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(x_mean_squared + self.eps) * self.gain
        return x_normed.to(in_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU activation function.

    Args:
        x (torch.Tensor): input tensor of any shape.

    Returns:
        torch.Tensor: output tensor of the same size as input.
    """
    return x * torch.sigmoid(x)


class PositionWiseFeedForward(nn.Module):
    """Position-wise Feedforward layer, employing SwiGLU activation function.
    FFN(x) = SwiGLU(x, W1, W2, W3) = W2(SiLU(W1x)⊙W3x)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
    ):
        """Initialize the Positionwise_Feedforward layer.

        Args:
            d_model (int): dimension of the model.
            d_ff (int): dimension of the feedforward layer.
        """
        super().__init__()
        self.d_ff = d_ff
        self.weight1 = nn.Parameter(torch.empty((self.d_ff, d_model)))
        self.weight2 = nn.Parameter(torch.empty((d_model, self.d_ff)))
        self.weight3 = nn.Parameter(torch.empty((self.d_ff, d_model)))
        std = np.sqrt(2 / (d_model + self.d_ff))
        nn.init.trunc_normal_(self.weight1, mean=0, std=std, a=-3 * std, b=3 * std)
        nn.init.trunc_normal_(self.weight2, mean=0, std=std, a=-3 * std, b=3 * std)
        nn.init.trunc_normal_(self.weight3, mean=0, std=std, a=-3 * std, b=3 * std)

    def _silu(self, x: torch.Tensor) -> torch.Tensor:
        """See `silu`."""
        return silu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on the Positionwise_Feedforward layer.

        Args:
            x (torch.Tensor): input tensor of shape (batch_size, sequence_length, d_model).

        Returns:
            torch.Tensor: output tensor of shape (batch_size, sequence_length, d_model).
        """
        z1 = x @ self.weight1.T
        z3 = x @ self.weight3.T
        a1 = self._silu(z1) * z3
        return a1 @ self.weight2.T


class RotaryPositionalEmbedding(nn.Module):
    """RoPE."""

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
    ):
        """Construct the RoPE module and create buffers.

        Args:
            theta (float): Θ value for RoPE.
            d_k (int): dimension of the key/query vectors.
            max_seq_len (int): maximum sequence length that can be handled.
        """
        super().__init__()
        freq_seq = torch.arange(0, d_k, 2.0) / d_k
        inv_freq = 1.0 / (theta**freq_seq)
        t = torch.arange(max_seq_len)
        freqs = torch.einsum("i,j->ij", t, inv_freq)  # Outer product of 2 vectors
        # Repeat once here so two consecutive features (one pair) share the same cos/sin.
        # Shape: (max_seq_len, d_k).
        self.register_buffer(
            "cos_cached",
            torch.cos(freqs).repeat_interleave(2, dim=-1),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            torch.sin(freqs).repeat_interleave(2, dim=-1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass of RoPE.

        Args:
            x (torch.Tensor): input tensor of shape (..., seq_len, d_k).
            token_positions (torch.Tensor | None): positions of shape (..., seq_len),
                broadcastable to x.shape[:-1], e.g. (seq_len,) or (batch, seq_len).
                None means positions 0..seq_len-1.

        Returns:
            torch.Tensor: output tensor of shape (..., seq_len, d_k).
        """
        # Positions can be offset, e.g. a chunk of a long sequence at [1000, ..., 1003].
        if token_positions is None:
            seq_len = x.shape[-2]
            cos = self.cos_cached[:seq_len]  # (seq_len, d_k)
            sin = self.sin_cached[:seq_len]
        else:
            cos = self.cos_cached[token_positions]  # (..., seq_len, d_k)
            sin = self.sin_cached[token_positions]

        x1, x2 = x[..., ::2], x[..., 1::2]  # Split last dim into even and odd parts
        # Rotate each pair (x1, x2) -> (-x2, x1)
        x_rotated = torch.stack([-x2, x1], dim=-1).reshape_as(x)
        return x * cos + x_rotated * sin


def softmax(x: torch.Tensor, dim: int, temperature: float) -> torch.Tensor:
    """Compute the softmax of the input tensor along the specified dimension.

    Args:
        x (torch.Tensor): input tensor.
        dim (int): the dimension along which to compute the softmax.
        temperature (float): temperature parameter for scaling.

    Returns:
        torch.Tensor: output tensor after applying softmax with the same shape as input.
    """
    x_max = torch.max(x, dim=dim, keepdim=True).values
    x_subtract_max = x - x_max
    x_exp = torch.exp(x_subtract_max / temperature)
    x_exp_sum = torch.sum(x_exp, dim=dim, keepdim=True)
    return x_exp / x_exp_sum


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the scaled dot-product attention.

    Args:
        q (torch.Tensor): query tensor of shape (..., seq_len, d_k).
        k (torch.Tensor): key tensor of shape (..., seq_len, d_k).
        v (torch.Tensor): value tensor of shape (..., seq_len, d_v).
        mask (torch.Tensor | None, optional): boolean mask of shape (seq_len, seq_len)
            indicating which keys the query should attend to. Defaults to None.

    Returns:
        torch.Tensor: scaled dot-product attention output of shape (..., seq_len, d_v).
    """
    d_k = k.shape[-1]
    dot_product = q @ k.transpose(-2, -1)
    if mask is not None:
        dot_product = dot_product.masked_fill(~mask, float("-inf"))
    scaled_dot_product = dot_product / np.sqrt(d_k)
    attention_weights = softmax(scaled_dot_product, dim=-1, temperature=1.0)
    return attention_weights @ v


class KVCache:
    """Keys and values of the tokens seen so far, for one attention layer.

    During generation each new token only needs its own query, key and value:
    the keys and values of earlier tokens do not change, so they are kept here
    instead of being recomputed every step.

    Inference only: a preallocated cache (max_len set) is written in place, so
    backpropagating through more than one cached forward pass fails.
    """

    def __init__(self, max_len: int | None = None) -> None:
        """Initialize an empty cache.

        Args:
            max_len (int | None): if given, buffers for max_len positions are
                allocated on the first update and new keys and values are written
                into them in place. If None, the cache grows by concatenation,
                which copies everything cached on every update.
        """
        self.max_len = max_len
        self.k: torch.Tensor | None = None  # (batch, heads, max_len or cached_len, d_k)
        self.v: torch.Tensor | None = None  # (batch, heads, max_len or cached_len, d_v)
        self._length = 0

    @property
    def length(self) -> int:
        """Number of cached token positions."""
        return self._length

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the new keys and values and return all of them.

        Args:
            k (torch.Tensor): new keys of shape (batch, heads, new_len, d_k).
            v (torch.Tensor): new values of shape (batch, heads, new_len, d_v).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: keys and values of every cached position.
        """
        start, end = self._length, self._length + k.shape[-2]
        if self.max_len is None:  # Grow by concatenation
            if self.k is None or self.v is None:
                self.k, self.v = k, v
            else:
                self.k = torch.cat([self.k, k], dim=-2)
                self.v = torch.cat([self.v, v], dim=-2)
            self._length = end
            return self.k, self.v

        if end > self.max_len:
            raise ValueError(f"KV cache holds {self.max_len} positions; cannot store {end}.")
        if self.k is None or self.v is None:  # Allocate once, on the first update
            self.k = k.new_empty((*k.shape[:-2], self.max_len, k.shape[-1]))
            self.v = v.new_empty((*v.shape[:-2], self.max_len, v.shape[-1]))
        self.k[..., start:end, :] = k  # Write in place: no copy of the cached part
        self.v[..., start:end, :] = v
        self._length = end
        return self.k[..., :end, :], self.v[..., :end, :]


class MultiHeadSelfAttention(nn.Module):
    """Compute causal muti-head self-attention with RoPE."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float | None,
        max_seq_len: int,
    ):
        """Initialize the MultiHeadSelfAttention layer.

        Args:
            d_model (int): dimension of the model.
            num_heads (int): number of heads.
            theta (float | None): Θ value for RoPE; None disables RoPE.
            max_seq_len (int): maximum sequence length that can be handled.
        """
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = self.d_v = d_model // num_heads
        # Fused QKV: weight = cat([W_Q, W_K, W_V], dim=0), so one matmul gives q, k, v.
        self.w_qkv = Linear(d_model, 3 * d_model)
        # Re-init each third as its own (d_model, d_model) Linear (Linear's fan-in/out would
        # otherwise use d_model + 3*d_model and give a smaller std).
        std = math.sqrt(2 / (d_model + d_model))
        with torch.no_grad():
            for w in self.w_qkv.weight.chunk(3, dim=0):
                nn.init.trunc_normal_(w, mean=0, std=std, a=-3 * std, b=3 * std)
        self.w_o = Linear(d_model, d_model)
        self.rope = (
            RotaryPositionalEmbedding(theta=theta, d_k=self.d_k, max_seq_len=max_seq_len) if theta is not None else None
        )
        # Causal mask built once, sliced to the current length in forward.
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones((max_seq_len, max_seq_len), dtype=torch.bool)),
            persistent=False,
        )
        # Accept separate w_q / w_k / w_v weights (old checkpoints, test adapters).
        self._register_load_state_dict_pre_hook(self._fuse_qkv_hook)

    @staticmethod
    def _fuse_qkv_hook(state_dict, prefix, *args):
        """Replace {prefix}w_q/w_k/w_v.weight in a state dict with {prefix}w_qkv.weight."""
        keys = [f"{prefix}w_{n}.weight" for n in "qkv"]
        if all(k in state_dict for k in keys):
            state_dict[f"{prefix}w_qkv.weight"] = torch.cat([state_dict.pop(k) for k in keys], dim=0)

    def _scaled_dot_product_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """See `scaled_dot_product_attention`."""
        return scaled_dot_product_attention(q, k, v, mask)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Forward pass of the MultiHeadSelfAttention layer.

        Args:
            x (torch.Tensor): input tensor of shape (batch_size, sequence_length, d_model).
            token_positions (torch.Tensor | None): positions of shape (..., seq_len),
                e.g. (seq_len,) or (batch_size, seq_len). None means 0..seq_len-1, or,
                with a non-empty kv_cache, the positions right after the cached ones.
            kv_cache (KVCache | None): keys and values of earlier tokens. When given,
                x holds only the new tokens; their keys and values are appended to
                the cache and they attend to every cached token and to each other
                causally.

        Returns:
            torch.Tensor: output tensor of shape (batch_size, sequence_length, d_model).
        """
        seq_len = x.shape[-2]
        past_len = kv_cache.length if kv_cache is not None else 0
        total_len = past_len + seq_len
        # Rows are the new queries (positions past_len..total_len-1), columns all keys
        causal_mask = self.causal_mask[past_len:total_len, :total_len]
        if token_positions is None and past_len > 0:
            token_positions = torch.arange(past_len, total_len, device=x.device)

        # Compute query, key, value projections in one matmul
        q, k, v = self.w_qkv(x).chunk(3, dim=-1)

        # Head dimension split
        q_heads = rearrange(q, "b s (h d_k) -> b h s d_k", h=self.num_heads)
        k_heads = rearrange(k, "b s (h d_k) -> b h s d_k", h=self.num_heads)
        v_heads = rearrange(v, "b s (h d_v) -> b h s d_v", h=self.num_heads)

        # Apply RoPE to query and key
        # Q means "What am I looking for?", K means "Where is the relevant info?",
        # V means "What is the relevant info?"
        # When apply RoPE to both Q and K, their relative positional information
        # is encoded in the dot product QK^T, via the mathematical properties of RoPE -
        # (Rtqt)^T(Rsks) = qt^TR(t-s)ks.
        if self.rope is not None:
            if token_positions is not None and token_positions.dim() >= 2:
                # (b, s) -> (b, 1, s) so positions broadcast over the head dim of (b, h, s, d_k)
                token_positions = token_positions.unsqueeze(-2)
            q_heads = self.rope(q_heads, token_positions)
            k_heads = self.rope(k_heads, token_positions)

        # Attend to the cached keys and values as well as the new ones
        if kv_cache is not None:
            k_heads, v_heads = kv_cache.update(k_heads, v_heads)

        # Compute scaled dot-product attention for each head
        attention_outputs = self._scaled_dot_product_attention(q_heads, k_heads, v_heads, causal_mask)

        # Concatenate heads
        concat_attention = rearrange(attention_outputs, "b h s d_v -> b s (h d_v)")

        # Final linear projection
        return self.w_o(concat_attention)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with multi-head self-attention and position-wise
    feedforward network."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int):
        """Initialize the transformer block.

        Args:
            d_model (int): dimension of the model.
            num_heads (int): number of heads.
            d_ff (int): dimension of the feedforward layer.
            theta (float): Θ value for RoPE.
            max_seq_len (int): maximum sequence length that can be handled.
        """
        super().__init__()
        self.rmsnorm1 = RMSNorm(d_model)
        self.mhsa = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            theta=theta,
            max_seq_len=max_seq_len,
        )
        self.rmsnorm2 = RMSNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Forward pass of one transformer block.

        Args:
            x (torch.Tensor): input tensor of shape (batch_size, sequence_length, d_model).
            token_positions (torch.Tensor | None, optional): positions of shape (..., seq_len),
                e.g. (seq_len,) or (batch_size, seq_len). None means 0..seq_len-1.
            kv_cache (KVCache | None): this block's attention cache (see MultiHeadSelfAttention).

        Returns:
            torch.Tensor: output tensor of shape (batch_size, sequence_length, d_model).
        """
        # Multi-head self-attention sublayer
        x_normed1 = self.rmsnorm1(x)
        mhsa_output = self.mhsa(x_normed1, token_positions, kv_cache)
        x = x + mhsa_output

        # Position-wise feedforward sublayer
        x_normed2 = self.rmsnorm2(x)
        ffn_output = self.ffn(x_normed2)
        x = x + ffn_output

        return x


class TransformerLM(nn.Module):
    """Transformer language model."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_ff: int | None = None,
        tie_weights: bool = False,
    ):
        """Initialize the Transformer language model.

        Args:
            d_model (int): dimension of the model.
            num_heads (int): number of self-attention heads.
            d_ff (int | None): dimension of the feedforward layer. Defaults to ~8/3 * d_model
                rounded up to a multiple of 64 (SwiGLU has 3 matrices, so this keeps the
                parameter count of a 4 * d_model 2-matrix FFN).
            theta (float): Θ value for RoPE.
            vocab_size (int): size of the vocabulary.
            context_length (int): maximum context length.
            num_layers (int): number of transformer blocks.
            tie_weights (bool): share the token embedding with the LM head. Defaults to
                False (the spec). When True, the embedding is initialized with
                std 1/sqrt(d_model) so the initial logits are O(1).
        """
        super().__init__()
        self.context_length = context_length
        self.d_model = d_model
        self.tie_weights = tie_weights
        self.num_heads = num_heads
        self.theta = theta
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.token_embedding = Embedding(vocab_size, d_model, std=d_model**-0.5 if tie_weights else 1.0)
        if d_ff is None:
            self.d_ff = 64 * math.ceil(8 / 3 * d_model / 64)
        else:
            self.d_ff = d_ff
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=self.d_ff,
                    theta=theta,
                    max_seq_len=self.context_length,
                )
                for _ in range(num_layers)
            ]
        )
        self.rmsnorm_final = RMSNorm(d_model)
        if tie_weights:
            # The LM head reuses token_embedding.weight in forward; no separate module.
            # Drop a duplicate output_projection.weight from old tied checkpoints.
            self._register_load_state_dict_pre_hook(
                lambda state_dict, prefix, *args: state_dict.pop(f"{prefix}output_projection.weight", None)
            )
        else:
            self.output_projection = Linear(d_model, vocab_size)

    @property
    def config(self) -> dict:
        """The constructor arguments, so a checkpoint can rebuild this model."""
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "theta": self.theta,
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "num_layers": self.num_layers,
            "d_ff": self.d_ff,
            "tie_weights": self.tie_weights,
        }

    def new_kv_caches(self) -> list[KVCache]:
        """Return one empty KV cache per transformer block, to pass to forward.

        Each cache preallocates context_length positions on its first update.
        """
        return [KVCache(max_len=self.context_length) for _ in self.layers]

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
    ) -> torch.Tensor:
        """Forward pass of the Transformer language model.

        Args:
            x (torch.Tensor): input tensor of shape (batch_size, sequence_length).
            token_positions (torch.Tensor | None): positions of shape (..., seq_len),
                e.g. (seq_len,) or (batch_size, seq_len). None means 0..seq_len-1.
            kv_caches (list[KVCache] | None): one cache per block, from new_kv_caches().
                When given, x holds only the tokens after the cached ones, and the
                caches are extended with them. The cached plus new length must not
                exceed context_length.

        Returns:
            torch.Tensor: output tensor of shape (batch_size, sequence_length, vocab_size).
        """
        if kv_caches is not None:
            assert len(kv_caches) == len(self.layers), "Need one KV cache per layer"
            assert (
                kv_caches[0].length + x.shape[-1] <= self.context_length
            ), "Cached plus new tokens exceed context_length"

        # Token embedding
        x = self.token_embedding(x)

        # Transformer blocks
        for i, layer in enumerate(self.layers):
            x = layer(x, token_positions, kv_caches[i] if kv_caches is not None else None)

        # Final RMSNorm
        x = self.rmsnorm_final(x)

        # Output projection to vocabulary size
        if self.tie_weights:
            return x @ self.token_embedding.weight.T
        return self.output_projection(x)
