"""Zero-initialized heads that add both streams before every DiT block (Eq. 4)."""

import types

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class LowRankHead(nn.Module):
    """A factorized linear map whose output factor starts at zero."""

    def __init__(self, input_dim, rank, output_dim):
        super().__init__()
        self.down = nn.Linear(input_dim, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, output_dim, bias=False, dtype=torch.float32)
        # The random input factor gives the zero output factor a gradient.
        nn.init.zeros_(self.up.weight)

    def forward(self, features):
        return self.up(self.down(features))


def block_heads(input_dim, rank, output_dim, blocks):
    return nn.ModuleDict({str(index): LowRankHead(input_dim, rank, output_dim) for index in range(blocks)})


def token_features(streams, features, x, grid_sizes):
    """Flatten per-sample stream features to the token layout, padded to the sequence length."""
    grids = tuple(tuple(int(v) for v in grid) for grid in grid_sizes)
    key = (tuple(id(feature) for feature in features), int(x.shape[1]), grids)
    cache = streams._token_cache
    if key in cache:
        return cache[key]
    rows = []
    for feature in features:
        row = feature.squeeze(0).flatten(1).transpose(0, 1)
        rows.append(F.pad(row, (0, 0, 0, x.shape[1] - row.shape[0])))
    # Reused by the later blocks of the same forward pass.
    packed = torch.stack(rows)
    cache[key] = packed
    return packed


def install_block_heads(model, streams):
    """Add H_traj(F_traj) + H_int(F_int) to the tokens entering every block."""
    for index, block in enumerate(model.blocks):
        object.__setattr__(block, "_scenario_streams", streams)
        object.__setattr__(block, "_trajectory_head", streams.trajectory_stream.heads[str(index)])
        object.__setattr__(block, "_interaction_head", streams.interaction_stream.heads[str(index)])
        block._scenario_block_forward = block.forward
        block._scenario_checkpoint = False

        def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
            streams = self._scenario_streams
            trajectory = token_features(streams, streams._trajectory_features, x, grid_sizes)
            interaction = token_features(streams, streams._interaction_features, x, grid_sizes)

            def run(x_value, e_value, context_value, trajectory_value, interaction_value):
                residual = self._trajectory_head(trajectory_value)
                residual = residual + self._interaction_head(interaction_value)
                return self._scenario_block_forward(
                    x_value + residual.to(x_value.dtype),
                    e_value,
                    seq_lens,
                    grid_sizes,
                    freqs,
                    context_value,
                    context_lens,
                )

            if self._scenario_checkpoint and torch.is_grad_enabled():
                return checkpoint(
                    run, x, e, context, trajectory, interaction, use_reentrant=False
                )
            return run(x, e, context, trajectory, interaction)

        block.forward = types.MethodType(forward, block)


def enable_block_checkpointing(model) -> None:
    """Recompute every block, its heads included, in the backward pass."""
    for block in model.blocks:
        block._scenario_checkpoint = True
