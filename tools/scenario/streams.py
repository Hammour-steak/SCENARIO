"""Trajectory stream and interaction stream (Sec. 3.3).

The trajectory encoder and the interaction encoder compress the track maps and
the interaction maps to the latent token grid of Wan, giving F_traj and F_int.
Both enter every block through the heads in ``block_heads``.
"""

import math
import types

import torch
from torch import nn

from block_heads import block_heads, install_block_heads
from local_relation_attention import CHANNELS, FEATURES, LocalRelationAttention
from track_maps import TRACK_CHANNELS

TRAJECTORY_HEAD_RANK = 16
INTERACTION_HEAD_RANK = 128


class TrajectoryEncoder(nn.Module):
    """Learned stride-4 temporal compression after the first frame, then patchify."""

    def __init__(self, patch_size, rank):
        super().__init__()
        self.temporal_projection = nn.Conv3d(
            TRACK_CHANNELS,
            TRACK_CHANNELS,
            kernel_size=(4, 1, 1),
            stride=(4, 1, 1),
            bias=False,
            dtype=torch.float32,
        )
        # Start as the per-channel mean of four frames.
        nn.init.zeros_(self.temporal_projection.weight)
        with torch.no_grad():
            for channel in range(TRACK_CHANNELS):
                self.temporal_projection.weight[channel, channel, :, 0, 0] = 0.25
        self.patch_projection = nn.Conv3d(
            TRACK_CHANNELS,
            rank,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
            dtype=torch.float32,
        )
        nn.init.kaiming_uniform_(self.patch_projection.weight, a=math.sqrt(5))
        nn.init.zeros_(self.patch_projection.bias)

    def forward(self, track_maps):
        first = track_maps[:, :, :1]
        compressed = (
            first if track_maps.shape[2] == 1 else torch.cat(
                (first, self.temporal_projection(track_maps[:, :, 1:])), dim=2
            )
        )
        return torch.nn.functional.silu(self.patch_projection(compressed))


class InteractionEncoder(nn.Module):
    """Mean over four frames after the first frame, then patchify."""

    def __init__(self, patch_size):
        super().__init__()
        self.patch_projection = nn.Conv3d(
            CHANNELS,
            FEATURES,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )

    def forward(self, maps):
        _, objects, height, width, features = maps.shape
        first, tail = maps[:1], maps[1:]
        if tail.shape[0]:
            maps = torch.cat(
                (first, tail.reshape(-1, 4, objects, height, width, features).mean(1)), 0
            )
        maps = maps.permute(1, 4, 0, 2, 3).reshape(
            1, CHANNELS, maps.shape[0], height, width
        )
        return torch.nn.functional.silu(self.patch_projection(maps))


class TrajectoryStream(nn.Module):
    def __init__(self, encoder, heads):
        super().__init__()
        self.encoder = encoder
        self.heads = heads


class InteractionStream(nn.Module):
    def __init__(self, relation_attention, encoder, heads):
        super().__init__()
        self.relation_attention = relation_attention
        self.encoder = encoder
        self.heads = heads

    def forward(self, relation_inputs, object_features):
        return self.encoder(self.relation_attention(relation_inputs, object_features))


class ScenarioStreams(nn.Module):
    """Both streams, attached to Wan as ``model.scenario_streams``.

    ``set_conditions`` binds the conditions of a batch. Wan's patch embedding
    then encodes them sample by sample, and every block reads the encoded
    features through its heads.
    """

    def __init__(self, patch_size, rank, blocks, dim):
        super().__init__()
        patch_size = tuple(int(value) for value in patch_size)
        # Forked random streams keep the trajectory stream initialization independent of the interaction stream.
        trajectory_encoder = TrajectoryEncoder(patch_size, rank)
        with torch.random.fork_rng(devices=[]):
            relation_attention = LocalRelationAttention()
            interaction_encoder = InteractionEncoder(patch_size)
        trajectory_heads = block_heads(rank, TRAJECTORY_HEAD_RANK, dim, blocks)
        with torch.random.fork_rng(devices=[]):
            interaction_heads = block_heads(FEATURES, INTERACTION_HEAD_RANK, dim, blocks)
        self.trajectory_stream = TrajectoryStream(trajectory_encoder, trajectory_heads)
        self.interaction_stream = InteractionStream(
            relation_attention, interaction_encoder, interaction_heads
        )
        self._track_maps = None
        self._relation_inputs = None
        self._object_features = None
        self._interaction_cache = {}
        self._token_cache = {}
        self._cursor = 0
        self._trajectory_features = []
        self._interaction_features = []

    def encoder_parameters(self):
        """Parameters of both streams except the block heads."""
        for module in (
            self.trajectory_stream.encoder,
            self.interaction_stream.relation_attention,
            self.interaction_stream.encoder,
        ):
            yield from module.parameters()

    def set_conditions(self, track_maps, *, relation_inputs, object_features) -> None:
        self._interaction_cache.clear()
        self._token_cache.clear()
        self._track_maps = list(track_maps)
        self._relation_inputs = relation_inputs
        self._object_features = object_features

    def begin_forward(self) -> None:
        self._cursor = 0
        self._token_cache.clear()
        self._trajectory_features = []
        self._interaction_features = []

    def encode_sample(self, video: torch.Tensor) -> None:
        index = self._cursor
        self._cursor += 1
        track_map = self._track_maps[index].unsqueeze(0).to(
            device=video.device, dtype=torch.float32
        )
        self._trajectory_features.append(self.trajectory_stream.encoder(track_map))
        # Without gradients the interaction features of a sample are reused
        # across denoising steps.
        if not torch.is_grad_enabled() and index in self._interaction_cache:
            features = self._interaction_cache[index]
        else:
            features = self.interaction_stream(
                self._relation_inputs[index], self._object_features[index]
            )
            if not torch.is_grad_enabled():
                self._interaction_cache[index] = features
        self._interaction_features.append(features)


class StreamPatchEmbedding(nn.Module):
    """Wan's patch embedding, also encoding the conditions of each sample."""

    def __init__(self, base: nn.Conv3d, streams: ScenarioStreams):
        super().__init__()
        self.base = base
        object.__setattr__(self, "_streams", streams)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        features = self.base(video)
        self._streams.encode_sample(video)
        return features


def attach_streams(model: nn.Module, rank: int = 32) -> ScenarioStreams:
    streams = ScenarioStreams(tuple(model.patch_size), rank, len(model.blocks), model.dim)
    model.add_module("scenario_streams", streams)
    model.patch_embedding = StreamPatchEmbedding(model.patch_embedding, streams)
    model._scenario_base_forward = model.forward

    def forward(self, x, *args, **kwargs):
        self.scenario_streams.begin_forward()
        try:
            return self._scenario_base_forward(x, *args, **kwargs)
        finally:
            # Checkpointed blocks keep their own references for backward.
            self.scenario_streams._token_cache.clear()

    model.forward = types.MethodType(forward, model)
    install_block_heads(model, streams)
    return streams


def set_conditions(model, track_maps, *, relation_inputs, object_features) -> None:
    model.scenario_streams.set_conditions(
        track_maps, relation_inputs=relation_inputs, object_features=object_features
    )
