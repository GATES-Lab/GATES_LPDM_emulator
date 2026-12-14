"""Transformer processor for the latent mesh: global self-attention over the mesh nodes.

An optional replacement for the message-passing processor (``GraphSatelliteProcessor``), chosen
with ``model_parameters.processor_type = "transformer"``. The default, ``"gnn"``, builds the
processor exactly as before (same modules, same parameter names, same use of the random number
generator), so existing parameter files and checkpoints are unaffected.

Why: a message-passing block moves information one mesh hop (about 39 km at H3 resolution 4), so
``num_blocks`` blocks reach ``num_blocks`` hops, while the edge of a 50 x 50 window is 650 to 875 km
from the release point. Here every mesh node attends to every other mesh node of its sample in
every block, as in the processors of AIFS (Lang et al., 2024) and GenCast (Price et al., 2025),
which replaced the message passing of GraphCast by attention on the mesh.

What a node knows about where it is (the mesh edges, which carry the geometry for the
message-passing processor, are not used here):

* its position RELATIVE TO THE RELEASE POINT: the east / north offsets in km (see
  :func:`release_offsets_km`), as Fourier features through a small MLP, added to the node states
  before the first block;
* optionally (``transformer_relative_bias``, default on) a learned bias on the attention between
  two nodes, a function of the offset between them (east, north, distance): one value per block
  and head, as the relative position bias of Swin / the spatial encoding of Graphormer, but for
  continuous offsets. Its last layer starts at zero, so training starts from unbiased attention.

Cost: the attention is dense, i.e. quadratic in the number of mesh nodes (1,261 nodes for the
50 x 50 BRAZIL window: 1.6 million pairs per head, block and sample). It is meant for meshes of a
few thousand nodes: a grid of the whole LPDM domain needs a coarser mesh than the window's
(``model_parameters.resolution``; How_Tos/HOW_TO_FIXED_GRID.md).

On a FIXED grid (``train_fixed_grid_model.py``) the release point moves from sample to sample,
so "the release point" above is replaced by two things:

* the reference point of the position features is a fixed point, the centre of the domain
  (``release_coords`` = a (lat, lon) pair): they say where a node lies IN THE DOMAIN;
* with ``transformer_release_marker`` (the index of the input channel that is 1 at the release
  node) every node also gets its offset FROM THE RELEASE OF ITS SAMPLE, through a second MLP on
  the same Fourier features. The offsets are differences of the positions above, i.e. on the
  tangent plane at the centre of the domain and not at each release (east offsets are km at
  the latitude of the centre), halved so that they stay within about -1..1.

Geometry conventions (principle 1): offsets are in km on the tangent plane at the release point
(north = latitude difference x 111.195 km, east = longitude difference x 111.195 km x cos(release
latitude)); mesh-node positions are the centres of the H3 cells the encoder built from the grid it
was given, so with ``grid_node_order = "legacy"`` they are those of the window reflected in its
diagonal, as for every other part of the model (``gates/data/grid.py``).
"""

import math

import h3
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PROCESSOR_TYPES = ("gnn", "transformer")
KM_PER_DEGREE = 111.195                 # mean Earth radius (6371.0088 km) x pi / 180
POSITION_FREQUENCIES = (1, 2, 4, 8)     # half-waves over the half-width of the mesh
BIAS_HIDDEN = 32                        # hidden width of the relative-position bias MLP


def release_point(lat_lons, release_coords="default"):
    """(lat, lon) of the release point in degrees.

    Args:
        lat_lons (list[tuple]): (lat, lon) of the grid nodes the model was built with.
        release_coords: ``"default"`` = the central cell of the square window, the rule of
            ``SatelliteEncoder`` (cell ``(size // 2, size // 2)``); or a (lat, lon) pair.
    """
    if isinstance(release_coords, str):
        if release_coords != "default":
            raise ValueError(f"release_coords must be 'default' or a (lat, lon) pair, got {release_coords!r}")
        size = int(round(math.sqrt(len(lat_lons))))
        if size * size != len(lat_lons):
            raise ValueError(f"the grid has {len(lat_lons)} nodes, which is not a square window: pass "
                             "release_coords=(lat, lon) for the transformer processor")
        release_coords = lat_lons[np.ravel_multi_index([size // 2, size // 2], (size, size))]
    return float(release_coords[0]), float(release_coords[1])


def offsets_from_release_km(points, lat0, lon0):
    """East / north offsets [km] of ``points`` ((lat, lon) in degrees, shape (n, 2)) from the
    release point (``lat0``, ``lon0``), on the tangent plane at the release point (module docstring).

    Returns:
        np.ndarray: Shape (n, 2), float64: [east, north] in km.
    """
    points = np.asarray(points, dtype=np.float64)
    dlon = (points[:, 1] - lon0 + 180.0) % 360.0 - 180.0
    east = dlon * KM_PER_DEGREE * math.cos(math.radians(lat0))
    north = (points[:, 0] - lat0) * KM_PER_DEGREE
    return np.stack([east, north], axis=1)


def release_offsets_km(mesh_h3, lat_lons, release_coords="default"):
    """East / north offsets [km] of the mesh nodes from the release point.

    Args:
        mesh_h3 (list[str]): H3 indices of the mesh nodes, in node order (``encoder.base_h3_grid``).
        lat_lons (list[tuple]): (lat, lon) of the grid nodes the model was built with.
        release_coords: ``"default"`` = the central cell of the square window, the rule of
            ``SatelliteEncoder`` (cell ``(size // 2, size // 2)``); or a (lat, lon) pair.

    Returns:
        np.ndarray: Shape (n_mesh_nodes, 2), float64: [east, north] in km (module docstring).
    """
    lat0, lon0 = release_point(lat_lons, release_coords)
    mesh = np.array([h3.h3_to_geo(h) for h in mesh_h3], dtype=np.float64)       # (lat, lon) in degrees
    return offsets_from_release_km(mesh, lat0, lon0)


def transformer_processor_kwargs(processor_type, mesh_h3, lat_lons, release_coords="default",
                                 heads=4, mlp_ratio=4.0, relative_bias=True, release_marker=None):
    """Keyword arguments that ``SatelliteProcessor`` needs for ``processor_type``.

    ``{}`` for ``"gnn"``: the forecasters then call ``SatelliteProcessor`` exactly as they did
    before the option existed. For ``"transformer"`` the mesh geometry is resolved here.
    ``release_marker`` (fixed grids, module docstring): not None = the positions of the GRID nodes
    are passed too, so that the processor can place the release of each sample.
    """
    if processor_type not in PROCESSOR_TYPES:
        raise ValueError(f"processor_type must be one of {list(PROCESSOR_TYPES)}, got {processor_type!r}")
    if processor_type == "gnn":
        if release_marker is not None:
            raise ValueError("transformer_release_marker needs processor_type 'transformer' (the message-passing "
                             "processor marks a moving release with dynamic_release_marker)")
        return {}
    kwargs = {"processor_type": processor_type,
              "mesh_offsets_km": release_offsets_km(mesh_h3, lat_lons, release_coords),
              "transformer_heads": heads, "transformer_mlp_ratio": mlp_ratio,
              "transformer_relative_bias": relative_bias}
    if release_marker is not None:
        lat0, lon0 = release_point(lat_lons, release_coords)
        kwargs["transformer_grid_offsets_km"] = offsets_from_release_km(lat_lons, lat0, lon0)
    return kwargs


def fourier_position_features(position):
    """Features of positions ``[..., 2]`` (east, north; in units in which they lie within about
    -1..1): the position, its length, and sines / cosines of ``POSITION_FREQUENCIES`` half-waves.

    Returns:
        torch.Tensor: Shape ``[..., 3 + 4 * len(POSITION_FREQUENCIES)]``.
    """
    waves = math.pi * position[..., None] * torch.tensor(
        POSITION_FREQUENCIES, dtype=torch.float32, device=position.device)
    return torch.cat([position, position.norm(dim=-1, keepdim=True), waves.sin().flatten(-2), waves.cos().flatten(-2)],
                     dim=-1)


class MeshTransformerBlock(nn.Module):
    """Pre-norm transformer block: self-attention over the nodes of a sample, then an MLP."""

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.dropout = float(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(round(mlp_ratio * dim))
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias=None):
        """``x``: [batch, nodes, dim]; ``bias``: [heads, nodes, nodes] added to the attention logits
        (row = the node that attends, column = the node attended to), or None."""
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(attended.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.mlp(self.norm2(x)))


class MeshTransformerProcessor(nn.Module):
    """``num_blocks`` transformer blocks over the mesh nodes of each sample (module docstring).

    Takes and returns the node states in the layout of the message-passing processor,
    ``[batch * nodes, dim]`` with the nodes of a sample contiguous.
    """

    def __init__(self, dim, num_blocks, mesh_offsets_km, heads=4, mlp_ratio=4.0, dropout=0.0,
                 relative_bias=True, node_label="mesh nodes", grid_offsets_km=None):
        """
        Args:
            dim: Width of the node states (``node_dim`` of the model).
            num_blocks: Number of transformer blocks.
            mesh_offsets_km: [nodes, 2] east / north offsets of the mesh nodes from the release
                point in km (:func:`release_offsets_km`).
            heads: Attention heads; must divide ``dim``.
            mlp_ratio: Hidden width of each block's MLP as a multiple of ``dim``.
            dropout: Dropout probability (attention weights, and after the attention and the MLP).
            relative_bias: Learned attention bias from the offset between two nodes (module docstring).
            node_label: What the nodes are, for the line printed when the model is built (the grid
                trunks of model/layers/grid_trunk.py use these blocks on grid tokens).
            grid_offsets_km: None (default) = the release point is the fixed point the offsets are
                measured from. Fixed grids: [grid nodes, 2] east / north offsets of the GRID nodes
                from that point; ``forward`` then takes the grid node of the release of every
                sample and adds each node's offset from it (module docstring).
        """
        super().__init__()
        if mesh_offsets_km is None:
            raise ValueError("the transformer processor needs mesh_offsets_km (release_offsets_km)")
        if heads < 1 or dim % heads:
            raise ValueError(f"transformer_heads ({heads}) must divide the node width ({dim})")
        offsets = torch.as_tensor(np.asarray(mesh_offsets_km), dtype=torch.float32)
        if offsets.ndim != 2 or offsets.shape[1] != 2:
            raise ValueError(f"mesh_offsets_km must have shape (nodes, 2), got {tuple(offsets.shape)}")
        self.num_nodes, self.num_blocks, self.heads = int(offsets.shape[0]), int(num_blocks), int(heads)
        # half-width of the mesh [km]: offsets are fed to the network in units of it, i.e. within -1..1
        self.scale_km = float(offsets.abs().max())
        position = offsets / self.scale_km

        # Buffers that follow from the grid alone: not saved in the checkpoints (persistent=False),
        # rebuilt with the model.
        self.register_buffer("position_features", fourier_position_features(position), persistent=False)
        self.position_encoder = nn.Sequential(
            nn.Linear(self.position_features.shape[1], dim), nn.GELU(), nn.Linear(dim, dim))

        self.relative_bias = bool(relative_bias)
        if self.relative_bias:
            # offset[i, j] = position of node j - position of node i: where the attended node j
            # lies as seen from the attending node i
            offset = position[None, :, :] - position[:, None, :]
            self.register_buffer("pair_features", torch.cat([offset, offset.norm(dim=2, keepdim=True)], dim=2),
                                 persistent=False)
            self.bias_encoder = nn.Sequential(
                nn.Linear(3, BIAS_HIDDEN), nn.GELU(), nn.Linear(BIAS_HIDDEN, self.num_blocks * self.heads))
            nn.init.zeros_(self.bias_encoder[-1].weight)
            nn.init.zeros_(self.bias_encoder[-1].bias)

        self.blocks = nn.ModuleList(
            [MeshTransformerBlock(dim, self.heads, mlp_ratio, dropout) for _ in range(self.num_blocks)])
        self.norm = nn.LayerNorm(dim)

        # Fixed grids: the release moves, so the offset of every node from it is built per sample.
        # Created last, so that the modules above are initialised as without the option.
        self.release_relative = grid_offsets_km is not None
        if self.release_relative:
            grid = torch.as_tensor(np.asarray(grid_offsets_km), dtype=torch.float32)
            if grid.ndim != 2 or grid.shape[1] != 2:
                raise ValueError(f"grid_offsets_km must have shape (grid nodes, 2), got {tuple(grid.shape)}")
            self.register_buffer("node_positions", position, persistent=False)
            self.register_buffer("release_positions", grid / self.scale_km, persistent=False)
            self.release_encoder = nn.Sequential(
                nn.Linear(self.position_features.shape[1], dim), nn.GELU(), nn.Linear(dim, dim))
        print(f"transformer processor: {self.num_blocks} blocks, {self.heads} heads, width {dim}, "
              f"{self.num_nodes} {node_label} within {self.scale_km:.0f} km (east / north) of "
              f"{'the reference point; offsets from the release of each sample' if self.release_relative else 'the release point'}, "
              f"relative bias {'on' if self.relative_bias else 'off'}")

    def forward(self, x, batch=None, release_node=None):
        """``x``: [batch * nodes, dim] -> [batch * nodes, dim]; ``batch`` = number of samples;
        ``release_node``: [batch] long, the GRID node of the release of every sample (only, and
        always, when the processor was built with ``grid_offsets_km``)."""
        if batch is None:
            batch = x.shape[0] // self.num_nodes
        if x.shape[0] != batch * self.num_nodes:
            raise ValueError(f"expected {batch} x {self.num_nodes} node states, got {x.shape[0]}")
        h = x.view(batch, self.num_nodes, -1) + self.position_encoder(self.position_features)
        if getattr(self, "release_relative", False):
            if release_node is None or release_node.shape[0] != batch:
                raise ValueError("this transformer processor was built for a moving release: pass the grid node "
                                 "of the release of every sample (release_node)")
            # [batch, nodes, 2]: where node n lies as seen from the release of its sample; an offset
            # spans up to twice the half-width of the mesh, hence the 0.5
            offset = 0.5 * (self.node_positions[None, :, :] - self.release_positions[release_node][:, None, :])
            h = h + self.release_encoder(fourier_position_features(offset))
        elif release_node is not None:
            raise ValueError("release_node was passed to a transformer processor built without grid_offsets_km")
        biases = None
        if self.relative_bias:
            # [nodes, nodes, blocks * heads] -> [blocks, heads, nodes, nodes]
            biases = self.bias_encoder(self.pair_features).permute(2, 0, 1).reshape(
                self.num_blocks, self.heads, self.num_nodes, self.num_nodes)
        for i, block in enumerate(self.blocks):
            h = block(h, None if biases is None else biases[i])
        return self.norm(h).reshape(batch * self.num_nodes, -1)
