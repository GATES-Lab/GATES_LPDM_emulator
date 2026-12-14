"""Grid-native trunks for the dual-head model: the lat/lon window as an image, without the H3 mesh.

Chosen with ``model_parameters.trunk_type`` (``model/grid_forecast.py``); the default, ``"mesh"``,
builds the model as before. Two trunks:

* ``"grid_vit"``: a patch-based vision transformer. The window is cut into ``grid_patch_size`` x
  ``grid_patch_size`` patches of cells, each patch becomes one token (its cells' input features side
  by side, through an MLP), ``num_blocks`` blocks of global self-attention run over the tokens, and
  every token is spread back onto its cells by a linear layer. It differs from the mesh model with
  ``processor_type = "transformer"`` in the tokens alone: patches of the grid instead of H3 mesh
  nodes (the attention blocks are the same class, ``MeshTransformerProcessor``).
* ``"grid_unet"``: a hierarchical trunk, U-shaped. Convolution blocks at the resolution of the
  grid, then ``grid_unet_levels`` times: halve the resolution, convolution blocks. At the coarsest
  level ``num_blocks`` blocks of global self-attention (the same class again), then back up, at
  each level joining the state of the way down (skip connection). Local structure is handled at
  full resolution by the convolutions, the reach across the window by the attention on few tokens
  (13 x 13 for a 50 x 50 window with two levels).

Why: the mesh is coarser than the grid (about one mesh node per two cells at H3 resolution 4): the
encoder averages the cells of a mesh node before any non-linearity and the decoder blends three
mesh nodes per cell. And dense attention is quadratic in the number of tokens, so it does not
scale to larger windows on the mesh; a hierarchy keeps the attention on the coarse level.

Conventions (principle 1):

* Node ``k`` of a batch is the cell at image position ``(k // width, k % width)``; this is how the
  background head of the mesh models already reshapes the window, and neighbouring cells of the
  data are neighbours in the image whatever ``grid_node_order`` is.
* What a token knows about where it is: its position RELATIVE TO THE RELEASE POINT, east / north
  offsets in km on the tangent plane at the release point, as in
  ``model/layers/transformer_processor.py``. The offsets come from the entry ``k`` of the grid the
  model was given, so with ``grid_node_order = "legacy"`` they are those of the window reflected in
  its diagonal, as for every other part of the model (``gates/data/grid.py``); the model trains
  and predicts consistently either way. The convolutions see positions only through the input
  channels (``x_coords`` / ``y_coords``, when they are among the inputs).
* Cells beyond the edge of the window are zeros for the convolutions (zero padding), and a window
  whose side is odd at some level is padded with zeros to the next even side before it is halved.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model.layers.graph_net_block import MLP
from model.layers.transformer_processor import (MeshTransformerProcessor, offsets_from_release_km,
                                                release_point)

TRUNK_TYPES = ("mesh", "grid_vit", "grid_unet")
BG_CONV_CHANNELS = (32, 8)      # the background head of the mesh models (SatelliteDecoderConvPredictor)


# ---------------------------------------------------------------
# Geometry and patches
# ---------------------------------------------------------------

def cell_offsets_km(lat_lons, height, width, release_coords="default"):
    """East / north offsets [km] of the cells from the release point, as an image.

    Args:
        lat_lons (list[tuple]): (lat, lon) of the grid nodes, in node order.
        height, width (int): The window in cells; node ``k`` is image position ``(k // width, k % width)``.
        release_coords: ``"default"`` (the central cell of a square window) or a (lat, lon) pair.

    Returns:
        np.ndarray: Shape (height, width, 2), float64: [east, north] in km.
    """
    if len(lat_lons) != height * width:
        raise ValueError(f"the grid has {len(lat_lons)} nodes, not {height} x {width}")
    lat0, lon0 = release_point(lat_lons, release_coords)
    return offsets_from_release_km(lat_lons, lat0, lon0).reshape(height, width, 2)


def pool_offsets(offsets, factor):
    """Mean of ``offsets`` (height, width, 2) over blocks of ``factor`` x ``factor`` cells: the position
    of a patch or of a coarse cell. A side that ``factor`` does not divide ends in a smaller block
    (the mean is over the cells that exist), as the padded halving of :class:`GridDownsample`."""
    height, width, _ = offsets.shape
    out_h, out_w = -(-height // factor), -(-width // factor)
    padded = np.full((out_h * factor, out_w * factor, 2), np.nan)
    padded[:height, :width] = offsets
    blocks = padded.reshape(out_h, factor, out_w, factor, 2)
    return np.nanmean(blocks, axis=(1, 3))


def to_patches(x, patch):
    """``[batch, height, width, channels]`` -> ``[batch, height / patch, width / patch, patch * patch * channels]``:
    the cells of a patch side by side (row by row within the patch)."""
    b, h, w, c = x.shape
    x = x.reshape(b, h // patch, patch, w // patch, patch, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, h // patch, w // patch, patch * patch * c)


def from_patches(x, patch):
    """Inverse of :func:`to_patches`."""
    b, hp, wp, c = x.shape
    x = x.reshape(b, hp, wp, patch, patch, c // (patch * patch)).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, hp * patch, wp * patch, c // (patch * patch))


# ---------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------

class GridPatchEmbed(nn.Module):
    """Input features to tokens: ``[batch, nodes, features]`` -> ``[batch, dim, height / patch, width / patch]``.

    The features of the cells of a patch are joined and passed through an MLP of the size of the mesh
    encoder's node MLP (``hidden_dim``, ``hidden_layers``, same norm). ``patch = 1``: one token per cell.
    """

    def __init__(self, in_dim, dim, height, width, patch=1, hidden_dim=64, hidden_layers=2,
                 norm_type="LayerNorm", dropout=0.0):
        super().__init__()
        if patch < 1 or height % patch or width % patch:
            raise ValueError(f"grid_patch_size ({patch}) must divide the window ({height} x {width})")
        self.height, self.width, self.patch = int(height), int(width), int(patch)
        self.mlp = MLP(patch * patch * in_dim, dim, hidden_dim, hidden_layers, norm_type, dropout=dropout)

    def forward(self, features):
        b, n, c = features.shape
        if n != self.height * self.width:
            raise ValueError(f"expected {self.height} x {self.width} = {self.height * self.width} nodes, got {n}")
        tokens = self.mlp(to_patches(features.reshape(b, self.height, self.width, c), self.patch))
        return tokens.permute(0, 3, 1, 2)


class GridConvBlock(nn.Module):
    """Residual convolution block on ``[batch, dim, height, width]`` (as ConvNeXt, Liu et al., 2022):
    a depthwise ``kernel`` x ``kernel`` convolution, LayerNorm, and an MLP with GELU per cell."""

    def __init__(self, dim, kernel=5, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"grid_conv_kernel must be odd and >= 1, got {kernel}")
        self.depthwise = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        hidden = int(round(mlp_ratio * dim))
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.mlp(self.norm(self.depthwise(x).permute(0, 2, 3, 1)))
        return x + self.drop(y.permute(0, 3, 1, 2))


class GridDownsample(nn.Module):
    """Halve the resolution: LayerNorm, then a 2 x 2 convolution with stride 2. An odd side is padded
    with zeros (after the norm) to the next even side, so ``n`` cells become ``ceil(n / 2)``."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv2d(dim, dim, 2, stride=2)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.conv(F.pad(x, (0, w % 2, 0, h % 2)))


class GridUpsample(nn.Module):
    """Double the resolution and join the skip: a transposed 2 x 2 convolution with stride 2, cut to
    the size of ``skip`` (the cells that :class:`GridDownsample` padded are dropped), joined with
    ``skip`` and brought back to ``dim`` channels by a linear layer per cell."""

    def __init__(self, dim):
        super().__init__()
        self.up = nn.ConvTranspose2d(dim, dim, 2, stride=2)
        self.fuse = nn.Linear(2 * dim, dim)

    def forward(self, x, skip):
        x = self.up(x)[..., :skip.shape[-2], :skip.shape[-1]]
        return self.fuse(torch.cat([x, skip], dim=1).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def attend_over_tokens(transformer, x):
    """``transformer`` (a ``MeshTransformerProcessor``) over the cells of ``x`` = ``[batch, dim, h, w]``
    taken as tokens, row by row; returns the same shape."""
    b, d, h, w = x.shape
    tokens = x.flatten(2).transpose(1, 2).reshape(b * h * w, d)
    return transformer(tokens, b).view(b, h, w, d).permute(0, 3, 1, 2)


# ---------------------------------------------------------------
# The two trunks: tokens [batch, dim, h, w] -> feature map [batch, dim, height, width]
# ---------------------------------------------------------------

class GridViTProcessor(nn.Module):
    """Global self-attention over the patch tokens, then every token spread back onto its cells."""

    def __init__(self, dim, num_blocks, offsets_km, patch=2, heads=4, mlp_ratio=4.0, dropout=0.0,
                 relative_bias=True):
        """
        Args:
            dim: Width of the tokens (``node_dim``).
            num_blocks: Attention blocks.
            offsets_km: (height, width, 2) east / north offsets of the CELLS from the release point
                (:func:`cell_offsets_km`); a token's position is the mean over its patch.
            patch: Cells per patch side (``grid_patch_size``); 1 = one token per cell.
            heads, mlp_ratio, dropout, relative_bias: as ``MeshTransformerProcessor``.
        """
        super().__init__()
        self.patch = int(patch)
        token_offsets = pool_offsets(np.asarray(offsets_km, dtype=np.float64), self.patch)
        self.transformer = MeshTransformerProcessor(
            dim, num_blocks, token_offsets.reshape(-1, 2), heads=heads, mlp_ratio=mlp_ratio, dropout=dropout,
            relative_bias=relative_bias, node_label=f"grid tokens ({self.patch} x {self.patch} cells each)")
        # a patch of one cell needs no spreading: the token is the cell
        self.unpatch = nn.Linear(dim, self.patch * self.patch * dim) if self.patch > 1 else None
        self.norm = nn.LayerNorm(dim) if self.patch > 1 else None

    def forward(self, x):
        x = attend_over_tokens(self.transformer, x)
        if self.unpatch is None:
            return x
        cells = from_patches(self.unpatch(x.permute(0, 2, 3, 1)), self.patch)
        return self.norm(cells).permute(0, 3, 1, 2)


class GridUNetProcessor(nn.Module):
    """U-shaped trunk: convolution blocks on the way down and up, global self-attention at the
    coarsest level, skip connections between the two ways (module docstring)."""

    def __init__(self, dim, num_blocks, offsets_km, levels=2, blocks=1, kernel=5, heads=4, mlp_ratio=4.0,
                 dropout=0.0, relative_bias=True):
        """
        Args:
            dim: Width at every level (``node_dim``).
            num_blocks: Attention blocks at the coarsest level.
            offsets_km: (height, width, 2) east / north offsets of the cells from the release point.
            levels: Number of halvings (``grid_unet_levels``): 2 takes a 50 x 50 window to 13 x 13.
            blocks: Convolution blocks per level, on the way down and on the way up (``grid_unet_blocks``).
            kernel: Side of the depthwise convolutions (``grid_conv_kernel``).
            heads, mlp_ratio, dropout, relative_bias: as ``MeshTransformerProcessor``; ``mlp_ratio``
                and ``dropout`` also size the convolution blocks.
        """
        super().__init__()
        if levels < 1 or blocks < 1:
            raise ValueError(f"grid_unet_levels ({levels}) and grid_unet_blocks ({blocks}) must be >= 1")
        self.levels = int(levels)

        def stage():
            return nn.Sequential(*[GridConvBlock(dim, kernel, mlp_ratio, dropout) for _ in range(blocks)])

        self.down_blocks = nn.ModuleList([stage() for _ in range(self.levels)])
        self.downsample = nn.ModuleList([GridDownsample(dim) for _ in range(self.levels)])
        coarse = np.asarray(offsets_km, dtype=np.float64)
        for _ in range(self.levels):
            coarse = pool_offsets(coarse, 2)
        self.coarse_shape = coarse.shape[:2]
        self.transformer = MeshTransformerProcessor(
            dim, num_blocks, coarse.reshape(-1, 2), heads=heads, mlp_ratio=mlp_ratio, dropout=dropout,
            relative_bias=relative_bias,
            node_label=f"coarse cells ({coarse.shape[0]} x {coarse.shape[1]}, {2 ** self.levels} cells a side)")
        self.upsample = nn.ModuleList([GridUpsample(dim) for _ in range(self.levels)])
        self.up_blocks = nn.ModuleList([stage() for _ in range(self.levels)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        skips = []
        for blocks, down in zip(self.down_blocks, self.downsample):
            x = blocks(x)
            skips.append(x)
            x = down(x)
        x = attend_over_tokens(self.transformer, x)
        for up, blocks in zip(self.upsample, self.up_blocks):
            x = blocks(up(x, skips.pop()))
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


# ---------------------------------------------------------------
# Heads: feature map [batch, dim, height, width] -> outputs
# ---------------------------------------------------------------

class GridFootprintHead(nn.Module):
    """Footprint head: the decoder MLP of the mesh models (no norm) on every cell's features:
    ``[batch, dim, height, width]`` -> ``[batch, height * width, output_dim]`` in node order."""

    def __init__(self, dim, output_dim=1, hidden_dim=64, hidden_layers=2, dropout=0.0, final_activation=None):
        super().__init__()
        self.node_decoder = MLP(dim, output_dim, hidden_dim, hidden_layers, None, dropout=dropout,
                                final_activation=final_activation)

    def forward(self, x):
        return self.node_decoder(x.flatten(2).transpose(1, 2))


class GridBackgroundHead(nn.Module):
    """Background head: the convolution head of the mesh models (``SatelliteDecoderConvPredictor``: two
    3 x 3 convolutions with stride 2 and ReLU, ``dim`` -> 32 -> 8 channels, then one linear layer over
    the flattened map) on a feature map that is already on the grid."""

    def __init__(self, dim, height, width, num_classes=1):
        super().__init__()
        hidden, out = BG_CONV_CHANNELS
        self.conv_block = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(hidden, out, kernel_size=3, stride=2, padding=1), nn.ReLU())
        self.linear_class = nn.Linear(out * -(-height // 4) * -(-width // 4), num_classes)

    def forward(self, x):
        return self.linear_class(self.conv_block(x).flatten(1))
