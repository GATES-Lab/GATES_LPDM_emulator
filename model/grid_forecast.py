"""Dual-head model with a grid-native trunk (``model_parameters.trunk_type`` = ``"grid_vit"`` or
``"grid_unet"``): the footprint and background heads of ``GraphSatelliteDualForecaster`` on a trunk
that works on the lat/lon window as an image instead of on the H3 mesh. The trunks, their geometry
conventions and the reasons for them are described in ``model/layers/grid_trunk.py``.

The module names follow the mesh model, so the trainers need no change: ``encoder`` (inputs to
tokens) and ``processor`` (the trunk) form the "trunk" group of the per-head learning rates,
``fp_decoder`` and ``bg_decoder`` are the two heads.
"""

import torch

from model.layers.grid_trunk import (TRUNK_TYPES, GridBackgroundHead, GridFootprintHead, GridPatchEmbed,
                                     GridUNetProcessor, GridViTProcessor, cell_offsets_km)

# Keys of a mesh model's ``model_parameters`` that describe the mesh, its message passing or its
# decoders. They may stay in a parameter file that selects a grid trunk and have no effect on it.
MESH_ONLY_KEYS = frozenset({
    "resolution", "whole_world", "edge_dim", "hidden_dim_processor_edge", "hidden_layers_processor_edge",
    "residuals", "attention", "scatter", "disaggregated", "release_edges", "num_mesh_levels", "higher_mesh_res",
    "better_meshnodes", "encode_edges", "encode_nodes", "n_decoder_neighbours", "concat_decoder_neighbours",
    "concat_decoder_neighbours_2", "concat_enc_neighbours", "initial_enc", "decoder_append_latlon", "idx_latlon",
    "use_checkpointing", "batchsize", "output_dim", "bg_output_dim", "processor_type",
})


class GridSatelliteDualForecaster(torch.nn.Module):
    """Dual-head GATES model on a grid-native trunk.

    ``forward`` takes ``[batch, nodes, feature_dim + aux_dim]`` (node ``k`` = the cell at image position
    ``(k // input_width, k % input_width)``) and returns, as the mesh model,
    ``{"footprint": [batch, nodes, fp_output_dim], "background": [batch, num_classes]}``.
    """

    def __init__(self, lat_lons, trunk_type="grid_unet", feature_dim=78, aux_dim=0, num_classes=1,
                 input_height=50, input_width=50, decoder_type="conv", fp_output_dim=None,
                 node_dim=64, num_blocks=4, hidden_dim_processor_node=64, hidden_layers_processor_node=2,
                 hidden_dim_decoder=64, hidden_layers_decoder=2, norm_type="LayerNorm", dropout=0,
                 decoder_final_layer=None, release_coords="default", decoder_skip=False,
                 transformer_heads=4, transformer_mlp_ratio=4.0, transformer_relative_bias=True,
                 grid_patch_size=2, grid_unet_levels=2, grid_unet_blocks=1, grid_conv_kernel=5,
                 **mesh_only):
        """
        Args:
            lat_lons: (lat, lon) of the grid nodes, in node order (``training_ctx.grid``).
            trunk_type: ``"grid_vit"`` (patch tokens, global attention) or ``"grid_unet"`` (convolutions
                with global attention at the coarsest level); see ``model/layers/grid_trunk.py``.
            feature_dim, aux_dim: Met / static input channels and auxiliary boundary channels per node
                (all of them are inputs of the trunk, as in the mesh model).
            num_classes: Outputs of the background head.
            input_height, input_width: The window in cells.
            decoder_type: Background head; only ``"conv"`` exists for the grid trunks.
            fp_output_dim: Outputs of the footprint head per cell (default 1).
            node_dim: Width of the trunk (tokens, and the feature map the heads read).
            num_blocks: Attention blocks (over all patch tokens, or at the coarsest level of the U).
            hidden_dim_processor_node, hidden_layers_processor_node: The MLP that makes a token from
                the input features (they size the mesh encoder's node MLP in the mesh model).
            hidden_dim_decoder, hidden_layers_decoder: The footprint head's MLP per cell.
            norm_type: Only ``"LayerNorm"``.
            dropout: Dropout probability in every MLP and attention block.
            decoder_final_layer: Optional final activation of the footprint head.
            release_coords: ``"default"`` (the central cell of the window) or a (lat, lon) pair.
            decoder_skip: Must be false (the option belongs to the mesh model's footprint decoder; the
                U-shaped trunk has skip connections of its own).
            transformer_heads, transformer_mlp_ratio, transformer_relative_bias: As for
                ``processor_type = "transformer"`` (same defaults). The MLP ratio also sizes the
                convolution blocks of ``"grid_unet"``.
            grid_patch_size: ``"grid_vit"``: cells per patch side (must divide the window; 1 = a token
                per cell).
            grid_unet_levels, grid_unet_blocks, grid_conv_kernel: ``"grid_unet"``: halvings of the
                resolution, convolution blocks per level and way, side of the depthwise convolutions.
            **mesh_only: Keys of ``MESH_ONLY_KEYS`` are accepted and ignored; any other key is an error.
        """
        super().__init__()
        if trunk_type not in TRUNK_TYPES or trunk_type == "mesh":
            raise ValueError(f"GridSatelliteDualForecaster builds the trunks {list(TRUNK_TYPES[1:])}, got {trunk_type!r}")
        unknown = sorted(set(mesh_only) - MESH_ONLY_KEYS)
        if unknown:
            raise ValueError(f"model_parameters keys that trunk_type {trunk_type!r} does not know: {unknown}")
        if decoder_type != "conv":
            raise ValueError(f"trunk_type {trunk_type!r} has the 'conv' background head only, got decoder {decoder_type!r}")
        if norm_type != "LayerNorm":
            raise ValueError(f"trunk_type {trunk_type!r} supports norm_type 'LayerNorm' only, got {norm_type!r}")
        if decoder_skip not in (False, None):
            raise ValueError(f"decoder_skip belongs to the mesh model's footprint decoder; set it to false "
                             f"with trunk_type {trunk_type!r}")
        if mesh_only.get("processor_type", "gnn") not in ("gnn", "transformer"):
            raise ValueError(f"processor_type must be 'gnn' or 'transformer', got {mesh_only['processor_type']!r}")

        self.trunk_type = trunk_type
        self.feature_dim = feature_dim
        height, width = int(input_height), int(input_width)
        in_dim = feature_dim + aux_dim
        offsets_km = cell_offsets_km(lat_lons, height, width, release_coords)
        attention = dict(heads=transformer_heads, mlp_ratio=transformer_mlp_ratio, dropout=dropout,
                         relative_bias=transformer_relative_bias)

        patch = int(grid_patch_size) if trunk_type == "grid_vit" else 1
        self.encoder = GridPatchEmbed(in_dim, node_dim, height, width, patch=patch,
                                      hidden_dim=hidden_dim_processor_node,
                                      hidden_layers=hidden_layers_processor_node, norm_type=norm_type,
                                      dropout=dropout)
        if trunk_type == "grid_vit":
            self.processor = GridViTProcessor(node_dim, num_blocks, offsets_km, patch=patch, **attention)
        else:
            self.processor = GridUNetProcessor(node_dim, num_blocks, offsets_km, levels=grid_unet_levels,
                                               blocks=grid_unet_blocks, kernel=grid_conv_kernel, **attention)
        self.fp_decoder = GridFootprintHead(node_dim, 1 if fp_output_dim is None else fp_output_dim,
                                            hidden_dim=hidden_dim_decoder, hidden_layers=hidden_layers_decoder,
                                            dropout=dropout, final_activation=decoder_final_layer)
        self.bg_decoder = GridBackgroundHead(node_dim, height, width, num_classes=num_classes)

        ignored = sorted(mesh_only)
        print(f"grid trunk {trunk_type!r}: {height} x {width} cells, {in_dim} input channels, width {node_dim}"
              + (f"; mesh-only model_parameters without effect: {ignored}" if ignored else ""))

    def forward(self, features: torch.Tensor) -> dict:
        x = self.processor(self.encoder(features))          # [batch, node_dim, height, width]
        return {"footprint": self.fp_decoder(x), "background": self.bg_decoder(x)}
