"""
author: Elena Fillola @elenafillo

Implementation of the GATES model, a graph-based satellite forecaster
Developed from code by Climate Fix (Copyright (c) 2022 Open Climate Fix) implementing Keisler et al.'s weather forecasting model (see https://github.com/openclimatefix/graph_weather)

"""



import torch
from typing import Optional


from model.layers.encoder import SatelliteEncoder
from model.layers.decoder import SatelliteDecoder, SatelliteDecoderPredictor, SatelliteDecoderConvPredictor, ExitCurtainHead
from model.layers.processor import SatelliteProcessor
from model.layers.transformer_processor import transformer_processor_kwargs
import numpy as np


class GraphSatelliteForecaster(torch.nn.Module): #, PyTorchModelHubMixin
    """GATES - Graph based footprint emulator """

    def __init__(
        self,
        lat_lons: list,
        whole_world: bool = False,
        resolution: int = 2,
        feature_dim: int = 78,
        output_dim: Optional[int] = None,
        node_dim: int = 256,
        edge_dim: int = 256,
        num_blocks: int = 9,
        hidden_dim_processor_node: int = 256,
        hidden_dim_processor_edge: int = 256,
        hidden_layers_processor_node: int = 2,
        hidden_layers_processor_edge: int = 2,
        hidden_dim_decoder: int = 128,
        hidden_layers_decoder: int = 2,
        residuals: bool = False,
        norm_type: str = "LayerNorm",
        use_checkpointing: bool = False,
        dropout: float=0,
        encode_edges=True,
        encode_nodes=True,
        n_decoder_neighbours=3,
        decoder_final_layer=None,
        higher_mesh_res=0,
        num_mesh_levels=1,
        idx_latlon=None,
        concat_decoder_neighbours=False, concat_decoder_neighbours_2=False, better_meshnodes=False, scatter="mean",disaggregated=False, batchsize=5, attention=False, release_coords="default", release_edges=False, decoder_append_latlon=False, concat_enc_neighbours=False,initial_enc=False
    ):
        """
        GATES uses a GNN in an encode-process-decode architecture to output footprint values
        The original model architecture was based of Keisler's weather forecasting setup (https://arxiv.org/pdf/2202.07575.pdf)

        Args:
            lat_lons: List of latitude and longitudes for the grid
            whole_world = Use base graph for the whole world or only nodes that contain lat/lons
            NOTE: probably should change to all nodes within defined region
            resolution: Resolution of the H3 grid, prefer even resolutions, as
                odd ones have octogons and heptagons as well
            feature_dim: Input feature size
            output_dim: Optional, output feature size, useful if want only subset of variables in output
            node_dim: Node hidden dimension
            edge_dim: Edge hidden dimension
            num_blocks: Number of message passing blocks in the Processor
            hidden_dim_processor_node: Hidden dimension of the node processors
            hidden_dim_processor_edge: Hidden dimension of the edge processors
            hidden_layers_processor_node: Number of hidden layers in the node processors
            hidden_layers_processor_edge: Number of hidden layers in the edge processors
            hidden_dim_decoder:Number of hidden dimensions in the decoder
            hidden_layers_decoder: Number of layers in the decoder
            norm_type: Type of norm for the MLPs
                one of 'LayerNorm', 'GraphNorm', 'InstanceNorm', 'BatchNorm', 'MessageNorm', or None
            use_checkpointing: Use gradient checkpointing to reduce model memory
        """
        
        super().__init__()
        #print(f"forecast - dropout {dropout}")
        self.feature_dim = feature_dim
        if output_dim is None:
            output_dim = self.feature_dim
        #print("set up encoder")

        self.encoder = SatelliteEncoder(
            lat_lons=lat_lons,
            whole_world=whole_world,
            resolution=resolution,
            input_dim=feature_dim,
            output_dim=node_dim,
            output_edge_dim=edge_dim,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type,
            use_checkpointing=use_checkpointing, dropout=dropout,higher_res=higher_mesh_res, num_mesh_levels=num_mesh_levels,idx_latlon=idx_latlon, better_meshnodes=better_meshnodes, attention=attention, release_coords=release_coords, release_edges=release_edges, concat_enc_neighbours=concat_enc_neighbours,initial_enc=initial_enc
        )
        if not encode_edges:
            edge_dim=2
        if not encode_nodes:
            node_dim=feature_dim
        
        if better_meshnodes:
            node_dim=node_dim+2

        print("set up processor")
        self.processor = SatelliteProcessor(
            input_dim=node_dim,
            edge_dim=edge_dim,
            num_blocks=num_blocks,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type, dropout=dropout, scatter=scatter, disaggregated=disaggregated, attention=attention, attention_mask=self.encoder.attention_mask
        )
        print("set up decoder")
        if residuals:
            node_dim=node_dim + feature_dim
            print("here", node_dim)
            # if residuals, attach the original inputs for that latlon node to the inputs of the mesh nodes
        else:
            node_dim=node_dim
        self.decoder = SatelliteDecoder(
            lat_lons=lat_lons,
            h_grid=self.encoder.h3_grid,
            whole_world=whole_world,
            resolution=resolution,
            input_dim=node_dim,
            output_dim=output_dim,
            mlp_norm_type=norm_type,
            hidden_dim_decoder=hidden_dim_decoder,
            residuals=residuals,
            hidden_layers_decoder=hidden_layers_decoder,
            use_checkpointing=use_checkpointing , dropout=dropout, final_activation=decoder_final_layer, n_neighbours=n_decoder_neighbours, concat_neighbours=concat_decoder_neighbours, concat_neighbours_2=concat_decoder_neighbours_2,idx_latlon=idx_latlon, append_latlon=decoder_append_latlon
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute the new state of the forecast

        Args:
            features: The input features, aligned with the order of lat_lons_heights

        Returns:
            The next state in the forecast
        """
        #print("run encoder")
        #print("getting encoder inputs")
        x, edge_idx, edge_attr = self.encoder(features)
        # here x has size (bxn, f) where the nodes are in order 0-max
        #print(x.size(), edge_idx.size(), edge_attr.size())
        #print("run processor", self.encoder.batch_size)
        #print("getting processor inputs")
        x = self.processor(x, edge_idx, edge_attr, batch=self.encoder.batch_size)
        #print("processed", x.size())
        #print("run decoder")
        #print(x.size())
        x = self.decoder(x, features)

        return x


class GraphSatelliteBackgroundPredictor(torch.nn.Module): #, PyTorchModelHubMixin
    """Model to predict a background concentration value for the whole grid, rather than a per-node output. This is an extension to GraphSatelliteForecaster, which produces a per-node output for the whole grid."""
    def __init__(
        self,
        lat_lons: list,
        whole_world: bool = False,
        resolution: int = 2,
        feature_dim: int = 78,
        aux_dim: int = 24, 
        output_dim: Optional[int] = None,
        node_dim: int = 256,
        edge_dim: int = 256,
        num_blocks: int = 9,
        hidden_dim_processor_node: int = 256,
        hidden_dim_processor_edge: int = 256,
        hidden_layers_processor_node: int = 2,
        hidden_layers_processor_edge: int = 2,
        hidden_dim_decoder: int = 128,
        hidden_layers_decoder: int = 2,
        residuals: bool = False,
        norm_type: str = "LayerNorm",
        use_checkpointing: bool = False,
        dropout: float=0,
        encode_edges=True,
        encode_nodes=True,
        n_decoder_neighbours=3,
        decoder_final_layer=None,
        higher_mesh_res=0,
        num_mesh_levels=1,
        idx_latlon=None,
        concat_decoder_neighbours=False, concat_decoder_neighbours_2=False, better_meshnodes=False, scatter="mean",disaggregated=False, batchsize=5, attention=False, release_coords="default", release_edges=False, decoder_append_latlon=False, concat_enc_neighbours=False,initial_enc=False, num_classes=4, decoder_type:str = "conv", input_height=100, input_width=100,
        processor_type: str = "gnn", transformer_heads: int = 4, transformer_mlp_ratio: float = 4.0, transformer_relative_bias: bool = True
    ):
        """
        Graph Weather Model based off https://arxiv.org/pdf/2202.07575.pdf

        Args:
            lat_lons: List of latitude and longitudes for the grid
            whole_world = Use base graph for the whole world or only nodes that contain lat/lons
            NOTE: probably should change to all nodes within defined region
            resolution: Resolution of the H3 grid, prefer even resolutions, as
                odd ones have octogons and heptagons as well
            feature_dim: Input feature size
            aux_dim: Number of non-NWP features (i.e. landsea mask, lat/lon, etc)
            output_dim: Optional, output feature size, useful if want only subset of variables in output
            node_dim: Node hidden dimension
            edge_dim: Edge hidden dimension
            num_blocks: Number of message passing blocks in the Processor
            hidden_dim_processor_node: Hidden dimension of the node processors
            hidden_dim_processor_edge: Hidden dimension of the edge processors
            hidden_layers_processor_node: Number of hidden layers in the node processors
            hidden_layers_processor_edge: Number of hidden layers in the edge processors
            hidden_dim_decoder:Number of hidden dimensions in the decoder
            hidden_layers_decoder: Number of layers in the decoder
            residuals: If True the mesh-node update of every processor block is residual
                (``SatelliteProcessor``), as in ``GraphSatelliteDualForecaster``
            norm_type: Type of norm for the MLPs
                one of 'LayerNorm', 'GraphNorm', 'InstanceNorm', 'BatchNorm', 'MessageNorm', or None
            use_checkpointing: Use gradient checkpointing to reduce model memory
            release_edges: False, True / "out" (release node -> every mesh node) or "both"
                (additionally every mesh node -> release node); the release point is the centre of
                the window (``release_coords="default"``)

            decoder_type: Type of decoder to use. Either "conv" for a decoder with a conv block and linear layer to produce num_classes outputs, or "dense" for a decoder with just a linear dense layer to produce num_classes outputs.
        """
        
        super().__init__()
        #print(f"forecast - dropout {dropout}")
        self.feature_dim = feature_dim
        if output_dim is None:
            output_dim = self.feature_dim

        self.encoder = SatelliteEncoder(
            lat_lons=lat_lons,
            whole_world=whole_world,
            resolution=resolution,
            input_dim=feature_dim + aux_dim,
            output_dim=node_dim,
            output_edge_dim=edge_dim,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type,
            use_checkpointing=use_checkpointing, dropout=dropout,higher_res=higher_mesh_res, num_mesh_levels=num_mesh_levels,idx_latlon=idx_latlon, better_meshnodes=better_meshnodes, attention=attention, release_coords=release_coords, release_edges=release_edges, concat_enc_neighbours=concat_enc_neighbours,initial_enc=initial_enc
        )
        if not encode_edges:
            edge_dim=2
        if not encode_nodes:
            node_dim=feature_dim+aux_dim
        
        if better_meshnodes:
            node_dim=node_dim+2
            
        print("set up processor")
        
        self.processor = SatelliteProcessor(
            input_dim=node_dim,
            edge_dim=edge_dim,
            num_blocks=num_blocks,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type, dropout=dropout, scatter=scatter, disaggregated=disaggregated, attention=attention, attention_mask=self.encoder.attention_mask,
            residuals=residuals,
            # {} for processor_type "gnn" (the call is then the one above, unchanged)
            **transformer_processor_kwargs(processor_type, self.encoder.base_h3_grid, lat_lons, release_coords,
                                           transformer_heads, transformer_mlp_ratio, transformer_relative_bias),
        )

        # ``residuals`` selects the residual mesh-node update inside every processor block, as in
        # GraphSatelliteDualForecaster. The decoder always reads the node_dim-wide processor state:
        # this class used to widen the decoder input by feature_dim + aux_dim instead, which no
        # decoder matched with a concatenation, so residuals=True failed in the first forward pass
        # and the processor blocks were not residual (fixed 2026-12-01; residuals=False is unchanged).

        if decoder_type=="conv":
            self.decoder = SatelliteDecoderConvPredictor(
                lat_lons=lat_lons,
                h_grid=self.encoder.h3_grid,
                whole_world=whole_world,
                resolution=resolution,
                input_dim=node_dim,
                output_dim=output_dim,
                num_classes=num_classes,
                mlp_norm_type=norm_type,
                hidden_dim_decoder=hidden_dim_decoder,
                residuals=residuals,
                hidden_layers_decoder=hidden_layers_decoder,
                use_checkpointing=use_checkpointing , dropout=dropout, final_activation=decoder_final_layer, n_neighbours=n_decoder_neighbours, concat_neighbours=concat_decoder_neighbours, concat_neighbours_2=concat_decoder_neighbours_2,idx_latlon=idx_latlon, append_latlon=decoder_append_latlon, input_height=input_height, input_width=input_width
            )
        elif decoder_type=="dense":
            self.decoder = SatelliteDecoderPredictor(
                lat_lons=lat_lons,
                h_grid=self.encoder.h3_grid,
                whole_world=whole_world,
                resolution=resolution,
                input_dim=node_dim,
                output_dim=output_dim,
                num_classes=num_classes,
                mlp_norm_type=norm_type,
                hidden_dim_decoder=hidden_dim_decoder,
                residuals=residuals,
                hidden_layers_decoder=hidden_layers_decoder,
                use_checkpointing=use_checkpointing , dropout=dropout, final_activation=decoder_final_layer, n_neighbours=n_decoder_neighbours, concat_neighbours=concat_decoder_neighbours, concat_neighbours_2=concat_decoder_neighbours_2,idx_latlon=idx_latlon, append_latlon=decoder_append_latlon
            )
        else:
            raise ValueError(f"Invalid decoder type {decoder_type}. Must be one of ['conv', 'dense'].")


    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute the new state of the forecast

        Args:
            features: The input features, aligned with the order of lat_lons_heights

        Returns:
            The next state in the forecast
        """

        x, edge_idx, edge_attr = self.encoder(features)

        x = self.processor(x, edge_idx, edge_attr, batch=self.encoder.batch_size)

        x = self.decoder(x, features)

        return x


class GraphSatelliteDualForecaster(torch.nn.Module):  # , PyTorchModelHubMixin
    """GATES model with two decoder heads sharing a single encoder + processor.

    Combines the two model variants in this module:
      - a *footprint* head (``SatelliteDecoder``, as in ``GraphSatelliteForecaster``)
        producing a per-node output of shape ``[B, num_nodes, fp_output_dim]``, and
      - a *background* head (``SatelliteDecoderConvPredictor`` / ``SatelliteDecoderPredictor``,
        as in ``GraphSatelliteBackgroundPredictor``) producing a whole-grid output of
        shape ``[B, num_classes]``.

    The encoder and processor are run once and their output is fed to both heads, so the
    shared backbone is trained jointly by both objectives. ``forward`` returns a dict
    ``{"footprint": <per-node output>, "background": <num_classes output>}``.
    """

    def __init__(
        self,
        lat_lons: list,
        whole_world: bool = False,
        resolution: int = 2,
        feature_dim: int = 78,
        aux_dim: int = 24,
        output_dim: Optional[int] = None,
        node_dim: int = 256,
        edge_dim: int = 256,
        num_blocks: int = 9,
        hidden_dim_processor_node: int = 256,
        hidden_dim_processor_edge: int = 256,
        hidden_layers_processor_node: int = 2,
        hidden_layers_processor_edge: int = 2,
        hidden_dim_decoder: int = 128,
        hidden_layers_decoder: int = 2,
        residuals: bool = False,
        norm_type: str = "LayerNorm",
        use_checkpointing: bool = False,
        dropout: float = 0,
        encode_edges=True,
        encode_nodes=True,
        n_decoder_neighbours=3,
        decoder_final_layer=None,
        higher_mesh_res=0,
        num_mesh_levels=1,
        idx_latlon=None,
        concat_decoder_neighbours=False, concat_decoder_neighbours_2=False, better_meshnodes=False, scatter="mean", disaggregated=False, batchsize=5, attention=False, release_coords="default", release_edges=False, decoder_append_latlon=False, concat_enc_neighbours=False, initial_enc=False,
        num_classes=4, decoder_type: str = "conv", input_height=100, input_width=100,
        fp_output_dim: Optional[int] = None, bg_output_dim: Optional[int] = None,
        wind_mesh_edges: bool = False, wind_indices=None,
        decoder_skip=False,
        processor_type: str = "gnn", transformer_heads: int = 4, transformer_mlp_ratio: float = 4.0, transformer_relative_bias: bool = True,
        dynamic_release_marker=None, transformer_release_marker=None,
    ):
        """
        Args:
            All arguments shared with ``GraphSatelliteBackgroundPredictor`` keep the same
            meaning (e.g. ``aux_dim`` is the number of auxiliary boundary features that are
            concatenated to the meteorological inputs, ``num_classes`` is the number of
            background outputs, ``decoder_type`` selects the background head, and
            ``input_height``/``input_width`` are used by the convolutional background head).

            fp_output_dim: Per-node output dimension of the footprint head. Defaults to 1
                (a single footprint value per node), matching the GATES footprint setup.
            decoder_skip: grid-level skip connection into the FOOTPRINT head. False (default) =
                off; "encoded" (or True) / "inputs" = every lat/lon cell's own met / static input
                features (the first ``feature_dim`` channels; the auxiliary boundary channels are
                the same for every cell of a sample and are left out) are joined to the blend of
                its mesh nodes before the decoder MLP, through an MLP ("encoded") or as they are
                ("inputs"). The background head is unchanged.
            wind_mesh_edges / wind_indices: wind-aware mesh edges (the mean over an edge's two
                endpoint mesh nodes of the input channels ``wind_indices`` is appended to the edge
                attributes per sample); resolved by the trainers from the ``dynamic_edges`` block.
            num_mesh_levels: 1 (default) = the single H3 mesh; k > 1 adds GraphCast-style edges between
                the representatives of adjacent cells of the k-1 coarser H3 levels (longer reach per
                processor block; node set unchanged). See SatelliteEncoder.
            release_edges: False, True / "out" (release node -> every mesh node) or "both"
                (additionally every mesh node -> release node).
            dynamic_release_marker: None (default) or the index of the input channel that marks the
                release node (1 there, 0 elsewhere): the release edges are then built per sample from
                that node (fixed whole-domain grids, gates/data/fixed_grid.py). See SatelliteEncoder.
            processor_type: "gnn" (default) = the message-passing processor, as before. "transformer"
                = ``num_blocks`` blocks of global self-attention over the mesh nodes, which know their
                position relative to the release point (model/layers/transformer_processor.py). The
                mesh edges (``release_edges``, ``num_mesh_levels``, wind edges) are then not used.
            transformer_heads / transformer_mlp_ratio / transformer_relative_bias: transformer only:
                attention heads (must divide ``node_dim``), width of each block's MLP as a multiple of
                ``node_dim``, and whether the attention gets a learned bias from the offset between
                two nodes. Same meaning in ``GraphSatelliteBackgroundPredictor`` and
                ``GraphSatelliteExitForecaster``.
            transformer_release_marker: transformer on a fixed whole-domain grid only: None (default)
                or the index of the input channel that marks the release node (1 there, 0
                elsewhere). ``release_coords`` is then a fixed (lat, lon) reference point (the centre
                of the domain) and every mesh node also gets its offset from the release of its
                sample (model/layers/transformer_processor.py). The counterpart of
                ``dynamic_release_marker`` for the transformer, which has no edges.
            bg_output_dim: Per-node intermediate output dimension of the background head
                (the per-node features that are flattened/pooled into ``num_classes``).
                Defaults to ``output_dim``.
        """

        super().__init__()
        self.feature_dim = feature_dim
        if output_dim is None:
            output_dim = self.feature_dim
        if fp_output_dim is None:
            fp_output_dim = 1
        if bg_output_dim is None:
            bg_output_dim = output_dim

        # ---- Shared encoder (inputs are met features + auxiliary boundary features) ----
        self.encoder = SatelliteEncoder(
            lat_lons=lat_lons,
            whole_world=whole_world,
            resolution=resolution,
            input_dim=feature_dim + aux_dim,
            output_dim=node_dim,
            output_edge_dim=edge_dim,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type,
            use_checkpointing=use_checkpointing, dropout=dropout, higher_res=higher_mesh_res, num_mesh_levels=num_mesh_levels, idx_latlon=idx_latlon, better_meshnodes=better_meshnodes, attention=attention, release_coords=release_coords, release_edges=release_edges, concat_enc_neighbours=concat_enc_neighbours, initial_enc=initial_enc,
            wind_mesh_edges=wind_mesh_edges, wind_indices=wind_indices, dynamic_release_marker=dynamic_release_marker,
        )
        if not encode_edges:
            edge_dim = 2
        if not encode_nodes:
            node_dim = feature_dim + aux_dim

        if better_meshnodes:
            node_dim = node_dim + 2

        print("set up processor")
        # ---- Shared processor ----
        self.processor = SatelliteProcessor(
            input_dim=node_dim,
            edge_dim=edge_dim,
            num_blocks=num_blocks,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type, dropout=dropout, scatter=scatter, disaggregated=disaggregated, attention=attention, attention_mask=self.encoder.attention_mask,
            residuals=residuals,
            # {} for processor_type "gnn" (the call is then the one above, unchanged)
            **transformer_processor_kwargs(processor_type, self.encoder.base_h3_grid, lat_lons, release_coords,
                                           transformer_heads, transformer_mlp_ratio, transformer_relative_bias,
                                           transformer_release_marker),
        )
        self.transformer_release_marker = None if transformer_release_marker is None else int(transformer_release_marker)

        # ``residuals`` selects the residual mesh-node update inside every processor block (as
        # documented in How_Tos/HOW_TO_PARAMETER_FILE.md). Both decoder heads always read the
        # node_dim-wide processor state; the previous decoder_input_dim enlargement was never
        # matched by a concatenation in the decoders and made residuals=True fail (2026-09-26).
        decoder_input_dim = node_dim

        # grid-level skip into the footprint head (see the docstring): off unless requested
        if decoder_skip in (False, None):
            skip_kwargs = {}
        elif decoder_skip is True or decoder_skip in ("encoded", "inputs"):
            skip_kwargs = {"skip_dim": feature_dim,
                           "skip_mode": "encoded" if decoder_skip is True else decoder_skip}
        else:
            raise ValueError(f"decoder_skip must be false, true, 'encoded' or 'inputs', got {decoder_skip!r}")
        self.decoder_skip = skip_kwargs.get("skip_mode", False)

        print("set up footprint decoder head")
        # ---- Head 1: per-node footprint decoder (as in GraphSatelliteForecaster) ----
        self.fp_decoder = SatelliteDecoder(
            lat_lons=lat_lons,
            h_grid=self.encoder.h3_grid,
            whole_world=whole_world,
            resolution=resolution,
            input_dim=decoder_input_dim,
            output_dim=fp_output_dim,
            mlp_norm_type=norm_type,
            hidden_dim_decoder=hidden_dim_decoder,
            residuals=residuals,
            hidden_layers_decoder=hidden_layers_decoder,
            use_checkpointing=use_checkpointing, dropout=dropout, final_activation=decoder_final_layer, n_neighbours=n_decoder_neighbours, concat_neighbours=concat_decoder_neighbours, concat_neighbours_2=concat_decoder_neighbours_2, idx_latlon=idx_latlon, append_latlon=decoder_append_latlon,
            **skip_kwargs
        )

        print("set up background decoder head")
        # ---- Head 2: whole-grid background predictor (as in GraphSatelliteBackgroundPredictor) ----
        if decoder_type == "conv":
            self.bg_decoder = SatelliteDecoderConvPredictor(
                lat_lons=lat_lons,
                h_grid=self.encoder.h3_grid,
                whole_world=whole_world,
                resolution=resolution,
                input_dim=decoder_input_dim,
                output_dim=bg_output_dim,
                num_classes=num_classes,
                mlp_norm_type=norm_type,
                hidden_dim_decoder=hidden_dim_decoder,
                residuals=residuals,
                hidden_layers_decoder=hidden_layers_decoder,
                use_checkpointing=use_checkpointing, dropout=dropout, final_activation=decoder_final_layer, n_neighbours=n_decoder_neighbours, concat_neighbours=concat_decoder_neighbours, concat_neighbours_2=concat_decoder_neighbours_2, idx_latlon=idx_latlon, append_latlon=decoder_append_latlon, input_height=input_height, input_width=input_width
            )
        elif decoder_type == "dense":
            self.bg_decoder = SatelliteDecoderPredictor(
                lat_lons=lat_lons,
                h_grid=self.encoder.h3_grid,
                whole_world=whole_world,
                resolution=resolution,
                input_dim=decoder_input_dim,
                output_dim=bg_output_dim,
                num_classes=num_classes,
                mlp_norm_type=norm_type,
                hidden_dim_decoder=hidden_dim_decoder,
                residuals=residuals,
                hidden_layers_decoder=hidden_layers_decoder,
                use_checkpointing=use_checkpointing, dropout=dropout, final_activation=decoder_final_layer, n_neighbours=n_decoder_neighbours, concat_neighbours=concat_decoder_neighbours, concat_neighbours_2=concat_decoder_neighbours_2, idx_latlon=idx_latlon, append_latlon=decoder_append_latlon
            )
        else:
            raise ValueError(f"Invalid decoder type {decoder_type}. Must be one of ['conv', 'dense'].")

    def forward(self, features: torch.Tensor) -> dict:
        """Run the shared backbone once and decode with both heads.

        Args:
            features: Input features ``[B, num_nodes, feature_dim + aux_dim]``.

        Returns:
            dict with keys:
              - ``"footprint"``: per-node footprint output ``[B, num_nodes, fp_output_dim]``
              - ``"background"``: whole-grid background output ``[B, num_classes]``
        """
        x, edge_idx, edge_attr = self.encoder(features)
        if getattr(self, "transformer_release_marker", None) is None:
            x = self.processor(x, edge_idx, edge_attr, batch=self.encoder.batch_size)
        else:
            # fixed grid + transformer: the grid node of the release of every sample (the marker channel is 1 there)
            release_node = features[:, :, self.transformer_release_marker].argmax(dim=1)
            x = self.processor(x, edge_idx, edge_attr, batch=self.encoder.batch_size, release_node=release_node)

        footprint = self.fp_decoder(x, features)
        background = self.bg_decoder(x, features)

        return {"footprint": footprint, "background": background}


class GraphSatelliteExitForecaster(torch.nn.Module):
    """GATES trunk (encoder + processor, built exactly as in ``GraphSatelliteDualForecaster``) with ONE
    head: the exit distribution of the particles over the domain boundary (``ExitCurtainHead``,
    ``gates/data/exit_curtains.py``). No footprint head and no scalar background head: the background
    is implied by the predicted distribution (contracted with the CAMS curtain) outside the model.

    ``forward`` returns the logits ``[B, n_outputs]``; the trainer applies ``log_softmax`` /
    ``softmax``. The trunk keyword arguments have the meaning they have in the dual model (so a
    ``model_parameters`` block of a dual run builds the same trunk); ``n_outputs`` is the length of the
    target vector (pooled curtain bins + 1 remainder bin) and ``head_hidden_dim`` the optional hidden
    layer of the head (0 = a single linear layer, as in the background head).
    """

    def __init__(
        self,
        lat_lons: list,
        whole_world: bool = False,
        resolution: int = 2,
        feature_dim: int = 78,
        aux_dim: int = 24,
        node_dim: int = 256,
        edge_dim: int = 256,
        num_blocks: int = 9,
        hidden_dim_processor_node: int = 256,
        hidden_dim_processor_edge: int = 256,
        hidden_layers_processor_node: int = 2,
        hidden_layers_processor_edge: int = 2,
        hidden_dim_decoder: int = 128,
        hidden_layers_decoder: int = 2,
        residuals: bool = False,
        norm_type: str = "LayerNorm",
        use_checkpointing: bool = False,
        dropout: float = 0,
        encode_edges=True,
        encode_nodes=True,
        n_decoder_neighbours=3,
        higher_mesh_res=0,
        num_mesh_levels=1,
        idx_latlon=None,
        better_meshnodes=False, scatter="mean", disaggregated=False, batchsize=5, attention=False,
        release_coords="default", release_edges=False, concat_enc_neighbours=False, initial_enc=False,
        n_outputs: int = 1, input_height=100, input_width=100, head_hidden_dim: int = 0,
        wind_mesh_edges: bool = False, wind_indices=None,
        processor_type: str = "gnn", transformer_heads: int = 4, transformer_mlp_ratio: float = 4.0, transformer_relative_bias: bool = True,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_outputs = int(n_outputs)

        # ---- Shared trunk: as GraphSatelliteDualForecaster builds it ----
        self.encoder = SatelliteEncoder(
            lat_lons=lat_lons,
            whole_world=whole_world,
            resolution=resolution,
            input_dim=feature_dim + aux_dim,
            output_dim=node_dim,
            output_edge_dim=edge_dim,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type,
            use_checkpointing=use_checkpointing, dropout=dropout, higher_res=higher_mesh_res, num_mesh_levels=num_mesh_levels, idx_latlon=idx_latlon, better_meshnodes=better_meshnodes, attention=attention, release_coords=release_coords, release_edges=release_edges, concat_enc_neighbours=concat_enc_neighbours, initial_enc=initial_enc,
            wind_mesh_edges=wind_mesh_edges, wind_indices=wind_indices,
        )
        if not encode_edges:
            edge_dim = 2
        if not encode_nodes:
            node_dim = feature_dim + aux_dim
        if better_meshnodes:
            node_dim = node_dim + 2

        print("set up processor")
        self.processor = SatelliteProcessor(
            input_dim=node_dim,
            edge_dim=edge_dim,
            num_blocks=num_blocks,
            hidden_dim_processor_edge=hidden_dim_processor_edge,
            hidden_layers_processor_node=hidden_layers_processor_node,
            hidden_dim_processor_node=hidden_dim_processor_node,
            hidden_layers_processor_edge=hidden_layers_processor_edge,
            mlp_norm_type=norm_type, dropout=dropout, scatter=scatter, disaggregated=disaggregated, attention=attention, attention_mask=self.encoder.attention_mask,
            residuals=residuals,
            # {} for processor_type "gnn" (the call is then the one above, unchanged)
            **transformer_processor_kwargs(processor_type, self.encoder.base_h3_grid, lat_lons, release_coords,
                                           transformer_heads, transformer_mlp_ratio, transformer_relative_bias),
        )

        print("set up exit-curtain head")
        self.exit_decoder = ExitCurtainHead(
            lat_lons=lat_lons,
            h_grid=self.encoder.h3_grid,
            whole_world=whole_world,
            resolution=resolution,
            input_dim=node_dim,
            n_outputs=self.n_outputs,
            mlp_norm_type=norm_type,
            hidden_dim_decoder=hidden_dim_decoder,
            hidden_layers_decoder=hidden_layers_decoder,
            use_checkpointing=use_checkpointing, dropout=dropout, n_neighbours=n_decoder_neighbours,
            input_height=input_height, input_width=input_width, hidden_dim=head_hidden_dim,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Logits ``[B, n_outputs]`` of the exit distribution for inputs ``[B, num_nodes, feature_dim + aux_dim]``."""
        x, edge_idx, edge_attr = self.encoder(features)
        x = self.processor(x, edge_idx, edge_attr, batch=self.encoder.batch_size)
        return self.exit_decoder(x, features)

