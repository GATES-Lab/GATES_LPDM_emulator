"""Processor for the latent graph

Functions for building GNN

Original code (GraphProcessor, build_satellite_processor_block) was developed by https://github.com/openclimatefix/graph_weather for weather forecasting applications. Here, setup is modified and used as part of the GATES model


author: Elena Fillola @elenafillo

"""

import torch
from model.layers.graph_net_block import GraphSatelliteProcessor
from model.layers.transformer_processor import MeshTransformerProcessor, PROCESSOR_TYPES


class SatelliteProcessor(torch.nn.Module):
    """Processor for latent graphD"""

    def __init__(
        self,
        input_dim: int = 256,
        edge_dim: int = 256,
        num_blocks: int = 9,
        hidden_dim_processor_node: int = 256,
        hidden_dim_processor_edge: int = 256,
        hidden_layers_processor_node: int = 2,
        hidden_layers_processor_edge: int = 2,
        mlp_norm_type: str = "LayerNorm",
        dropout: float=0,
        scatter: str="mean",disaggregated=False, attention=False,attention_mask=None, residuals: bool = False,
        processor_type: str = "gnn", mesh_offsets_km=None, transformer_heads: int = 4,
        transformer_mlp_ratio: float = 4.0, transformer_relative_bias: bool = True,
        transformer_grid_offsets_km=None
    ):
        """
        Latent graph processor

        Args:
            input_dim: Input dimension for the node
            edge_dim: Edge input dimension
            num_blocks: Number of message passing blocks
            hidden_dim_processor_node: Hidden dimension of the node processors
            hidden_dim_processor_edge: Hidden dimension of the edge processors
            hidden_layers_processor_node: Number of hidden layers in the node processors
            hidden_layers_processor_edge: Number of hidden layers in the edge processors
            mlp_norm_type: Type of norm for the MLPs
                one of 'LayerNorm', 'GraphNorm', 'InstanceNorm', 'BatchNorm', 'MessageNorm', or None
            residuals: if True each block's mesh-node update is residual (node_mlp output + previous
                node state) instead of replacing the state. Default False (previous behaviour).
            processor_type: "gnn" (default) = the message-passing blocks, as before. "transformer" =
                ``num_blocks`` blocks of global self-attention over the mesh nodes of each sample
                (model/layers/transformer_processor.py): the mesh edges and the arguments that
                describe the message passing (edge_dim, hidden_*_processor_*, scatter, residuals)
                are then not used, and ``input_dim`` is the width of the blocks.
            mesh_offsets_km: transformer only: [mesh nodes, 2] east / north offsets of the mesh
                nodes from the release point in km (``release_offsets_km``).
            transformer_heads, transformer_mlp_ratio, transformer_relative_bias: transformer only:
                attention heads (must divide ``input_dim``), width of each block's MLP as a multiple
                of ``input_dim``, and whether the attention gets a learned bias from the offset
                between two nodes.
            transformer_grid_offsets_km: transformer on a fixed grid only: [grid nodes, 2] offsets
                of the GRID nodes from the same point; ``forward`` then takes ``release_node``, the
                grid node of the release of every sample (model/layers/transformer_processor.py).
        """
        super().__init__()
        # Build the default graph
        # Take features from encoder and put into processor graph
        self.input_dim = input_dim
        if processor_type not in PROCESSOR_TYPES:
            raise ValueError(f"processor_type must be one of {list(PROCESSOR_TYPES)}, got {processor_type!r}")
        self.processor_type = processor_type
        if processor_type == "transformer":
            if attention or disaggregated:
                raise ValueError("processor_type 'transformer' replaces the message passing: it cannot be "
                                 "combined with attention=True or disaggregated=True")
            self.transformer = MeshTransformerProcessor(
                input_dim, num_blocks, mesh_offsets_km, heads=transformer_heads,
                mlp_ratio=transformer_mlp_ratio, dropout=dropout, relative_bias=transformer_relative_bias,
                grid_offsets_km=transformer_grid_offsets_km)
            return
        print("set up graph")
        self.graph_processor = GraphSatelliteProcessor(
            num_blocks,
            input_dim,
            edge_dim,
            hidden_dim_processor_node,
            hidden_dim_processor_edge,
            hidden_layers_processor_node,
            hidden_layers_processor_edge,
            mlp_norm_type, dropout=dropout, scatter=scatter, disaggregated=disaggregated, attention=attention,attention_mask=attention_mask, residuals=residuals
        )

    def forward(self, x: torch.Tensor, edge_index, edge_attr, batch=None, release_node=None) -> torch.Tensor:
        """
        Adds features to the encoding graph

        Args:
            x: Torch tensor containing node features
            edge_index: Connectivity of graph, of shape [2, Num edges] in COO format
            edge_attr: Edge attribues in [Num edges, Features] shape

        Returns:
            torch Tensor containing the values of the nodes of the graph
        """
        #print("processor", batch)
        #print(x.size(), edge_index.size())
        if getattr(self, "processor_type", "gnn") == "transformer":
            return self.transformer(x, batch, release_node)   # global attention: the mesh edges are not used
        out, _ = self.graph_processor(x, edge_index, edge_attr, batch)

        return out
