import torch
from torch_geometric.nn import EdgeConv, MessagePassing, global_add_pool
from torch_geometric.utils import add_self_loops, softmax
from torchvision.ops import MLP

from src.models.components.embedding import BesselEmbedding, Envelope
from src.utils.periodicity import (
    periodic_radius_graph_batch,
    torus_relative_vector,
)


class EnergyNetAlternativeV2(torch.nn.Module):
    def __init__(
        self,
        edge_dim,
        node_dim,
        num_layers=3,
        cutoff=2 / 6,
        out_hidden_layers=[64, 64],
        edge_readout=False,
        smooth_cutoff=False,
        include_temperature=False,
        num_species=1,
        max_num_neighbors=None,
        time_embedding="bessel",
        time_mlp_hidden=32,
    ):
        super().__init__()
        self.edge_dim = edge_dim
        self.node_dim = node_dim
        self.num_layers = num_layers
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors

        self.input_lin_vec = torch.nn.Linear(1, edge_dim, bias=False)

        # time embedding -> initial node scalars
        #   "bessel": 16 sinusoids sin(f_k t) with learnable frequencies (default); can introduce
        #             high-frequency ripples in the t-dependence and hence in the TI integrand.
        #   "mlp":    small SiLU MLP on t (smooth, low-frequency biased)
        #   "linear": a single linear map of t (used in the paper)
        self.time_embedding_type = time_embedding
        if time_embedding == "bessel":
            self.time_embedding = BesselEmbedding(num_radial=16, cutoff=1.0, no_envelope=True)
            self.time_lin = torch.nn.Linear(16, node_dim, bias=False)
        elif time_embedding == "mlp":
            self.time_mlp = torch.nn.Sequential(
                torch.nn.Linear(1, time_mlp_hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(time_mlp_hidden, time_mlp_hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(time_mlp_hidden, node_dim),
            )
        elif time_embedding == "linear":
            self.time_mlp = torch.nn.Linear(1, node_dim)
        else:
            raise ValueError(f"unknown time_embedding {time_embedding!r} (bessel, mlp, linear)")

        # radial embedding
        self.radial_embedding = BesselEmbedding(num_radial=16, cutoff=cutoff)
        self.radial_lin = torch.nn.Linear(16, edge_dim, bias=False)

        self.module_list = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.module_list.append(
                EnergyNetAlternativeLayerV2(
                    edge_dim, node_dim, cutoff, smooth_cutoff=smooth_cutoff
                )
            )

        self.out_hidden_layers = out_hidden_layers
        if self.out_hidden_layers is not None:
            self.out_mlp = MLP(node_dim, [*out_hidden_layers, 1], activation_layer=torch.nn.SiLU)

        self.edge_readout = edge_readout

        self.include_temperature = include_temperature
        if self.include_temperature:
            self.temperature_embedding = torch.nn.Linear(1, node_dim, bias=False)

        self.num_species = num_species
        if num_species > 1:
            self.species_embedding = torch.nn.Embedding(num_species, node_dim, sparse=False)

    def embed_time(self, time):
        """Initial node scalars from diffusion time: (num_nodes, 1) -> (num_nodes, node_dim)."""
        # fallback to "bessel" for models without the attribute
        if getattr(self, "time_embedding_type", "bessel") == "bessel":
            return self.time_lin(self.time_embedding(time))
        return self.time_mlp(time)

    def forward(self, pos, species, batch, time, temperature=None):
        # calculate edge_index and add self loops
        edge_index = periodic_radius_graph_batch(
            pos, self.cutoff, batch, max_num_neighbors=self.max_num_neighbors if hasattr(self, "max_num_neighbors") else None
        )
        edge_index, _ = add_self_loops(edge_index, num_nodes=pos.size(0))

        edge_vec = torus_relative_vector(
            pos[edge_index[1]], pos[edge_index[0]]
        )  # shape [num_edges, 3]

        # Node features
        scalar_node_features = self.embed_time(time)
        vector_node_features = torch.zeros(pos.size(0), 3, self.node_dim).to(pos.device)

        # embed species
        if self.num_species > 1:
            scalar_node_features += self.species_embedding(species)

        if hasattr(self, "include_temperature") and self.include_temperature:
            assert (
                temperature is not None
            ), "If include_temperature is True, temperature must be provided"
            emb_temperature = self.temperature_embedding(temperature[batch].unsqueeze(-1))
            scalar_node_features = scalar_node_features + emb_temperature

        # edge features
        radial_embedding = self.radial_embedding(edge_vec.norm(dim=-1, keepdim=True))
        scalar_edge_features = self.radial_lin(radial_embedding)
        vector_edge_features = self.input_lin_vec(edge_vec.unsqueeze(-1))

        for layer in self.module_list:
            (
                d_scalar_node_features,
                d_vector_node_features,
                d_scalar_edge_features,
                d_vector_edge_features,
            ) = layer(
                scalar_node_features,
                vector_node_features,
                scalar_edge_features,
                vector_edge_features,
                edge_index,
                edge_vec,
            )

            scalar_node_features = scalar_node_features + d_scalar_node_features
            vector_node_features = vector_node_features + d_vector_node_features
            scalar_edge_features = scalar_edge_features + d_scalar_edge_features
            vector_edge_features = vector_edge_features + d_vector_edge_features

        if self.edge_readout:
            edge_batch = batch[edge_index[0]]
            energy = global_add_pool(
                scalar_edge_features.sum(dim=-1), edge_batch, size=edge_batch[-1] + 1
            )
            return energy

        if self.out_hidden_layers is None:
            energy = global_add_pool(scalar_node_features.sum(dim=-1), batch, size=batch[-1] + 1)
        else:
            out_mlp = self.out_mlp(scalar_node_features)
            energy = global_add_pool(out_mlp, batch, size=batch[-1] + 1).squeeze(-1)

        return energy


class EnergyNetAlternativeLayerV2(MessagePassing):
    def __init__(
        self,
        edge_dim,
        node_dim,
        cutoff,
        hidden_dim=[128],
        edge_scalar_hidden_dim=64,
        smooth_cutoff=False,
    ):
        super().__init__(aggr="add")
        self.edge_dim = edge_dim
        self._node_dim = node_dim  # you can not use self.node_dim here, because it is used by the MessagePassing class
        self.cutoff = cutoff
        self.smooth_cutoff = smooth_cutoff

        self.lin_edge_scalar = torch.nn.Linear(
            node_dim * 2 + edge_dim * 2, edge_scalar_hidden_dim, bias=True
        )
        self.lin_edge_vec = torch.nn.Linear(node_dim * 2 + edge_dim, edge_dim, bias=False)

        self.edge_mlp = MLP(
            edge_scalar_hidden_dim,
            [*hidden_dim, node_dim * 2 + edge_dim + edge_scalar_hidden_dim],
            activation_layer=torch.nn.SiLU,
        )

        self.aggr_lin_scalar = torch.nn.Linear(
            node_dim + edge_scalar_hidden_dim, node_dim, bias=True
        )
        self.aggr_lin_vec = torch.nn.Linear(node_dim + edge_dim, node_dim, bias=False)

        self.scalar_mlp = MLP(node_dim, [*hidden_dim, node_dim], activation_layer=torch.nn.SiLU)
        self.lin_edge_scalar_out = torch.nn.Linear(edge_scalar_hidden_dim, edge_dim, bias=False)

    def forward(self, node_scalar, node_vec, edge_scalar, edge_vec, edge_index, real_edge_vec):
        # node_features of sending and receiving node
        node_scalar_i = node_scalar[edge_index[1]]
        node_scalar_j = node_scalar[edge_index[0]]

        node_vec_i = node_vec[edge_index[1]]
        node_vec_j = node_vec[edge_index[0]]

        # update edge features
        edge_vec = self.lin_edge_vec(torch.cat([node_vec_i, node_vec_j, edge_vec], dim=-1))
        edge_scalar = self.lin_edge_scalar(
            torch.cat(
                [
                    node_scalar_i,
                    node_scalar_j,
                    edge_scalar,
                    (edge_vec * edge_vec).sum(dim=-2, keepdim=False),
                ],
                dim=-1,
            )
        )

        aggregated = self.propagate(
            edge_index,
            node_scalar_send=node_scalar_j,
            node_vec_send=node_vec_j,
            edge_scalar=edge_scalar,
            edge_vec=edge_vec,
            real_edge_vec=real_edge_vec,
            size=(node_scalar.size(0), node_scalar.size(0)),
        )

        g_node_vec = aggregated[:, : self._node_dim * 3].reshape(-1, 3, self._node_dim)
        g_node_scalar = aggregated[:, self._node_dim * 3 :]

        node_scalar = self.scalar_mlp(g_node_scalar)
        edge_scalar = self.lin_edge_scalar_out(edge_scalar)

        return node_scalar, g_node_vec, edge_scalar, edge_vec

    def message(self, node_scalar_send, node_vec_send, edge_vec, edge_scalar, real_edge_vec):
        # vectors first
        factors = self.edge_mlp(edge_scalar)

        vec_factors = factors[:, : (self.edge_dim + self._node_dim)]
        scalar_factors = factors[:, (self.edge_dim + self._node_dim) :]

        _edge_vec = torch.cat([edge_vec, node_vec_send], dim=-1) * vec_factors.unsqueeze(-2)

        _edge_scalar = torch.cat([edge_scalar, node_scalar_send], dim=-1) * scalar_factors

        node_vec = self.aggr_lin_vec(_edge_vec)
        node_scalar = self.aggr_lin_scalar(_edge_scalar)

        out = torch.cat([node_vec.reshape(-1, self._node_dim * 3), node_scalar], dim=-1)

        # smooth cutoff
        if self.smooth_cutoff:
            norm_edge_vec = real_edge_vec.norm(dim=-1)
            envelope_factor = 0.5 * (torch.cos((norm_edge_vec / self.cutoff) ** 2 * torch.pi) + 1)
            out = out * envelope_factor.unsqueeze(-1)

        return out

