import torch


class GaugeOffset(torch.nn.Module):
    """Learned, x-independent per-particle offset g(t, N/n_ref[, T][, species fractions]) of the
    network energy.

    The diffusion model is trained by denoising score matching, which only sees grad_x of the
    energy -- the x-independent part of the network energy at each t is unconstrained and the
    network sets it arbitrarily. That offset never changes the score or the sampled
    distributions, but it enters the TI integrand <dU/dt> and makes it swing by orders of
    magnitude more than F itself. This module absorbs it: DiffusionNet subtracts
    N * g(...) from the network energy, and g is fit (by a separate regression loss on the
    detached network energy) to the mean per-particle network energy at each t, so the
    gauge-fixed network energy has ~zero mean over the noised data. It can be trained jointly
    (DiffusionNet gauge_offset=true) or, as in the paper, fitted after training on the frozen
    network with src/learn_gauge.py (fit.sigma_weighted=true).

    Inputs must never depend on particle positions -- that is what keeps the score unchanged.

    The last layer is zero-initialized, so at init the offset is exactly 0.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        num_layers: int = 2,
        n_ref: float = 216.0,
        use_temperature: bool = False,
        num_species: int = 1,
    ) -> None:
        super().__init__()
        self.n_ref = n_ref
        self.use_temperature = use_temperature
        self.num_species = num_species

        in_dim = 2 + int(use_temperature) + (num_species if num_species > 1 else 0)
        layers = []
        for i in range(num_layers):
            in_features = in_dim if i == 0 else hidden_dim
            layers += [torch.nn.Linear(in_features, hidden_dim), torch.nn.SiLU()]
        layers.append(torch.nn.Linear(hidden_dim, 1))
        self.mlp = torch.nn.Sequential(*layers)
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, t, num_particles, temperature=None, species_fractions=None):
        """Per-particle offset, shape (num_graphs,).

        :param t: diffusion time per graph, (num_graphs,)
        :param num_particles: particles per graph, (num_graphs,)
        :param temperature: per graph (num_graphs,) or scalar; only used if use_temperature
        :param species_fractions: (num_graphs, num_species); only used if num_species > 1
        """
        feats = [t, num_particles.to(t.dtype) / self.n_ref]
        if self.use_temperature:
            temperature = torch.as_tensor(temperature, dtype=t.dtype, device=t.device)
            feats.append(temperature.expand_as(t))
        if self.num_species > 1:
            feats.extend(species_fractions.to(t.dtype).unbind(-1))
        return self.mlp(torch.stack(feats, dim=-1)).squeeze(-1)
