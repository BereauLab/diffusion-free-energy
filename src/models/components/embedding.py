import torch
from torch import Tensor


class BesselEmbedding(torch.nn.Module):
    def __init__(self, num_radial: int, cutoff: float, no_envelope: bool = False):
        super().__init__()

        self.num_radial = num_radial
        self.inv_cutoff = 1 / cutoff
        self.norm_const = (2 * self.inv_cutoff) ** 0.5
        self.out_dim = num_radial

        self.envelope = Envelope()

        data = torch.pi * torch.arange(1, num_radial + 1)
        # Initialize frequencies at canonical positions
        self.frequencies = torch.nn.Parameter(
            data=data,
            requires_grad=True,
        )

        self.no_envelope = no_envelope

    def forward(self, edge_vec_norm):
        # calculate the norm of the distance vector
        x = edge_vec_norm

        x_scaled = x * self.inv_cutoff
        x_env = self.envelope(x_scaled)

        # Unlike the standard Bessel basis sin(f x)/x, no 1/x factor is applied
        # (avoids a singular gradient at x = 0).
        if self.no_envelope:
            return self.norm_const * torch.sin(
                x_scaled * self.frequencies
            )
        else:
            return (
                x_env * self.norm_const * torch.sin(x_scaled * self.frequencies)
            )


class Envelope(torch.nn.Module):
    """Envelope function which creates a smooth cutoff on the function value at x=1."""

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor):
        x_envelope = 0.5 * (1 + torch.cos(torch.pi * x))

        return torch.where(x < 1, x_envelope, torch.zeros_like(x_envelope))
