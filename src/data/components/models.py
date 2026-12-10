import torch


class Model:
    def __init__(self) -> None:
        pass

    def U_ij(self, r2, s, t=0.0):
        raise NotImplementedError

    def U_ij_row(self, r2_row, s_fixed, s_row, t=0.0):
        """Energy of one fixed particle (species s_fixed) against a row of
        others (pairwise-squared-distances r2_row, species s_row) -- the same
        physics as U_ij, just for a single row instead of the full (N,N)
        matrix. Used by mcmc_sampler.py's O(N) local-energy Metropolis
        shortcut, so it only ever needs to recompute the interactions
        involving the one particle that moved, instead of the whole system.
        Raises NotImplementedError by default -- mcmc_sampler.py catches this
        and falls back to the exact (but O(N^2)) full U_ij-based computation,
        so a model class not implementing this loses the speedup but never
        silently computes something wrong.
        """
        raise NotImplementedError

    def U_x(self, x, s):
        raise NotImplementedError


class LJModel(Model):
    sigma = 1 / 6
    eps = 0.4
    num_dim = 3

    def U_ij(self, r2, s, t=0.0):
        sr6 = (self.sigma**2 / (t * self.sigma**2.0 + r2)) ** 3
        U_ij = 4 * self.eps * (sr6**2 - sr6)
        return U_ij

    def U_ij_row(self, r2_row, s_fixed, s_row, t=0.0):
        # no species-dependence at all, so this is exactly U_ij's own formula
        # applied elementwise to the row instead of the full matrix
        sr6 = (self.sigma**2 / (t * self.sigma**2.0 + r2_row)) ** 3
        return 4 * self.eps * (sr6**2 - sr6)

    def U_x(self, x, s):
        return torch.tensor(0.0)


class LJMixtureModel(Model):
    def __init__(
        self,
        num_species=2,
        sigma=torch.tensor([[1 / 6, 1 / 6], [1 / 6, 1 / 6]]),
        eps=torch.tensor([[0.4, 0.7 * 0.4], [0.7 * 0.4, 0.4]]),
    ):
        self.num_species = num_species
        self.sigma = sigma
        self.eps = eps

    def U_ij(self, r2, s, t=0.0):
        # si/sj generalize to any number of leading batch dims: for a single graph
        # (r2 shape (N,N), s shape (N,)) this reproduces s.view(N,1)/s.view(1,N)
        # exactly; for a batched call (r2 shape (B,N,N), s shape (B,N)) it correctly
        # gives (B,N,1)/(B,1,N) instead of misreading B as N.
        device = r2.device
        dtype = r2.dtype

        sigma_mat = self.sigma.to(device=device, dtype=dtype)
        eps_mat = self.eps.to(device=device, dtype=dtype)

        s = s.long()
        si = s.unsqueeze(-1)
        sj = s.unsqueeze(-2)
        sigma_ij = sigma_mat[si, sj]
        eps_ij = eps_mat[si, sj]

        sigma2 = sigma_ij**2
        denom = t * sigma2 + r2
        sr6 = (sigma2 / denom) ** 3
        U_ij = 4 * eps_ij * (sr6**2 - sr6)

        return U_ij

    def U_ij_row(self, r2_row, s_fixed, s_row, t=0.0):
        # same formula as U_ij, just indexing sigma_mat/eps_mat with one fixed
        # species against the row's species instead of building the full
        # (N,N) si/sj grid -- keep in sync with U_ij above if this changes.
        # s_fixed.unsqueeze(-1) generalizes the same way U_ij's si/sj do: for a
        # single chain (s_fixed a 0-d scalar, s_row shape (N,)) this broadcasts
        # to (N,); for a batch (s_fixed shape (B,), s_row shape (B,N)) it
        # broadcasts to (B,N), so this one implementation covers both the
        # single-chain and batched-chain callers in mcmc_sampler.py.
        device = r2_row.device
        dtype = r2_row.dtype

        sigma_mat = self.sigma.to(device=device, dtype=dtype)
        eps_mat = self.eps.to(device=device, dtype=dtype)

        s_fixed = s_fixed.long().unsqueeze(-1)
        s_row = s_row.long()
        sigma_ij = sigma_mat[s_fixed, s_row]
        eps_ij = eps_mat[s_fixed, s_row]

        sigma2 = sigma_ij**2
        denom = t * sigma2 + r2_row
        sr6 = (sigma2 / denom) ** 3
        return 4 * eps_ij * (sr6**2 - sr6)

    def U_x(self, x, s):
        return torch.tensor(0.0)


class LJMixtureModelTruncated(Model):
    def __init__(
        self,
        num_species=2,
        sigma=torch.tensor([[1 / 6, 1 / 6], [1 / 6, 1 / 6]]),
        eps=torch.tensor([[0.4, 0.7 * 0.4], [0.7 * 0.4, 0.4]]),
        truncation_distance=3.0 * (1 / 6),
    ):
        self.num_species = num_species
        self.sigma = sigma
        self.eps = eps
        self.truncation_distance = truncation_distance

    def U_ij(self, r2, s, t=0.0):
        # see LJMixtureModel.U_ij's comment: unsqueeze(-1)/unsqueeze(-2) generalize to
        # an optional leading batch dimension without changing the single-graph result.
        device = r2.device
        dtype = r2.dtype

        sigma_mat = self.sigma.to(device=device, dtype=dtype)
        eps_mat = self.eps.to(device=device, dtype=dtype)

        s = s.long()
        si = s.unsqueeze(-1)
        sj = s.unsqueeze(-2)
        sigma_ij = sigma_mat[si, sj]
        eps_ij = eps_mat[si, sj]

        sigma2 = sigma_ij**2
        denom = t * sigma2 + r2
        sr6 = (sigma2 / denom) ** 3
        U_ij = 4 * eps_ij * (sr6**2 - sr6)

        truncation_distance2 = self.truncation_distance**2
        U_ij = torch.where(
            r2 < truncation_distance2, U_ij, torch.tensor(0.0, device=device, dtype=dtype)
        )

        return U_ij

    def U_ij_row(self, r2_row, s_fixed, s_row, t=0.0):
        # same as LJMixtureModel.U_ij_row plus this class's truncation --
        # keep in sync with U_ij above if either changes
        device = r2_row.device
        dtype = r2_row.dtype

        sigma_mat = self.sigma.to(device=device, dtype=dtype)
        eps_mat = self.eps.to(device=device, dtype=dtype)

        s_fixed = s_fixed.long().unsqueeze(-1)
        s_row = s_row.long()
        sigma_ij = sigma_mat[s_fixed, s_row]
        eps_ij = eps_mat[s_fixed, s_row]

        sigma2 = sigma_ij**2
        denom = t * sigma2 + r2_row
        sr6 = (sigma2 / denom) ** 3
        U_ij_row = 4 * eps_ij * (sr6**2 - sr6)

        truncation_distance2 = self.truncation_distance**2
        return torch.where(
            r2_row < truncation_distance2, U_ij_row, torch.tensor(0.0, device=device, dtype=dtype)
        )

    def U_x(self, x, s):
        return torch.tensor(0.0)

