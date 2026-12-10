import math

import torch
from torchvision.ops import MLP
from itertools import permutations


class ExcessFreeEnergyModel(torch.nn.Module):

    def __init__(self, num_species, volume, hidden_channels=[1024], dropout=0.0, symmetric_density=False) -> None:
        super().__init__()
        self.mlp = MLP(
            in_channels=num_species + 1,
            hidden_channels=hidden_channels + [1],
            activation_layer=torch.nn.GELU,
            dropout=dropout,
        )
        self.volume = volume
        self.num_species = num_species
        self.symmetric_density = symmetric_density
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tmp_input = torch.zeros_like(x)
        tmp_input[:, -1] = x[:, -1]
        if hasattr(self, "symmetric_density") and self.symmetric_density:
            # swap the densities and average the outputs
            # generate all permutations of the densities
            perms = list(permutations(range(self.num_species)))
            out_sum = 0.0
            for perm in perms:
                x_perm = x.clone()
                x_perm[:, :self.num_species] = x[:, list(perm)]
                out_sum += self.mlp(x_perm)
            out = (out_sum / len(perms) - self.mlp(tmp_input)) / self.volume
        else:
            out = (self.mlp(x) - self.mlp(tmp_input)) / self.volume
        return out
    
    def excess_free_energy(self, rho: torch.Tensor, T: torch.Tensor):
        # Compute the excess free energy using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        nn_input = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        excess_free_energy_per_volume = self(nn_input).squeeze(-1)
        return excess_free_energy_per_volume * self.volume
    
    def free_energy_eval(self, rho, T):
        # Compute the free energy using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        nn_input = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        excess_free_energy_per_volume = self(nn_input).squeeze(-1)

        # calculate the ideal free energy for mixture, i.e. sum_i rho_i * T * (log(rho_i * C^d) - 1)
        h = 1e-4
        d = 3

        C = h / torch.sqrt(2 * torch.pi * T.unsqueeze(-1))

        ideal_free_energy = (rho * T.unsqueeze(-1) * (torch.log(rho * C**d) - 1)).sum(dim=-1)

        free_energy = ideal_free_energy + excess_free_energy_per_volume

        return free_energy

    def chem_potential(self, rho: torch.Tensor, T: torch.Tensor):
        # Compute the chemical potential using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]
        return df_d_rho
    
    def pressure(self, rho: torch.Tensor, T: torch.Tensor):
        # calculate the derivative of the free energy with respect to both densities
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]

        return (rho * df_d_rho).sum(dim=-1) - free_energy

    def internal_energy(self, rho: torch.Tensor, T: torch.Tensor):
        # Compute the internal energy using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        T.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)

        df_d_T = torch.autograd.grad(free_energy.sum(), T, create_graph=True)[0]
        internal_energy_per_particle = free_energy - T * df_d_T

        return internal_energy_per_particle * self.volume

    def isochoric_heat_capacity(self, rho: torch.Tensor, T: torch.Tensor):
        # isochoric heat capacity Cv = -T V d^2f/dT^2
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        T.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)

        df_d_T = torch.autograd.grad(free_energy.sum(), T, create_graph=True)[0]
        df2_d_T2 = torch.autograd.grad(df_d_T.sum(), T, create_graph=True)[0]

        return -T * df2_d_T2 * self.volume

    def thermal_pressure_coefficient(self, rho: torch.Tensor, T: torch.Tensor):
        # (dP/dT)_rho -- differentiate this model's own pressure() output w.r.t. T at
        # fixed rho. pressure() already builds its rho-gradient with create_graph=True,
        # so this correctly picks up the mixed d^2F/(drho dT) contribution too, not
        # just the explicit T-dependence.
        T.requires_grad_(True)
        P = self.pressure(rho, T)
        dP_dT = torch.autograd.grad(P.sum(), T, create_graph=True)[0]
        return dP_dT

    def df2_d_rho2(self, rho: torch.Tensor, T: torch.Tensor):
        # second density derivative of f (per species, summed over the second index)
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]
        df2_d_rho2 = torch.autograd.grad(df_d_rho.sum(), rho, create_graph=True)[0]

        return df2_d_rho2

    def entropy(self, rho: torch.Tensor, T: torch.Tensor):
        raise NotImplementedError("Entropy is not implemented for this model.")


class ExcessFreeEnergyGPModel(torch.nn.Module):
    """Gaussian Process model for the excess free energy density.

    Same public interface as ExcessFreeEnergyModel (forward/excess_free_energy/
    free_energy_eval/pressure/internal_energy/...); no config for it is shipped and it
    is not used in the paper. Unlike the MLP models, exact GP prediction needs the
    training data itself, so call `fit(X_train, Y_train)` once training data is
    available, before evaluating forward()/pressure()/etc.
    """

    def __init__(self, num_species, volume, noise=1e-3, jitter=1e-4, symmetric_density=False) -> None:
        super().__init__()
        self.volume = volume
        self.num_species = num_species
        self.jitter = jitter
        # symmetric_density: GP invariant under exchanging the species densities (symmetric mixtures), via the
        # kernel averaged over all species permutations with one shared lengthscale for all densities. The
        # posterior mean and every (co)variance are then exactly symmetric. False (default): plain ARD kernel.
        self.symmetric_density = symmetric_density

        input_dim = num_species + 1

        # ARD squared-exponential kernel hyperparameters, log-parameterized to
        # keep them positive during marginal-likelihood optimization
        self.log_lengthscale = torch.nn.Parameter(torch.zeros(input_dim))
        self.log_outputscale = torch.nn.Parameter(torch.tensor(0.0))
        self.log_noise = torch.nn.Parameter(torch.log(torch.tensor(float(noise))))

        # training data + cached Cholesky factor, set by fit(); empty until then.
        # Registered as buffers so they move with .to(device) and are captured by
        # torch.save of the whole module, same as the MLP models' weights.
        self.register_buffer("X_train", torch.zeros(0, input_dim))
        self.register_buffer("Y_train", torch.zeros(0, 1))
        self.register_buffer("_L", torch.zeros(0, 0))
        self.register_buffer("_alpha", torch.zeros(0, 1))

    def _is_symmetric(self) -> bool:
        # missing attribute -> plain (non-symmetric) kernel
        return bool(getattr(self, "symmetric_density", False)) and self.num_species > 1

    def _lengthscale(self) -> torch.Tensor:
        """ARD lengthscales; for a symmetric GP all species densities share the first one (needed for the
        permutation invariance of the kernel). For a plain GP this is exactly exp(log_lengthscale)."""
        lengthscale = torch.exp(self.log_lengthscale)
        if self._is_symmetric():
            S = self.num_species
            lengthscale = torch.cat([lengthscale[:1].expand(S), lengthscale[S:]])
        return lengthscale

    def _species_permutations(self):
        """Index orders of the input columns, one per species permutation (only the identity for a plain GP)."""
        D = self.num_species + 1
        if not self._is_symmetric():
            return [list(range(D))]
        return [list(p) + list(range(self.num_species, D)) for p in permutations(range(self.num_species))]

    def _kernel(self, X1: torch.Tensor, X2: torch.Tensor) -> torch.Tensor:
        lengthscale = self._lengthscale()
        if self._is_symmetric():
            # k_s(x, y) = mean over species permutations P of k(x, P y)
            out = 0.0
            perms = self._species_permutations()
            X1s = X1 / lengthscale
            for idx in perms:
                X2s = X2[:, idx] / lengthscale
                sq_dist = (X1s.unsqueeze(1) - X2s.unsqueeze(0)).pow(2).sum(-1)
                out = out + torch.exp(-0.5 * sq_dist)
            return torch.exp(self.log_outputscale) * out / len(perms)
        X1s = X1 / lengthscale
        X2s = X2 / lengthscale
        sq_dist = (X1s.unsqueeze(1) - X2s.unsqueeze(0)).pow(2).sum(-1)
        return torch.exp(self.log_outputscale) * torch.exp(-0.5 * sq_dist)

    def _noise_diag(self) -> torch.Tensor:
        # floor the noise variance so the optimizer can't drive it toward zero and
        # make the kernel matrix numerically singular (e.g. from closely-spaced points
        # combined with a large learned lengthscale)
        return torch.exp(self.log_noise).clamp(min=1e-4) + self.jitter

    def fit(
        self,
        X_train: torch.Tensor,
        Y_train: torch.Tensor,
        lr: float = 0.05,
        n_iter: int = 500,
        verbose: bool = True,
    ) -> None:
        """Fit kernel hyperparameters by maximizing the log marginal likelihood,
        then cache the Cholesky factor of the training kernel matrix for fast,
        exact posterior-mean prediction."""
        self.X_train = X_train.detach().to(self.log_lengthscale.device)
        self.Y_train = Y_train.detach().view(-1, 1).to(self.log_lengthscale.device)

        n = self.X_train.shape[0]
        eye_n = torch.eye(n, device=self.X_train.device)

        optimizer = torch.optim.Adam(
            [self.log_lengthscale, self.log_outputscale, self.log_noise], lr=lr
        )

        consecutive_failures = 0
        max_consecutive_failures = 20

        # last set of hyperparameters known to give a numerically PD kernel matrix.
        # Updated only after a successful Cholesky factorization, right before that
        # iteration's gradient step is applied -- NOT after optimizer.step(), since
        # the post-step parameters are exactly what a subsequent failure would be
        # reacting to and haven't been validated yet.
        last_good_state = (
            self.log_lengthscale.detach().clone(),
            self.log_outputscale.detach().clone(),
            self.log_noise.detach().clone(),
        )

        for i in range(n_iter):
            optimizer.zero_grad()
            try:
                K = self._kernel(self.X_train, self.X_train) + self._noise_diag() * eye_n
                L = torch.linalg.cholesky(K)
            except RuntimeError as err:
                if "positive-definite" not in str(err):
                    raise
                # Adam can overshoot into a numerically singular regime once it's
                # near a sharp optimum, especially with a constant, un-decayed lr.
                # The current parameters (the result of the previous iteration's
                # step) are the ones that just failed, so reverting to them would
                # be a no-op -- roll back to the last validated point instead and
                # shrink the learning rate so the retried step is smaller.
                consecutive_failures += 1
                with torch.no_grad():
                    self.log_lengthscale.copy_(last_good_state[0])
                    self.log_outputscale.copy_(last_good_state[1])
                    self.log_noise.copy_(last_good_state[2])
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
                if verbose:
                    print(
                        f"  GP fit iter {i}/{n_iter}: kernel matrix became singular, "
                        f"reverted step and halved lr to {optimizer.param_groups[0]['lr']:.2e}"
                    )
                if consecutive_failures >= max_consecutive_failures:
                    # reverting keeps landing back on a singular (or ~singular) point --
                    # this isn't a step-size problem, so shrinking lr further won't help.
                    # Stop optimizing early and keep whatever the last accepted
                    # hyperparameters were (the final caching step below still runs).
                    print(
                        f"  GP fit: {max_consecutive_failures} consecutive singular-kernel "
                        f"failures, stopping optimization early at iter {i}."
                    )
                    break
                continue

            consecutive_failures = 0
            last_good_state = (
                self.log_lengthscale.detach().clone(),
                self.log_outputscale.detach().clone(),
                self.log_noise.detach().clone(),
            )
            alpha = torch.cholesky_solve(self.Y_train, L)
            nll = (
                0.5 * (self.Y_train.transpose(0, 1) @ alpha).squeeze()
                + torch.log(torch.diagonal(L)).sum()
                + 0.5 * n * math.log(2 * math.pi)
            )
            nll.backward()
            optimizer.step()
            if verbose and (i % 50 == 0 or i == n_iter - 1):
                print(f"  GP fit iter {i}/{n_iter}: nll={nll.item():.4f}")

        with torch.no_grad():
            K = self._kernel(self.X_train, self.X_train) + self._noise_diag() * eye_n
            try:
                self._L = torch.linalg.cholesky(K)
            except RuntimeError as err:
                if "positive-definite" not in str(err):
                    raise
                raise RuntimeError(
                    "GP fit() ended with hyperparameters that make the kernel matrix "
                    "numerically singular (lengthscale="
                    f"{self._lengthscale().tolist()}, "
                    f"outputscale={torch.exp(self.log_outputscale).item():.3e}, "
                    f"noise={torch.exp(self.log_noise).item():.3e}). This shouldn't happen "
                    "from the default initialization -- if you passed a custom starting "
                    "point, it may already be in an unstable regime that no step size can "
                    "escape from."
                ) from err
            self._alpha = torch.cholesky_solve(self.Y_train, self._L)

    def _gp_mean(self, x: torch.Tensor) -> torch.Tensor:
        if self.X_train.shape[0] == 0:
            raise RuntimeError("ExcessFreeEnergyGPModel has no training data -- call fit() first.")
        k_star = self._kernel(x, self.X_train)
        return k_star @ self._alpha

    def _gp_mean_var(self, x: torch.Tensor) -> torch.Tensor:
        """Posterior variance of the RAW GP (before the zero-density boundary
        subtraction) at query points x -- standard exact-GP predictive variance
        `k(x,x) - v^T v` with `v = L^{-1} k(x, X_train)^T`."""
        if self.X_train.shape[0] == 0:
            raise RuntimeError("ExcessFreeEnergyGPModel has no training data -- call fit() first.")
        k_star = self._kernel(x, self.X_train)  # (batch, n_train)
        v = torch.linalg.solve_triangular(self._L, k_star.transpose(0, 1), upper=False)  # (n_train, batch)
        if self._is_symmetric():
            k_xx = self._kernel_deriv(x, x, (0,) * x.shape[-1], (0,) * x.shape[-1])   # k_s(x, x) depends on x
        else:
            k_xx = torch.exp(self.log_outputscale)  # RBF kernel(x,x) is constant
        var = k_xx - (v**2).sum(dim=0)
        return var.clamp(min=0.0)

    def _gp_cross_cov(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Posterior covariance between the RAW GP at paired points x1[i], x2[i]
        (x1 and x2 must have the same batch size)."""
        if self.X_train.shape[0] == 0:
            raise RuntimeError("ExcessFreeEnergyGPModel has no training data -- call fit() first.")
        k_star1 = self._kernel(x1, self.X_train)
        k_star2 = self._kernel(x2, self.X_train)
        v1 = torch.linalg.solve_triangular(self._L, k_star1.transpose(0, 1), upper=False)
        v2 = torch.linalg.solve_triangular(self._L, k_star2.transpose(0, 1), upper=False)
        k_12 = self._kernel(x1, x2).diagonal()  # pairwise, not the full cross matrix
        return k_12 - (v1 * v2).sum(dim=0)

    def forward_with_std(self, x: torch.Tensor):
        """Like forward(), but also returns the posterior std of the excess free
        energy density, correctly propagated through the zero-density boundary
        subtraction `_gp_mean(x) - _gp_mean(tmp_input)` (these two terms are
        correlated under the same GP posterior, so the variance of the
        difference needs the cross-covariance term, not just var(x) + var(tmp)).
        Returns (mean, std), each shape (batch,).
        """
        tmp_input = torch.zeros_like(x)
        tmp_input[:, -1] = x[:, -1]

        mean = (self._gp_mean(x) - self._gp_mean(tmp_input)).squeeze(-1)

        var_x = self._gp_mean_var(x)
        var_tmp = self._gp_mean_var(tmp_input)
        cov_x_tmp = self._gp_cross_cov(x, tmp_input)
        var_diff = (var_x + var_tmp - 2 * cov_x_tmp).clamp(min=0.0)

        return mean.to(x.dtype), torch.sqrt(var_diff).to(x.dtype)

    def excess_free_energy_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """Like excess_free_energy(), but also returns its posterior std (same
        volume-multiplied scale). Returns (mean, std)."""
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        nn_input = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        mean, std = self.forward_with_std(nn_input)
        return mean * self.volume, std * self.volume

    # ---- derivative-GP machinery, for propagating uncertainty through pressure/internal_energy ----
    #
    # Differentiation is a linear operator, so the derivative of a GP is itself a (jointly
    # Gaussian) GP: any set of {value, first-derivative} functionals of the same GP, evaluated
    # at any points, has a well-defined joint Gaussian distribution. `_prior_cov`/`_k_star_deriv`/
    # `_posterior_cov` below implement that for this class's ARD squared-exponential kernel;
    # `pressure_with_std`/`internal_energy_with_std` then just read off the variance of the
    # specific linear combination of {value, d/drho, d/dT} that those quantities are built from
    # (e.g. pressure = rho*df/drho - f), the same way you'd propagate error through any formula
    # built from correlated Gaussian-distributed terms. The closed forms below are for
    # num_species=1 (a single density dimension, index 0); mixtures use the general derivative
    # functionals further down (_pressure_with_std_generic / _internal_energy_with_std_generic).

    def _prior_cov(self, x1: torch.Tensor, x2: torch.Tensor, d1=None, d2=None) -> torch.Tensor:
        """Prior covariance between functional L1 (kernel value if d1 is None, else
        d/dx1_{d1}) at x1[i] and L2 (value if d2 is None, else d/dx2_{d2}) at x2[i],
        evaluated pairwise. Standard ARD-RBF value/gradient/mixed-second-derivative
        kernel formulas."""
        if self._is_symmetric():
            D = x1.shape[-1]
            idx = lambda d: tuple(1 if j == d else 0 for j in range(D))
            return self._kernel_deriv(x1, x2, idx(d1), idx(d2))
        lengthscale = torch.exp(self.log_lengthscale)
        outputscale = torch.exp(self.log_outputscale)
        diff = (x1 - x2) / lengthscale**2  # (batch, dim)
        sqdist = ((x1 - x2) ** 2 / lengthscale**2).sum(-1)
        k = outputscale * torch.exp(-0.5 * sqdist)  # (batch,)

        if d1 is None and d2 is None:
            return k
        if d1 is not None and d2 is None:
            return -diff[:, d1] * k
        if d1 is None and d2 is not None:
            return diff[:, d2] * k
        delta = 1.0 if d1 == d2 else 0.0
        return (delta / lengthscale[d1] ** 2 - diff[:, d1] * diff[:, d2]) * k

    def _k_star_deriv(self, x: torch.Tensor, d=None) -> torch.Tensor:
        """k(x, X_train) if d is None, else d/dx_d k(x, X_train) -- shape (batch, n_train)."""
        if self._is_symmetric():
            D = x.shape[-1]
            a = tuple(1 if j == d else 0 for j in range(D))
            return self._kernel_deriv(x.unsqueeze(1), self.X_train.unsqueeze(0), a, (0,) * D)
        lengthscale = torch.exp(self.log_lengthscale)
        outputscale = torch.exp(self.log_outputscale)
        Xs = x / lengthscale
        Xts = self.X_train / lengthscale
        sqdist = (Xs.unsqueeze(1) - Xts.unsqueeze(0)).pow(2).sum(-1)  # (batch, n_train)
        k = outputscale * torch.exp(-0.5 * sqdist)
        if d is None:
            return k
        diff_d = (x[:, d : d + 1] - self.X_train[:, d].unsqueeze(0)) / lengthscale[d] ** 2
        return -diff_d * k

    def _functional_mean(self, x: torch.Tensor, d=None) -> torch.Tensor:
        """Posterior mean of the value (d=None) or d/dx_d derivative functional at x."""
        return (self._k_star_deriv(x, d) @ self._alpha).squeeze(-1)

    def _posterior_cov(self, x1: torch.Tensor, x2: torch.Tensor, d1=None, d2=None) -> torch.Tensor:
        """Posterior covariance between functional L1 at x1[i] and L2 at x2[i]
        (value if d=None, else d/dx_d), i.e. the prior covariance minus the
        standard GP conditioning correction."""
        if self.X_train.shape[0] == 0:
            raise RuntimeError("ExcessFreeEnergyGPModel has no training data -- call fit() first.")
        prior = self._prior_cov(x1, x2, d1, d2)
        k_star1 = self._k_star_deriv(x1, d1)
        k_star2 = self._k_star_deriv(x2, d2)
        v1 = torch.linalg.solve_triangular(self._L, k_star1.transpose(0, 1), upper=False)
        v2 = torch.linalg.solve_triangular(self._L, k_star2.transpose(0, 1), upper=False)
        return prior - (v1 * v2).sum(dim=0)

    def pressure_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """Like pressure(), but also returns its posterior std. The ideal-gas part
        of pressure is an exact analytic term (no model uncertainty); only the
        excess part `rho*d(excess)/drho - excess` carries GP uncertainty, and
        since the zero-density reference point doesn't depend on rho at all,
        d(excess)/drho = d/drho[gp_mean(x)] exactly (the reference term drops out).
        Returns (mean, std)."""
        if self.num_species > 1:
            return self._pressure_with_std_generic(rho, T)
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho_flat = rho.squeeze(-1)
        x = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        tmp = torch.zeros_like(x)
        tmp[:, -1] = x[:, -1]

        mean = self.pressure(rho.clone().requires_grad_(True), T.clone().requires_grad_(True))

        var_dA = self._posterior_cov(x, x, 0, 0)
        var_A = self._posterior_cov(x, x, None, None)
        var_B = self._posterior_cov(tmp, tmp, None, None)
        cov_dA_A = self._posterior_cov(x, x, 0, None)
        cov_dA_B = self._posterior_cov(x, tmp, 0, None)
        cov_A_B = self._posterior_cov(x, tmp, None, None)

        var = (
            rho_flat**2 * var_dA
            + var_A
            + var_B
            - 2 * rho_flat * cov_dA_A
            + 2 * rho_flat * cov_dA_B
            - 2 * cov_A_B
        ).clamp(min=0.0)

        return mean, torch.sqrt(var).to(mean.dtype)

    def internal_energy_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """Like internal_energy(), but also returns its posterior std. As with
        pressure, only the excess part `excess - T*d(excess)/dT` carries GP
        uncertainty; unlike the density case, the zero-density reference point
        DOES depend on T, so its T-derivative doesn't drop out.
        Returns (mean, std)."""
        if self.num_species > 1:
            return self._internal_energy_with_std_generic(rho, T)
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        T_flat = T
        x = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        tmp = torch.zeros_like(x)
        tmp[:, -1] = x[:, -1]
        T_dim = x.shape[-1] - 1

        mean = self.internal_energy(rho.clone().requires_grad_(True), T.clone().requires_grad_(True))

        var_A = self._posterior_cov(x, x, None, None)
        var_B = self._posterior_cov(tmp, tmp, None, None)
        var_dA = self._posterior_cov(x, x, T_dim, T_dim)
        var_dB = self._posterior_cov(tmp, tmp, T_dim, T_dim)
        cov_A_B = self._posterior_cov(x, tmp, None, None)
        cov_A_dA = self._posterior_cov(x, x, None, T_dim)
        cov_A_dB = self._posterior_cov(x, tmp, None, T_dim)
        cov_B_dA = self._posterior_cov(tmp, x, None, T_dim)
        cov_B_dB = self._posterior_cov(tmp, tmp, None, T_dim)
        cov_dA_dB = self._posterior_cov(x, tmp, T_dim, T_dim)

        var = (
            var_A
            + var_B
            + T_flat**2 * var_dA
            + T_flat**2 * var_dB
            - 2 * cov_A_B
            - 2 * T_flat * cov_A_dA
            + 2 * T_flat * cov_A_dB
            + 2 * T_flat * cov_B_dA
            - 2 * T_flat * cov_B_dB
            - 2 * T_flat**2 * cov_dA_dB
        ).clamp(min=0.0)

        return mean, (self.volume * torch.sqrt(var)).to(mean.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # unlike the MLP models, `fit()` regresses _gp_mean directly onto Y_train,
        # which the caller already provides on the final per-volume scale (e.g.
        # train_free_energy_model.py's `-f/volume`) -- so no extra division by
        # volume belongs here; _gp_mean's output IS the excess free energy density,
        # up to enforcing the zero-density boundary condition below.
        # computed in the dtype of the cached solve (float64 after to_float64()), returned in the input
        # dtype; for a float32 model both casts are no-ops
        xc = x.to(self._alpha.dtype)
        tmp_input = torch.zeros_like(xc)
        tmp_input[:, -1] = xc[:, -1]
        out = self._gp_mean(xc) - self._gp_mean(tmp_input)
        return out.to(x.dtype)

    def to_float64(self):
        """Evaluate this GP in float64 (same hyperparameters and training data, no refit): converts the
        module and recomputes the cached Cholesky factor and weights in float64. The prediction is a sum over
        all training points with large, nearly cancelling weights, so in float32 the round-off appears as
        noise of O(1) in the excess free energy and is amplified by every derivative. Inputs and outputs of
        the public methods keep their dtype (float32 in, float32 out). Returns self."""
        self.double()
        with torch.no_grad():
            n = self.X_train.shape[0]
            # kernel matrix in row blocks: identical entries, but without the (n, n, dim) intermediates of a
            # single call (several GB for n = 8192)
            K = torch.cat([self._kernel(self.X_train[i:i + 1024], self.X_train) for i in range(0, n, 1024)])
            K = K + self._noise_diag() * torch.eye(n, dtype=torch.float64, device=self.X_train.device)
            self._L = torch.linalg.cholesky(K)
            self._alpha = torch.cholesky_solve(self.Y_train, self._L)
        return self

    # ---- general derivative functionals (any order), for second-order observables ----
    #
    # Every observable is an exact ideal-gas part plus a linear combination of partial derivatives of the
    # raw GP g at a few points (the zero-density reference point x0 = (0, ..., 0, T) included), so its
    # posterior variance follows from the posterior covariance between derivatives of g. For the ARD
    # squared-exponential kernel these factorise per input dimension into probabilists' Hermite polynomials:
    #   d^a_x d^b_y exp(-(x - y)^2 / (2 l^2)) = (-1)^b (-1)^(a+b) l^-(a+b) He_(a+b)(u) exp(-u^2/2), u = (x - y)/l.

    @staticmethod
    def _hermite(n: int, u: torch.Tensor) -> torch.Tensor:
        h_prev, h = torch.ones_like(u), u
        if n == 0:
            return h_prev
        for k in range(1, n):
            h_prev, h = h, u * h - k * h_prev
        return h

    def _kernel_deriv(self, x: torch.Tensor, y: torch.Tensor, alpha, beta) -> torch.Tensor:
        """d^alpha_x d^beta_y k(x, y), broadcasting x against y over the leading dimensions (alpha, beta:
        tuples of derivative orders per input dimension). For a symmetric GP: mean over species permutations P of
        d^alpha_x d^beta_y k(x, P y) = [d^alpha_x d^(P beta)_u k(x, u)]_(u = P y)."""
        if self._is_symmetric():
            perms = self._species_permutations()
            out = 0.0
            for idx in perms:
                out = out + self._kernel_deriv_plain(x, y[..., idx], alpha, tuple(beta[j] for j in idx))
            return out / len(perms)
        return self._kernel_deriv_plain(x, y, alpha, beta)

    def _kernel_deriv_plain(self, x: torch.Tensor, y: torch.Tensor, alpha, beta) -> torch.Tensor:
        """d^alpha_x d^beta_y of the plain ARD kernel (shared density lengthscale for a symmetric GP)."""
        lengthscale = self._lengthscale()
        out = torch.exp(self.log_outputscale)
        for d in range(x.shape[-1]):
            n = alpha[d] + beta[d]
            u = (x[..., d] - y[..., d]) / lengthscale[d]
            out = out * ((-1.0) ** (beta[d] + n)) * lengthscale[d] ** (-n) * self._hermite(n, u) * torch.exp(-0.5 * u**2)
        return out

    def _functional_mean_std(self, terms):
        """Posterior mean and std of sum_k c_k * d^alpha_k g(x_k) for terms [(c_k (batch,), x_k (batch, D),
        alpha_k), ...], evaluated per batch element (in the dtype of the cached solve)."""
        dtype = self._alpha.dtype
        zero = (0,) * self.X_train.shape[1]
        terms = [(c.to(dtype), x.to(dtype), a) for c, x, a in terms]
        mean, w = 0.0, 0.0
        for c, x, a in terms:
            k_star = self._kernel_deriv(x.unsqueeze(1), self.X_train.unsqueeze(0), a, zero)   # (batch, n)
            mean = mean + c * (k_star @ self._alpha).squeeze(-1)
            v = torch.linalg.solve_triangular(self._L, k_star.transpose(0, 1), upper=False)  # (n, batch)
            w = w + c.unsqueeze(0) * v
        prior = 0.0
        for c1, x1, a1 in terms:
            for c2, x2, a2 in terms:
                prior = prior + c1 * c2 * self._kernel_deriv(x1, x2, a1, a2)
        var = (prior - (w**2).sum(dim=0)).clamp(min=0.0)
        return mean, torch.sqrt(var)

    def _points(self, rho: torch.Tensor, T: torch.Tensor):
        """(rho (batch, S), x (batch, S+1), x0 (batch, S+1), unit multi-index function) for the functionals."""
        if rho.dim() == 1:
            rho = rho.unsqueeze(-1)
        x = torch.cat([rho, T.reshape(-1, 1).to(rho.dtype)], dim=-1)
        x0 = torch.zeros_like(x)
        x0[:, -1] = x[:, -1]
        D = x.shape[-1]

        def e(*idx):
            m = [0] * D
            for i in idx:
                m[i] += 1
            return tuple(m)
        return rho, x, x0, e

    def excess_free_energy(self, rho: torch.Tensor, T: torch.Tensor):
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        nn_input = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        excess_free_energy_per_volume = self(nn_input).squeeze(-1)
        return excess_free_energy_per_volume * self.volume

    def free_energy_eval(self, rho, T):
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        nn_input = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        excess_free_energy_per_volume = self(nn_input).squeeze(-1)

        h = 1e-4
        d = 3

        C = h / torch.sqrt(2 * torch.pi * T.unsqueeze(-1))

        ideal_free_energy = (rho * T.unsqueeze(-1) * (torch.log(rho * C**d) - 1)).sum(dim=-1)

        free_energy = ideal_free_energy + excess_free_energy_per_volume

        return free_energy

    def chem_potential(self, rho: torch.Tensor, T: torch.Tensor):
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]
        return df_d_rho

    def pressure(self, rho: torch.Tensor, T: torch.Tensor):
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]

        return (rho * df_d_rho).sum(dim=-1) - free_energy

    def internal_energy(self, rho: torch.Tensor, T: torch.Tensor):
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        T.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)

        df_d_T = torch.autograd.grad(free_energy.sum(), T, create_graph=True)[0]
        internal_energy_per_particle = free_energy - T * df_d_T

        return internal_energy_per_particle * self.volume

    def isochoric_heat_capacity(self, rho: torch.Tensor, T: torch.Tensor):
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        T.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)

        df_d_T = torch.autograd.grad(free_energy.sum(), T, create_graph=True)[0]
        df2_d_T2 = torch.autograd.grad(df_d_T.sum(), T, create_graph=True)[0]

        return -T * df2_d_T2 * self.volume

    def thermal_pressure_coefficient(self, rho: torch.Tensor, T: torch.Tensor):
        # (dP/dT)_rho, as for the MLP models: differentiate pressure() (built with create_graph=True) w.r.t. T
        T.requires_grad_(True)
        P = self.pressure(rho, T)
        dP_dT = torch.autograd.grad(P.sum(), T, create_graph=True)[0]
        return dP_dT

    def df2_d_rho2(self, rho: torch.Tensor, T: torch.Tensor):
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]
        df2_d_rho2 = torch.autograd.grad(df_d_rho.sum(), rho, create_graph=True)[0]

        return df2_d_rho2

    # ---- *_with_std: value from the method above, posterior std from the derivative functionals ----

    def _pressure_with_std_generic(self, rho: torch.Tensor, T: torch.Tensor):
        """Pressure and std for any number of species: excess part sum_i rho_i d_i g(x) - g(x) + g(x0)
        (used by pressure_with_std for num_species > 1)."""
        mean = self.pressure(rho.clone(), T.clone())
        r, x, x0, e = self._points(rho, T)
        one = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        terms = [(r[:, i].to(x.dtype), x, e(i)) for i in range(self.num_species)] + [(-one, x, e()), (one, x0, e())]
        _, std = self._functional_mean_std(terms)
        return mean, std.to(mean.dtype)

    def _internal_energy_with_std_generic(self, rho: torch.Tensor, T: torch.Tensor):
        """Internal energy and std for any number of species: excess part V [g(x) - g(x0) - T (d_T g(x) - d_T g(x0))]."""
        mean = self.internal_energy(rho.clone(), T.clone())
        _, x, x0, e = self._points(rho, T)
        tdim = x.shape[-1] - 1
        v = torch.full((x.shape[0],), float(self.volume), dtype=x.dtype, device=x.device)
        vt = v * x[:, -1]
        _, std = self._functional_mean_std([(v, x, e()), (-v, x0, e()), (-vt, x, e(tdim)), (vt, x0, e(tdim))])
        return mean, std.to(mean.dtype)

    def free_energy_eval_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """Free energy per volume (ideal part exact) and the std of its excess part g(x) - g(x0)."""
        mean = self.free_energy_eval(rho.clone(), T.clone())
        _, x, x0, e = self._points(rho, T)
        one = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        _, std = self._functional_mean_std([(one, x, e()), (-one, x0, e())])
        return mean, std.to(mean.dtype)

    def chem_potential_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """mu_i = df/drho_i (per volume convention of chem_potential); std from d_i g(x)."""
        mean = self.chem_potential(rho.clone(), T.clone())
        _, x, _, e = self._points(rho, T)
        one = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        stds = [self._functional_mean_std([(one, x, e(i))])[1] for i in range(self.num_species)]
        return mean, torch.stack(stds, dim=-1).to(mean.dtype)

    def df2_d_rho2_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """As df2_d_rho2 (per species i: sum_j d^2 f / drho_i drho_j, i.e. d^2 f / drho^2 for one species);
        std from sum_j d_i d_j g(x) (the ideal-gas part is exact)."""
        mean = self.df2_d_rho2(rho.clone(), T.clone())
        _, x, _, e = self._points(rho, T)
        one = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        stds = [self._functional_mean_std([(one, x, e(i, j)) for j in range(self.num_species)])[1]
                for i in range(self.num_species)]
        return mean, torch.stack(stds, dim=-1).to(mean.dtype)

    def isochoric_heat_capacity_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """Cv = -T V d^2 f / dT^2 (the ideal part, 3/2 N, is exact); std from -T V [d_T^2 g(x) - d_T^2 g(x0)]."""
        mean = self.isochoric_heat_capacity(rho.clone(), T.clone())
        _, x, x0, e = self._points(rho, T)
        tdim = x.shape[-1] - 1
        c = x[:, -1] * self.volume
        _, std = self._functional_mean_std([(-c, x, e(tdim, tdim)), (c, x0, e(tdim, tdim))])
        return mean, std.to(mean.dtype)

    def thermal_pressure_coefficient_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        """gamma_v = (dP/dT)_rho with P = sum_i rho_i df/drho_i - f; its excess part is
        sum_i rho_i d_i d_T g(x) - d_T g(x) + d_T g(x0), which gives the std."""
        mean = self.thermal_pressure_coefficient(rho.clone(), T.clone())
        r, x, x0, e = self._points(rho, T)
        tdim = x.shape[-1] - 1
        one = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        terms = [(r[:, i].to(x.dtype), x, e(i, tdim)) for i in range(self.num_species)]
        terms += [(-one, x, e(tdim)), (one, x0, e(tdim))]
        _, std = self._functional_mean_std(terms)
        return mean, std.to(mean.dtype)

    def entropy(self, rho: torch.Tensor, T: torch.Tensor):
        raise NotImplementedError("Entropy is not implemented for the GP model.")


from itertools import combinations_with_replacement

class EOSFreeEnergyModel(torch.nn.Module):
    def __init__(self, volume: float) -> None:
        super().__init__()
        self.volume = volume

        # MBWR coefficients x_1 ... x_32 of Johnson, Zollweg & Gubbins, Mol. Phys. 78, 591 (1993) (note x_10 < 0);
        # with these the EOS has its critical point at T* = 1.313, rho* = 0.310, as imposed in the fit
        self.c = torch.tensor([0, 0.8623085097507421, 2.976218765822098,  -8.402230115796038
              , 0.1054136629203555, -0.8564583828174598, 1.582759470107601
              , 0.7639421948305453, 1.753173414312048, 2.798291772190376e03
              , -4.8394220260857657e-2, 0.9963265197721935, -3.698000291272493e1
              , 2.084012299434647e1, 8.305402124717285e1, -9.574799715203068e2
              , -1.477746229234994e2, 6.398607852471505e1, 1.603993673294834e1
              , 6.805916615864377e1, -2.791293578795945e3, -6.245128304568454
              , -8.116836104958410e3, 1.488735559561229e1, - 1.059346754655084e4
              , -1.131607632802822e2, -8.867771540418822e03, -3.986982844450543e1
              , -4.689270299917261e3, 2.593535277438717e2, -2.694523589434903e3
              , -7.218487631550215e2, 1.721802063863269e2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        rho = x[:, 0]
        T = x[:, 1] / 0.8

        c = self.c

        a = torch.stack([
            c[1]*T + c[2]*torch.sqrt(T) + c[3] + c[4]/T + c[5]/(T**2),
            c[6]*T + c[7] + c[8]/T + c[9]/(T**2),
            c[10]*T + c[11] + c[12]/T,
            c[13]*torch.ones_like(T),
            c[14]/T + c[15]/(T**2),
            c[16]/T,
            c[17]/T + c[18]/(T**2),
            c[19]/(T**2)
        ])

        b = torch.stack([
            c[20]/(T**2) + c[21]/(T**3),
            c[22]/(T**2) + c[23]/(T**4),
            c[24]/(T**2) + c[25]/(T**3),
            c[26]/(T**2) + c[27]/(T**4),
            c[28]/(T**2) + c[29]/(T**3),
            c[30]/(T**2) + c[31]/(T**3) + c[32]/(T**4)
        ])

        gamma = 3

        F = torch.exp(-gamma * rho**2)
        G1 = (1 - F) / (2 * gamma)
        G2 = -(F * rho**2 - 2 * G1) / (2 * gamma)
        G3 = -(F * rho**4 - 4 * G2) / (2 * gamma)
        G4 = -(F * rho**6 - 6 * G3) / (2 * gamma)
        G5 = -(F * rho**8 - 8 * G4) / (2 * gamma)
        G6 = -(F * rho**10 - 10 * G5) / (2 * gamma)

        G = torch.stack([G1, G2, G3, G4, G5, G6], dim=0)

        rho_powers = torch.stack([rho**i/i for i in range(1, 9)], dim=0)

        sum_a = torch.sum(a * rho_powers, dim=0)
        sum_b = torch.sum(b * G, dim=0)

        free_energy = (sum_a + sum_b)

        free_energy_per_volume = free_energy * self.volume * rho * 0.8
    
        return free_energy_per_volume / self.volume

    def excess_free_energy(self, rho: torch.Tensor, T: torch.Tensor):
        # Compute the excess free energy using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        nn_input = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        excess_free_energy_per_volume = self(nn_input).squeeze(-1)
        return excess_free_energy_per_volume * self.volume
    
    def free_energy_eval(self, rho, T):
        # Compute the free energy using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        nn_input = torch.cat([rho, T.unsqueeze(-1)], dim=-1)
        excess_free_energy_per_volume = self(nn_input).squeeze(-1)

        # ideal-gas free energy per volume rho * T * (log(rho * C^d) - 1)
        h = 1e-4
        d = 3

        C = h / torch.sqrt(2 * torch.pi * T.unsqueeze(-1))

        ideal_free_energy = (rho * T.unsqueeze(-1) * (torch.log(rho * C**d) - 1)).sum(dim=-1)

        free_energy = ideal_free_energy + excess_free_energy_per_volume

        return free_energy
    
    def chem_potential(self, rho: torch.Tensor, T: torch.Tensor):
        # Compute the chemical potential using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]
        return df_d_rho
    
    def pressure(self, rho: torch.Tensor, T: torch.Tensor):
        # P = rho df/drho - f
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        rho.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)
        df_d_rho = torch.autograd.grad(free_energy.sum(), rho, create_graph=True)[0]

        return (rho * df_d_rho).sum(dim=-1) - free_energy

    def internal_energy(self, rho: torch.Tensor, T: torch.Tensor):
        # Compute the internal energy using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        T.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)

        df_d_T = torch.autograd.grad(free_energy.sum(), T, create_graph=True)[0]
        internal_energy_per_particle = free_energy - T * df_d_T

        return internal_energy_per_particle * self.volume


    def isochoric_heat_capacity(self, rho: torch.Tensor, T: torch.Tensor):
        # Compute the isochoric heat capacity using the model
        if rho.shape == T.shape:
            rho = rho.unsqueeze(-1)
        T.requires_grad_(True)
        free_energy = self.free_energy_eval(rho, T)

        df_d_T = torch.autograd.grad(free_energy.sum(), T, create_graph=True)[0]
        df2_d_T2 = torch.autograd.grad(df_d_T.sum(), T, create_graph=True)[0]

        return -T * df2_d_T2 * self.volume

    def thermal_pressure_coefficient(self, rho: torch.Tensor, T: torch.Tensor):
        # (dP/dT)_rho -- differentiate this model's own pressure() output w.r.t. T at
        # fixed rho, same approach as ExcessFreeEnergyModel.
        T.requires_grad_(True)
        P = self.pressure(rho, T)
        dP_dT = torch.autograd.grad(P.sum(), T, create_graph=True)[0]
        return dP_dT


class ExcessFreeEnergyEnsembleModel(torch.nn.Module):
    """Ensemble of independently-trained free-energy models (e.g. several
    ExcessFreeEnergyModel instances trained from different random initializations).

    Exposes the same public interface as the other model classes (forward /
    excess_free_energy / free_energy_eval / pressure / chem_potential /
    internal_energy / isochoric_heat_capacity / thermal_pressure_coefficient /
    df2_d_rho2), so it's a drop-in replacement anywhere a single model is used (the
    common-tangent / equal-weight coexistence solvers, the observable-comparison
    notebook, etc.) -- every quantity is the mean over ensemble members.

    Each of those also has a `..._with_std` counterpart returning `(mean, std)`,
    giving the spread across members as a cheap uncertainty estimate, without needing
    any of the exact-GP machinery `ExcessFreeEnergyGPModel` uses for the same purpose.

    Deliberately NOT built by averaging the free energies once and differentiating
    that (even though, by linearity of differentiation, that would give the exact same
    mean) -- computing each member's own quantity separately is the only way to also
    get the std, and re-evaluating a handful of these small MLPs is computationally
    free either way.
    """

    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        self.volume = models[0].volume
        self.num_species = models[0].num_species

    @property
    def symmetric_density(self) -> bool:
        # symmetric iff every member is
        return all(getattr(m, "symmetric_density", False) for m in self.models)

    def _stack(self, method_name, *args):
        # clone tensor args per member: several of the wrapped methods mutate their
        # inputs' requires_grad flag in place, so each member needs its own copy
        def clone_args():
            return [a.clone() if torch.is_tensor(a) else a for a in args]

        return torch.stack(
            [getattr(m, method_name)(*clone_args()) for m in self.models], dim=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._stack("forward", x).mean(0)

    def forward_with_std(self, x: torch.Tensor):
        vals = self._stack("forward", x)
        return vals.mean(0), vals.std(0)

    def excess_free_energy(self, rho: torch.Tensor, T: torch.Tensor):
        return self._stack("excess_free_energy", rho, T).mean(0)

    def excess_free_energy_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        vals = self._stack("excess_free_energy", rho, T)
        return vals.mean(0), vals.std(0)

    def free_energy_eval(self, rho, T):
        return self._stack("free_energy_eval", rho, T).mean(0)

    def free_energy_eval_with_std(self, rho, T):
        vals = self._stack("free_energy_eval", rho, T)
        return vals.mean(0), vals.std(0)

    def chem_potential(self, rho: torch.Tensor, T: torch.Tensor):
        return self._stack("chem_potential", rho, T).mean(0)

    def chem_potential_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        vals = self._stack("chem_potential", rho, T)
        return vals.mean(0), vals.std(0)

    def pressure(self, rho: torch.Tensor, T: torch.Tensor):
        return self._stack("pressure", rho, T).mean(0)

    def pressure_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        vals = self._stack("pressure", rho, T)
        return vals.mean(0), vals.std(0)

    def internal_energy(self, rho: torch.Tensor, T: torch.Tensor):
        return self._stack("internal_energy", rho, T).mean(0)

    def internal_energy_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        vals = self._stack("internal_energy", rho, T)
        return vals.mean(0), vals.std(0)

    def isochoric_heat_capacity(self, rho: torch.Tensor, T: torch.Tensor):
        return self._stack("isochoric_heat_capacity", rho, T).mean(0)

    def isochoric_heat_capacity_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        vals = self._stack("isochoric_heat_capacity", rho, T)
        return vals.mean(0), vals.std(0)

    def thermal_pressure_coefficient(self, rho: torch.Tensor, T: torch.Tensor):
        return self._stack("thermal_pressure_coefficient", rho, T).mean(0)

    def thermal_pressure_coefficient_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        vals = self._stack("thermal_pressure_coefficient", rho, T)
        return vals.mean(0), vals.std(0)

    def df2_d_rho2(self, rho: torch.Tensor, T: torch.Tensor):
        return self._stack("df2_d_rho2", rho, T).mean(0)

    def df2_d_rho2_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        vals = self._stack("df2_d_rho2", rho, T)
        return vals.mean(0), vals.std(0)


class TailCorrectedModel(torch.nn.Module):
    """Wraps a free-energy model (num_species=1), adding the analytic mean-field
    long-range (tail) correction for the LJ attraction missing beyond a hard cutoff
    rc (mean-field, g(r) = 1 beyond rc), for every observable this project computes;
    used in notebooks/viz_observables_comparison.ipynb and
    notebooks/viz_observables_mixture_rc2p5.ipynb.

    The correction is a purely density-dependent, temperature-independent additive
    term:

        dF_tail/V = TAIL_COEFF * rho^2,
        TAIL_COEFF = (8/3)*pi*eps*sigma^3 * [(1/3)(sigma/rc)^9 - (sigma/rc)^3]

    so its contribution to every derived quantity is known in closed form (a plain
    density-algebra addition) rather than needing extra autograd -- e.g. its
    contribution to pressure is exactly TAIL_COEFF*rho^2, to chemical potential
    exactly 2*TAIL_COEFF*rho, etc. Because the correction has NO T-dependence, it
    leaves every T-derivative quantity (isochoric heat capacity, thermal pressure
    coefficient) numerically UNCHANGED from the wrapped model -- that's a property of
    this correction, not a bug: an athermal shift can't affect a temperature
    derivative.

    Since the correction is deterministic (not a random quantity across ensemble
    members), wrapping a model that has `..._with_std` methods shifts the *mean* by
    the correction but leaves the reported std exactly as the wrapped model gives it.

    Mixtures (num_species > 1): eps and sigma may be (S, S) matrices (a scalar means the same value for all
    pairs), and the correction is the quadratic form

        dF_tail/V = sum_ij C_ij rho_i rho_j,   C_ij = (8/3)*pi*eps_ij*sigma_ij^3 * [(1/3)(sigma_ij/rc)^9 - (sigma_ij/rc)^3]

    -- pressure + dF_tail/V (homogeneous of degree 2), chemical potential + 2 (C rho)_i, internal energy
    + V dF_tail/V, df2_d_rho2 (row sums of the density Hessian) + 2 sum_j C_ij; Cv and gamma_v unchanged.
    """

    def __init__(self, base, eps=0.8, sigma=1.0, rc=3.0):
        super().__init__()
        self.base = base
        self.volume = base.volume
        # EOSFreeEnergyModel doesn't store num_species (it's inherently single-species)
        self.num_species = getattr(base, "num_species", 1)
        if self.num_species > 1:
            S = self.num_species
            eps_m = torch.as_tensor(eps, dtype=torch.float64, device="cpu").expand(S, S)
            sig_m = torch.as_tensor(sigma, dtype=torch.float64, device="cpu").expand(S, S)
            C = (8 / 3) * math.pi * eps_m * sig_m**3 * ((1 / 3) * (sig_m / rc) ** 9 - (sig_m / rc) ** 3)
            # python list: moved to the device / dtype of the inputs at every call
            self._coeff_matrix = C.tolist()
            self._coeff = None
        else:
            self._coeff = (8 / 3) * math.pi * eps * sigma**3 * (
                (1 / 3) * (sigma / rc) ** 9 - (sigma / rc) ** 3
            )

    @property
    def symmetric_density(self) -> bool:
        # symmetric if the base model is and the correction is invariant under species permutations
        if not getattr(self.base, "symmetric_density", False):
            return False
        if self._coeff is not None:
            return True
        C = torch.tensor(self._coeff_matrix)
        off = C[~torch.eye(len(C), dtype=torch.bool)]
        return bool(torch.allclose(C.diagonal(), C[0, 0]) and (off.numel() == 0 or torch.allclose(off, off[0])))

    def _rho_flat(self, rho):
        return rho.squeeze(-1) if rho.dim() > 1 else rho

    def _C(self, rho):
        return torch.as_tensor(self._coeff_matrix, dtype=rho.dtype, device=rho.device)

    def _f_tail(self, rho):
        """dF_tail / V, shape (batch,)."""
        if self._coeff is not None:
            return self._coeff * self._rho_flat(rho) ** 2
        return torch.einsum("bi,ij,bj->b", rho, self._C(rho), rho)

    def _mu_tail(self, rho):
        if self._coeff is not None:
            return 2 * self._coeff * self._rho_flat(rho)
        return 2 * rho @ self._C(rho)

    def _d2_tail(self, rho):
        if self._coeff is not None:
            return 2 * self._coeff
        return 2 * self._C(rho).sum(-1)

    def _require_std(self, method_name):
        if not hasattr(self.base, method_name):
            raise NotImplementedError(f"wrapped model has no {method_name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base.forward(x)
        # base models return (batch, 1) or (batch,): add the (batch,) tail in that shape (no broadcasting to a matrix)
        return out + self._f_tail(x[:, : self.num_species] if self._coeff is None else x[:, 0]).view(out.shape)

    def excess_free_energy(self, rho: torch.Tensor, T: torch.Tensor):
        return self.base.excess_free_energy(rho, T) + self._f_tail(rho) * self.volume

    def excess_free_energy_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        self._require_std("excess_free_energy_with_std")
        mean, std = self.base.excess_free_energy_with_std(rho, T)
        return mean + self._f_tail(rho) * self.volume, std

    def free_energy_eval(self, rho, T):
        return self.base.free_energy_eval(rho, T) + self._f_tail(rho)

    def free_energy_eval_with_std(self, rho, T):
        self._require_std("free_energy_eval_with_std")
        mean, std = self.base.free_energy_eval_with_std(rho, T)
        return mean + self._f_tail(rho), std

    def chem_potential(self, rho: torch.Tensor, T: torch.Tensor):
        return self.base.chem_potential(rho, T) + self._mu_tail(rho)

    def chem_potential_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        self._require_std("chem_potential_with_std")
        mean, std = self.base.chem_potential_with_std(rho, T)
        return mean + self._mu_tail(rho), std

    def pressure(self, rho: torch.Tensor, T: torch.Tensor):
        return self.base.pressure(rho, T) + self._f_tail(rho)

    def pressure_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        self._require_std("pressure_with_std")
        mean, std = self.base.pressure_with_std(rho, T)
        return mean + self._f_tail(rho), std

    def internal_energy(self, rho: torch.Tensor, T: torch.Tensor):
        return self.base.internal_energy(rho, T) + self._f_tail(rho) * self.volume

    def internal_energy_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        self._require_std("internal_energy_with_std")
        mean, std = self.base.internal_energy_with_std(rho, T)
        return mean + self._f_tail(rho) * self.volume, std

    def isochoric_heat_capacity(self, rho: torch.Tensor, T: torch.Tensor):
        # unchanged: the correction is T-independent, so d^2(correction)/dT^2 = 0
        return self.base.isochoric_heat_capacity(rho, T)

    def isochoric_heat_capacity_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        self._require_std("isochoric_heat_capacity_with_std")
        return self.base.isochoric_heat_capacity_with_std(rho, T)

    def thermal_pressure_coefficient(self, rho: torch.Tensor, T: torch.Tensor):
        # unchanged: d(correction)/dT = 0
        return self.base.thermal_pressure_coefficient(rho, T)

    def thermal_pressure_coefficient_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        self._require_std("thermal_pressure_coefficient_with_std")
        return self.base.thermal_pressure_coefficient_with_std(rho, T)

    def df2_d_rho2(self, rho: torch.Tensor, T: torch.Tensor):
        return self.base.df2_d_rho2(rho, T) + self._d2_tail(rho)

    def df2_d_rho2_with_std(self, rho: torch.Tensor, T: torch.Tensor):
        self._require_std("df2_d_rho2_with_std")
        mean, std = self.base.df2_d_rho2_with_std(rho, T)
        return mean + self._d2_tail(rho), std
