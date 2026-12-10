import math
from typing import Optional

import torch
from torch_geometric.utils import unbatch

from src.data.components.mcmc_sampler import DistL2OnTorus
from src.models.components.gauge_offset import GaugeOffset


class DiffusionNet(torch.nn.Module):
    def __init__(
        self,
        sigma_min,
        sigma_max,
        energy_net,
        target_system,
        free_energy_regularization=1e-8,
        interpolation_float=None,
        gauge_offset=False,
        gauge_loss_weight=1.0,
        gauge_hidden_dim=32,
        gauge_num_layers=2,
        gauge_n_ref=216.0,
        gauge_use_temperature=False,
    ) -> None:
        super().__init__()

        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        self.energy_net = energy_net
        self.target_system = target_system

        self.free_energy_regularization = free_energy_regularization

        if interpolation_float == "learnable":
            self.interpolation_float = torch.nn.Parameter(torch.tensor(1.0))
        elif interpolation_float == "none":
            # Pure network energy (the parametrization used in the paper), U(x,t) = E_nn(x,t) / sigma(t).
            # No physical (LJ) term and no t(1-t) gating, so the endpoints are NOT pinned: U(x,1) != 0
            # and U(x,0) != E_LJ in general. The free energy then needs exact FEP corrections
            # at both ends (uniform -> model at t=1, model at t=0 (sigma_min) -> E_LJ).
            self.no_interpolation = True
            self.interpolation_float = None
        else:
            self.interpolation_float = interpolation_float

        # Optional learned gauge: an x-independent per-particle offset subtracted from the network
        # energy (see GaugeOffset). It never changes the score/forces, so all existing training
        # losses are computed without it; only its own regression loss (gauge_loss_weight) trains
        # it. Off by default; in the paper the gauge is instead fitted after training with
        # src/learn_gauge.py.
        if gauge_offset:
            self.gauge = GaugeOffset(
                hidden_dim=gauge_hidden_dim,
                num_layers=gauge_num_layers,
                n_ref=gauge_n_ref,
                use_temperature=gauge_use_temperature,
                num_species=getattr(energy_net, "num_species", 1),
            )
        else:
            self.gauge = None
        self.gauge_loss_weight = gauge_loss_weight
        self.last_gauge_loss = None

    def sigma(self, t):
        return (self.sigma_min ** (1 - t)) * (self.sigma_max**t)

    def beta(self, t):
        return 2 * (self.sigma(t) ** 2) * torch.log(torch.tensor(self.sigma_max / self.sigma_min))

    def unbatch_pos(self, pos, batch):
        unique_batches = batch.unique(sorted=True)
        pos_list = []
        for b in unique_batches:
            mask = batch == b
            pos_b = pos[mask]  # positions for graph b, shape [N_b, 3]
            pos_list.append(pos_b)
        return pos_list

    def unbatch_species(self, species, batch):
        unique_batches = batch.unique(sorted=True)
        species_list = []
        for b in unique_batches:
            mask = batch == b
            species_b = species[mask]  # species for graph b, shape [N_b]
            species_list.append(species_b)
        return species_list

    def energy(self, pos, species, batch, t, temperature, use_gauge=True, return_nn=False):
        """Calculate the energy of the system at given positions and time.

        use_gauge: subtract the learned gauge offset from the network energy (no-op if the model
            has none). It is x-independent, so it never changes forces.
        return_nn: additionally return the per-graph network energy E_nn (with/without gauge
            according to use_gauge).
        """
        E_nn = self.get_energy_network(pos, species, batch, t, temperature, use_gauge=use_gauge)
        if getattr(self, "no_interpolation", False):  # interpolation_float="none"
            return (E_nn, E_nn) if return_nn else E_nn
        
        E_system = self.get_energy_target_system(pos, species, batch, t) * self.sigma_min

        # E_system is scaled by sigma_min because the network predicts sigma(t) * U, not U
        if self.interpolation_float is None:
            energies = E_nn * t * (1 - t) + E_system * (1 - t)
        else:
            alpha = self.interpolation_float

            def power_s_interpolation(x):
                return x**alpha / (x**alpha + (1 - x) ** alpha)

            energies = E_nn * power_s_interpolation(t) * (
                1 - power_s_interpolation(t)
            ) + E_system * (1 - power_s_interpolation(t))

        if return_nn:
            return energies, E_nn
        return energies

    def get_energy_network(self, pos, species, batch, t, temperature, use_gauge=True):
        E_nn = self.energy_net(pos, species, batch, t.unsqueeze(-1)[batch], temperature)
        gauge = getattr(self, "gauge", None)
        if use_gauge and gauge is not None:
            E_nn = E_nn - self.gauge_offset_energy(species, batch, t, temperature)
        return E_nn

    def gauge_offset_energy(self, species, batch, t, temperature):
        """N_b * g(t_b, N_b, ...) per graph -- the x-independent offset the gauge absorbs."""
        num_graphs = t.shape[0]
        n_particles = torch.bincount(batch, minlength=num_graphs)
        fractions = None
        if self.gauge.num_species > 1:
            counts = torch.zeros(
                num_graphs, self.gauge.num_species, device=t.device, dtype=t.dtype
            )
            counts.index_put_(
                (batch, species.long()), torch.ones_like(batch, dtype=t.dtype), accumulate=True
            )
            fractions = counts / n_particles.unsqueeze(-1)
        g = self.gauge(t, n_particles, temperature, fractions)
        return n_particles.to(t.dtype) * g

    def get_energy_target_system(self, pos, species, batch, t):
        # Fast path: every graph in this batch has the same N -- true for every
        # sampling/inference call and for most (not all) training batches; vectorizes
        # the whole batch in one shot instead of looping per graph. Falls back to the
        # per-graph loop when graph sizes differ within a batch (some datasets draw a
        # different N per config and shuffle across configs).
        bs = int(batch[-1].item()) + 1
        counts = torch.bincount(batch, minlength=bs)
        if torch.all(counts == counts[0]):
            return self._get_energy_target_system_vectorized(
                pos, species, t, bs, int(counts[0].item())
            )
        return self._get_energy_target_system_loop(pos, species, batch, t)

    def _get_energy_target_system_vectorized(self, pos, species, t, bs, n):
        pos_r = pos.view(bs, n, 3)
        species_r = species.view(bs, n)

        diff = pos_r.unsqueeze(2) - pos_r.unsqueeze(1)  # (B, n, n, 3)
        diff = torch.remainder(diff + 0.5, 1.0) - 0.5
        R2 = (diff**2).sum(-1)  # (B, n, n)

        eye = torch.eye(n, device=pos.device, dtype=R2.dtype).unsqueeze(0)
        R2 = R2 + eye  # add identity to avoid division by zero, matches the loop version

        t_b = t.view(bs, 1, 1)
        U_ij = self.target_system.U_ij(R2, species_r, t_b)
        energies = (U_ij * (1 - eye)).sum(dim=(1, 2))
        return energies

    def _get_energy_target_system_loop(self, pos, species, batch, t):
        energies = torch.zeros(batch[-1] + 1, device=pos.device)

        unbatched_pos = self.unbatch_pos(pos, batch)
        unbatched_species = self.unbatch_species(species, batch)

        # calculate the Lennard-Jones energy batch-wise
        for i, _pos in enumerate(unbatched_pos):
            R2 = DistL2OnTorus(_pos)

            mask = torch.eye(len(_pos)).to(pos.device)

            R2 = R2 + mask  # add identity to avoid division by zero

            E_LJ = (
                self.target_system.U_ij(R2, unbatched_species[i], t[i]) * (1 - mask)
            ).sum()

            energies[i] = E_LJ

        return energies

    def force(self, pos, species, temperature, batch, t, use_gauge=True, return_nn=False):
        with torch.enable_grad():
            pos.requires_grad = True
            t.requires_grad = True
            energy, E_nn = self.energy(
                pos, species, batch, t, temperature, use_gauge=use_gauge, return_nn=True
            )
            energy = (energy * (1 / temperature)).sum()
            minus_force, dtime = torch.autograd.grad(energy, (pos, t), create_graph=True)

        if return_nn:
            return -minus_force, dtime, E_nn
        return -minus_force, dtime

    def forward(self, pos, temperature, batch, batch_size, species):
        # random time and positions
        pos_copy = pos.clone().detach()
        rand_t = torch.rand(batch_size).to(pos.device)
        rand_pos = torch.randn_like(pos).to(pos.device)

        pos_t = pos + self.sigma(rand_t.unsqueeze(-1)[batch]) * rand_pos
        pos_t = pos_t % 1

        pos_t.requires_grad = True
        rand_t.requires_grad = True

        # all score-based losses are computed on the raw network energy (gauge off): the gauge is
        # x-independent so forces are identical, and this keeps free_energy_regularization's
        # d/dt penalty from acting on (and being gamed by) the gauge
        force_times_sigma, dtime, E_nn_raw = self.force(
            pos_t, species, temperature, batch, rand_t, use_gauge=False, return_nn=True
        )

        rand_pos_pred = -force_times_sigma

        error_l2 = (
            rand_pos_pred - rand_pos
        ) ** 2

        squared_dtime = (dtime**2).sum()

        loss = error_l2.mean() + squared_dtime * self.free_energy_regularization
        denoise_loss = error_l2.mean()

        if getattr(self, "gauge", None) is not None:
            # regress the per-particle offset onto the detached per-particle network energy:
            # minimiser g = E[E_nn / N | t, N, ...], i.e. the gauge-fixed network energy has zero
            # mean over the noised data at every t. The stop-gradient keeps the network itself
            # untouched by this term.
            n_particles = torch.bincount(batch, minlength=batch_size).to(E_nn_raw.dtype)
            offset = self.gauge_offset_energy(species, batch, rand_t.detach(), temperature)
            gauge_loss = (((E_nn_raw.detach() - offset) / n_particles) ** 2).mean()
            loss = loss + self.gauge_loss_weight * gauge_loss
            self.last_gauge_loss = gauge_loss.detach()

        return loss, denoise_loss, None

    def _per_sample_sum(
        self, tensor: torch.Tensor, batch: torch.Tensor, num_samples: int
    ) -> torch.Tensor:
        """Sum `tensor` (num_nodes, ...) grouped per-sample via PyG-style `batch` index ->
        (num_samples,)."""
        flat_sum = tensor.reshape(tensor.shape[0], -1).sum(dim=-1)
        out = torch.zeros(num_samples, device=tensor.device, dtype=tensor.dtype)
        out.index_add_(0, batch, flat_sum)
        return out

    def mala_corrector_step(
        self,
        x: torch.Tensor,
        species: torch.Tensor,
        batch: torch.Tensor,
        t_: torch.Tensor,
        temperature: torch.Tensor,
        num_samples: int,
        log_dt: torch.Tensor,
        target_accept: float = 0.574,
        kappa: float = 0.08,
        U_x: Optional[torch.Tensor] = None,
        dUdx_x: Optional[torch.Tensor] = None,
        dUdt_x: Optional[torch.Tensor] = None,
        min_image: bool = False,
        log_dt_max: Optional[float] = None,
    ):
        """One Metropolis-Adjusted Langevin (MALA) corrector step, with a per-sample step size that
        self-tunes toward `target_accept` (0.574 is the theoretically optimal acceptance rate for
        high-dimensional MALA, Roberts & Rosenthal 1998).

        Unlike plain (unadjusted) Langevin/Euler-Maruyama, the accept/reject step makes
        this exact (with `min_image=True`, see below) for ANY step size -- a badly-tuned `dt_` only hurts mixing speed, it
        can never bias the stationary distribution. Combined with the step-size
        self-tuning, this removes the need to hand-pick `dt_` per density/temperature/t.

        `log_dt` is carried across calls (both across corrector iterations and across
        outer diffusion steps) so the learned step size persists and keeps adapting as
        the local energy landscape changes -- e.g. as `t_` moves during the trajectory.

        `U_x`/`dUdx_x`/`dUdt_x` let the caller pass in the (energy/sigma, dU/dx, dU/dt)
        of `x` at `t_` when already known -- e.g. the accepted output of a previous
        corrector substep at this same `t_` -- to skip recomputing them here. Leave as
        `None` (the default) to evaluate them fresh.

        Also returns the accepted state's (energy/sigma, dU/dx, dU/dt) at `t_`. Both
        `U_x` and `U_prop` are already evaluated here for the Metropolis test, so asking
        the same backward passes for `dU/dt` too (alongside the existing `dU/dx`) is
        free -- this lets the caller reuse them instead of re-running `self.energy` at
        the top of the next diffusion step, or the next corrector substep at this `t_`.

        `min_image=False` (default, `corrector_method="mala_legacy"`, not used in the paper): the
        proposal densities use the raw differences `x_prop - mean_fwd` and `x - mean_rev` although
        `x_prop` is wrapped into the box, so a particle crossing the boundary counts as a jump of ~1
        and the chain does not sample exp(-U/T) exactly.
        `min_image=True` (`corrector_method="mala"`) measures both displacements with the
        minimum-image convention, i.e. in [-0.5, 0.5); with steps much smaller than the box only
        the nearest periodic image of the Gaussian contributes, so this is the exact density.

        `log_dt_max` caps the adapted step size. Needed with `min_image=True`: near t=1 the
        landscape is nearly flat, every proposal is accepted and log_dt otherwise grows without
        bound (overflow at ~30 MALA steps per diffusion step).

        Returns (x_new, log_dt_new, mean_accept_rate, U_new, dUdx_new, dUdt_new).
        """
        dt_atom = torch.exp(log_dt)[batch].unsqueeze(-1)  # (num_atoms, 1)

        if U_x is None:
            x = x.detach().requires_grad_(True)
            U_x = self.energy(x, species, batch, t_, temperature) / self.sigma(t_)  # (num_samples,)
            dUdx_x, dUdt_x = torch.autograd.grad(U_x.sum(), [x, t_])
            dUdx_x = dUdx_x.detach()
            dUdt_x = dUdt_x.detach()
            U_x = U_x.detach()
        x = x.detach()

        mean_fwd = x - dUdx_x * dt_atom
        z = torch.randn_like(x)
        x_prop = (mean_fwd + z * (2 * temperature[batch].unsqueeze(-1) * dt_atom).sqrt()) % 1.0

        x_prop_g = x_prop.detach().requires_grad_(True)
        U_prop = self.energy(x_prop_g, species, batch, t_, temperature) / self.sigma(t_)
        dUdx_prop, dUdt_prop = torch.autograd.grad(U_prop.sum(), [x_prop_g, t_])
        dUdx_prop = dUdx_prop.detach()
        dUdt_prop = dUdt_prop.detach()
        x_prop = x_prop.detach()

        mean_rev = x_prop - dUdx_prop * dt_atom
        var_atom = 2 * temperature[batch].unsqueeze(-1) * dt_atom

        d_fwd = x_prop - mean_fwd
        d_rev = x - mean_rev
        if min_image:
            d_fwd = torch.remainder(d_fwd + 0.5, 1.0) - 0.5
            d_rev = torch.remainder(d_rev + 0.5, 1.0) - 0.5
        log_q_fwd = self._per_sample_sum(-(d_fwd**2) / (2 * var_atom), batch, num_samples)
        log_q_rev = self._per_sample_sum(-(d_rev**2) / (2 * var_atom), batch, num_samples)

        log_alpha = -(U_prop - U_x) / temperature + (log_q_rev - log_q_fwd)

        u = torch.rand(num_samples, device=x.device)
        accept = torch.log(u) < log_alpha  # (num_samples,)
        x_new = torch.where(accept[batch].unsqueeze(-1), x_prop, x)

        # accepted state's energy/dU_dx/dU_dt, for the caller to reuse at no extra cost
        U_new = torch.where(accept, U_prop, U_x).detach()
        dUdx_new = torch.where(accept[batch].unsqueeze(-1), dUdx_prop, dUdx_x)
        dUdt_new = torch.where(accept, dUdt_prop, dUdt_x)

        log_dt_new = log_dt + kappa * (accept.to(log_dt.dtype) - target_accept)
        if log_dt_max is not None:
            log_dt_new = log_dt_new.clamp(max=log_dt_max)

        return x_new, log_dt_new, accept.float().mean(), U_new, dUdx_new, dUdt_new

    def ghmc_corrector_step(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        species: torch.Tensor,
        batch: torch.Tensor,
        t_: torch.Tensor,
        temperature: torch.Tensor,
        num_samples: int,
        log_h: torch.Tensor,
        alpha: float = 0.9,
        target_accept: float = 0.85,
        kappa: float = 0.08,
        U_x: Optional[torch.Tensor] = None,
        dUdx_x: Optional[torch.Tensor] = None,
        dUdt_x: Optional[torch.Tensor] = None,
        log_h_max: Optional[float] = None,
    ):
        """One generalized Hybrid Monte Carlo (GHMC) corrector step: partial momentum refresh,
        one leapfrog step, Metropolis test on H = U + sum(v^2)/2, momentum flip on rejection.

        The momenta `v` (num_atoms, 3) are auxiliary variables with exp(-v^2 / 2T), independent
        of x, so the x-marginal is exactly exp(-U/T); they carry over between substeps and
        diffusion steps, which gives the particles inertia (ballistic instead of diffusive
        motion). `alpha` is the momentum persistence per step: alpha=0 refreshes v completely and
        reduces this step exactly to MALA with dt = h^2/2.

        Leapfrog is reversible and volume preserving on the torus, so no proposal densities (and
        no periodic-image bookkeeping) enter the acceptance. `log_h` is the per-sample log step
        size, adapted towards `target_accept` with kappa/2 (h ~ sqrt(dt)) and capped at
        `log_h_max`. `U_x`/`dUdx_x`/`dUdt_x` as in `mala_corrector_step`.

        Returns (x_new, v_new, log_h_new, mean_accept_rate, U_new, dUdx_new, dUdt_new).
        """
        h_atom = torch.exp(log_h)[batch].unsqueeze(-1)  # (num_atoms, 1)
        T_atom = temperature[batch].unsqueeze(-1)

        if U_x is None:
            x = x.detach().requires_grad_(True)
            U_x = self.energy(x, species, batch, t_, temperature) / self.sigma(t_)
            dUdx_x, dUdt_x = torch.autograd.grad(U_x.sum(), [x, t_])
            dUdx_x = dUdx_x.detach()
            dUdt_x = dUdt_x.detach()
            U_x = U_x.detach()
        x = x.detach()

        v = alpha * v + math.sqrt(1 - alpha**2) * T_atom.sqrt() * torch.randn_like(v)
        K_x = self._per_sample_sum(0.5 * v**2, batch, num_samples)

        v_half = v - 0.5 * h_atom * dUdx_x
        x_prop = (x + h_atom * v_half) % 1.0

        x_prop_g = x_prop.detach().requires_grad_(True)
        U_prop = self.energy(x_prop_g, species, batch, t_, temperature) / self.sigma(t_)
        dUdx_prop, dUdt_prop = torch.autograd.grad(U_prop.sum(), [x_prop_g, t_])
        dUdx_prop = dUdx_prop.detach()
        dUdt_prop = dUdt_prop.detach()
        U_prop = U_prop.detach()
        x_prop = x_prop.detach()

        v_prop = v_half - 0.5 * h_atom * dUdx_prop
        K_prop = self._per_sample_sum(0.5 * v_prop**2, batch, num_samples)

        log_alpha = -((U_prop + K_prop) - (U_x + K_x)) / temperature

        u = torch.rand(num_samples, device=x.device)
        accept = torch.log(u) < log_alpha
        accept_atom = accept[batch].unsqueeze(-1)
        x_new = torch.where(accept_atom, x_prop, x)
        v_new = torch.where(accept_atom, v_prop, -v)

        U_new = torch.where(accept, U_prop, U_x)
        dUdx_new = torch.where(accept_atom, dUdx_prop, dUdx_x)
        dUdt_new = torch.where(accept, dUdt_prop, dUdt_x)

        log_h_new = log_h + 0.5 * kappa * (accept.to(log_h.dtype) - target_accept)
        if log_h_max is not None:
            log_h_new = log_h_new.clamp(max=log_h_max)

        return x_new, v_new, log_h_new, accept.float().mean(), U_new, dUdx_new, dUdt_new

    @torch.compile(dynamic=True)
    def sample(
        self,
        num_samples: int,
        num_particles: int,
        num_integration_steps: int,
        temperature: float = 1.0,
        return_samples: bool = False,
        return_everything: bool = False,
        concentration: list = [1.0],
        equilibrium_steps: int = 0,
        use_adaptive_step_size: bool = False,
        adaptive_snr: float = 0.16,
        only_last_timestep: bool = False,
        corrector_method: str = "mala_legacy",
        mala_init_dt: float = 1e-5,
        mala_target_accept: float = 0.574,
        mala_kappa: float = 0.08,
        mala_dt_max: float = 3.5e-3,
        ghmc_alpha: float = 0.9,
        ghmc_target_accept: float = 0.85,
        evaluate_final: bool = False,
        predictor: str = "sde",
    ):
        """Reverse-diffusion sampling with thermodynamic integration of log Z.

        predictor: "sde" (default): Euler-Maruyama step of the reverse SDE, x += beta s / T dt + sqrt(beta dt) z;
        "ode": Euler step of the probability-flow ODE (DDIM with eta = 0), x += beta s / (2 T) dt, no noise.
        The correctors and the TI integrand are the same for both.

        The TI integrand dU/dt is evaluated at t = 1, 1 - dt, ..., dt (num_integration_steps points);
        the returned samples are at t = 0 (sigma_min). evaluate_final (only with return_everything): one
        more evaluation at t = 0 on the final samples, appended as the last row of the returned energies,
        forces and dU/dt (num_integration_steps + 1 rows), so the integral can cover [0, 1]. Default
        False: outputs unchanged.

        corrector_method (only used if equilibrium_steps > 0):
          "mala_legacy": MALA with proposal densities without minimum image (biased, see
                         `mala_corrector_step`); default, kept for backward compatibility.
          "mala":        MALA with minimum-image proposal densities and step size capped at
                         `mala_dt_max` (box units^2; 3.5e-3 = rms displacement ~0.08 box per
                         coordinate).
          "ghmc":        generalized HMC (`ghmc_corrector_step`) with momentum persistence
                         `ghmc_alpha`, step size adapted towards `ghmc_target_accept` and capped at
                         the equivalent of `mala_dt_max`; momenta are carried along the trajectory.
                         Used in the paper (ghmc_alpha=0.9, ghmc_target_accept=0.85).
          anything else: unadjusted Langevin corrector (not exact).
        All MALA/GHMC variants start from step size `mala_init_dt` and adapt with `mala_kappa`.
        """
        if predictor not in ("sde", "ode"):
            raise ValueError(f"predictor must be 'sde' or 'ode', got {predictor!r}")
        x = torch.rand((num_samples * num_particles, 3))

        # generate random configurations with given concentrations
        num_species_particles = [int(num_particles * c) for c in concentration]
        # make sure that the sum is equal to the number of particles
        num_species_particles[-1] = num_particles - sum(num_species_particles[:-1])
        species = []
        for i, n in enumerate(num_species_particles):
            species += [i] * n
        species = torch.tensor(species, device=x.device)
        species = species.repeat(num_samples)

        temp_beta = 1 / temperature

        batch = torch.repeat_interleave(torch.arange(num_samples), num_particles)

        dt = 1.0 / num_integration_steps

        t = torch.ones(num_samples) * 1.0
        log_z = torch.tensor([0.0])

        use_mala = equilibrium_steps > 0 and corrector_method in ("mala", "mala_legacy")
        use_ghmc = equilibrium_steps > 0 and corrector_method == "ghmc"
        if use_mala:
            # carried across the whole sampling loop so the learned step size persists
            # and keeps adapting as the local energy landscape changes (e.g. as t evolves)
            mala_log_dt = torch.full((num_samples,), math.log(mala_init_dt), device=x.device)
            mala_accept_rate = None
            mala_fixed = corrector_method == "mala"
            mala_log_dt_max = math.log(mala_dt_max) if mala_fixed else None
        if use_ghmc:
            # log of the leapfrog step h; h = sqrt(2 dt) is the MALA-equivalent step (alpha=0)
            ghmc_log_h = torch.full(
                (num_samples,), 0.5 * math.log(2 * mala_init_dt), device=x.device
            )
            ghmc_log_h_max = 0.5 * math.log(2 * mala_dt_max)
            # auxiliary momenta ~ exp(-v^2 / 2T), carried through predictor steps unchanged
            ghmc_v = torch.randn_like(x) * math.sqrt(temperature)

        x.requires_grad_(True)
        t.requires_grad_(True)

        # set by the MALA/GHMC corrector at the end of an iteration to the accepted state's
        # (energy/sigma, dU/dx, dU/dt) -- reused at the top of the next iteration instead
        # of a redundant fresh `self.energy` evaluation on the exact same (x, t)
        pending_energy_div_sigma = None
        pending_dUdx = None
        pending_dUdt = None

        if return_samples or return_everything:
            samples = []

        if return_everything:
            save_energy = []
            save_forces = []
            save_dlogz = []

        for i in range(num_integration_steps):
            z = torch.randn_like(x)
            x = x.detach()
            x.requires_grad_(True)
            t = t.detach()
            t.requires_grad_(True)

            if pending_dUdt is not None:
                # the previous iteration's MALA/GHMC correction already evaluated energy and
                # gradients at exactly this (x, t) as part of its accept/reject test --
                # reuse them instead of a redundant fresh `self.energy` evaluation.
                energy_div_sigma = pending_energy_div_sigma
                dUdx = pending_dUdx
                dUdt = pending_dUdt
                pending_energy_div_sigma = None
                pending_dUdx = None
                pending_dUdt = None
            else:
                temperature_batch = torch.tensor([temperature for _ in range(num_samples)]).to(
                    x.device
                )
                energy = self.energy(x, species, batch, t, temperature_batch)
                energy_div_sigma = energy / self.sigma(t)
                energy_batch_sum = energy_div_sigma.sum()

                dUdx, dUdt = torch.autograd.grad(energy_batch_sum, [x, t])

            score = -dUdx
            dlogz = dUdt

            drift = self.beta(t[0]) * score * temp_beta

            if predictor == "ode":
                x = x + 0.5 * drift * dt
            else:
                x = x + drift * dt + z * (self.beta(t[0]) * dt) ** 0.5

            x = x % 1

            def _per_sample_l2norm(
                tensor: torch.Tensor, batch: torch.Tensor, num_samples: int
            ) -> torch.Tensor:
                """L2 norm of `tensor`, grouped per-sample via PyG-style `batch` index.

                tensor: (num_nodes, ...) ; batch: (num_nodes,) with values in [0, num_samples)
                returns: (num_samples,)
                """
                flat = tensor.reshape(tensor.shape[0], -1)
                sq_sum_per_node = (flat**2).sum(dim=-1)  # (num_nodes,)
                sq_sum_per_sample = torch.zeros(
                    num_samples, device=tensor.device, dtype=tensor.dtype
                )
                sq_sum_per_sample.index_add_(0, batch, sq_sum_per_node)
                return sq_sum_per_sample.sqrt()  # (num_samples,)

            if use_mala:
                # `t_` is fixed across all substeps below (only `x` is refined), so the
                # accepted state's (energy/sigma, dU/dx, dU/dt) from substep k is exactly
                # what substep k+1 needs as its starting point -- carry it forward instead
                # of re-evaluating `self.energy` at the top of every substep.
                mala_U_x = None
                mala_dUdx_x = None
                mala_dUdt_x = None

                for _ in range(equilibrium_steps):
                    if only_last_timestep and i < num_integration_steps - 1:
                        break

                    t_ = (t.detach() - dt).requires_grad_(True)
                    temperature_batch = torch.tensor([temperature for _ in range(num_samples)]).to(
                        x.device
                    )

                    (
                        x,
                        mala_log_dt,
                        mala_accept_rate,
                        mala_U_x,
                        mala_dUdx_x,
                        mala_dUdt_x,
                    ) = self.mala_corrector_step(
                        x,
                        species,
                        batch,
                        t_,
                        temperature_batch,
                        num_samples,
                        mala_log_dt,
                        target_accept=mala_target_accept,
                        kappa=mala_kappa,
                        U_x=mala_U_x,
                        dUdx_x=mala_dUdx_x,
                        dUdt_x=mala_dUdt_x,
                        min_image=mala_fixed,
                        log_dt_max=mala_log_dt_max,
                    )

                pending_energy_div_sigma, pending_dUdx, pending_dUdt = (
                    mala_U_x,
                    mala_dUdx_x,
                    mala_dUdt_x,
                )

            elif use_ghmc:
                # same structure as the MALA branch: carry the accepted state's
                # (energy/sigma, dU/dx, dU/dt) between substeps and into the next diffusion step
                ghmc_U_x = None
                ghmc_dUdx_x = None
                ghmc_dUdt_x = None

                for _ in range(equilibrium_steps):
                    if only_last_timestep and i < num_integration_steps - 1:
                        break

                    t_ = (t.detach() - dt).requires_grad_(True)
                    temperature_batch = torch.tensor([temperature for _ in range(num_samples)]).to(
                        x.device
                    )

                    (
                        x,
                        ghmc_v,
                        ghmc_log_h,
                        _,
                        ghmc_U_x,
                        ghmc_dUdx_x,
                        ghmc_dUdt_x,
                    ) = self.ghmc_corrector_step(
                        x,
                        ghmc_v,
                        species,
                        batch,
                        t_,
                        temperature_batch,
                        num_samples,
                        ghmc_log_h,
                        alpha=ghmc_alpha,
                        target_accept=ghmc_target_accept,
                        kappa=mala_kappa,
                        U_x=ghmc_U_x,
                        dUdx_x=ghmc_dUdx_x,
                        dUdt_x=ghmc_dUdt_x,
                        log_h_max=ghmc_log_h_max,
                    )

                pending_energy_div_sigma, pending_dUdx, pending_dUdt = (
                    ghmc_U_x,
                    ghmc_dUdx_x,
                    ghmc_dUdt_x,
                )

            elif equilibrium_steps > 0:
                for _ in range(equilibrium_steps):
                    if only_last_timestep and i < num_integration_steps - 1:
                        break

                    z = torch.randn_like(x)
                    x = x.detach()
                    x.requires_grad_(True)
                    t_ = t.detach() - dt
                    t_.requires_grad_(True)
                    temperature_batch = torch.tensor([temperature for _ in range(num_samples)]).to(
                        x.device
                    )
                    energy = self.energy(x, species, batch, t_, temperature_batch)
                    energy_div_sigma = energy / self.sigma(t_)
                    energy_batch_sum = energy_div_sigma.sum()

                    dUdx, dUdt = torch.autograd.grad(energy_batch_sum, [x, t_])

                    dlogz = dUdt

                    if use_adaptive_step_size:
                        # Song & Ermon (2020), "Improved Techniques for Training
                        # Score-Based Generative Models" — adaptive Langevin step size.
                        score = -dUdx  # dU/dx points "uphill" in energy, score = -grad(U)

                        grad_norm = _per_sample_l2norm(score, batch, num_samples)  # (num_samples,)
                        noise_norm = _per_sample_l2norm(z, batch, num_samples)  # (num_samples,)

                        step_size = (adaptive_snr * noise_norm / (grad_norm + 1e-12)) ** 2 * 2
                        dt_ = step_size[batch].unsqueeze(
                            -1
                        )  # broadcast per-sample step to per-atom
                    else:
                        dt_ = 1e-4

                    x = x - dUdx * dt_ + z * (2 * temperature * dt_) ** 0.5
                    x = x % 1

            log_z = log_z + dlogz.mean() * dt
            t = t - dt

            if return_samples or return_everything:
                samples.append(x.clone())

            if return_everything:
                save_energy.append(energy_div_sigma.clone())
                save_forces.append(-dUdx.clone())
                save_dlogz.append(dlogz.clone())

        if evaluate_final and return_everything:
            # one more evaluation at exactly t = 0 (sigma_min) on the final samples
            x_final = x.detach().clone().requires_grad_(True)
            t_final = torch.zeros(num_samples, device=x.device, requires_grad=True)
            temperature_batch = torch.full((num_samples,), float(temperature), device=x.device)
            energy_div_sigma = self.energy(x_final, species, batch, t_final, temperature_batch) / self.sigma(t_final)
            dUdx, dUdt = torch.autograd.grad(energy_div_sigma.sum(), [x_final, t_final])
            save_energy.append(energy_div_sigma.detach().clone())
            save_forces.append(-dUdx.clone())
            save_dlogz.append(dUdt.clone())

        if return_samples and not return_everything:
            return x, species, log_z, torch.stack(samples)
        elif return_everything:
            return (
                x,
                species,
                log_z,
                torch.stack(samples),
                torch.stack(save_energy),
                torch.stack(save_forces),
                torch.stack(save_dlogz),
            )
        else:
            return x, species, log_z
