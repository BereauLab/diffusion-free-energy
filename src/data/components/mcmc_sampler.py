import torch

from src.data.components.models import LJModel
from src.utils.periodicity import DistL2OnTorus


class MixedLJMCMCSampler:
    def __init__(
        self,
        model,
        num_samples=1000,
        burn_in=4000,
        concentrations=[1.0],
        number_particles=100,
        dx=4e-6,
        temperature=1.0,
    ):
        self.model = model
        self.num_samples = num_samples
        self.burn_in = burn_in
        self.concentration = concentrations
        assert sum(self.concentration) == 1.0, "The concentration should sum to 1.0"
        self.num_species = len(concentrations)
        self.number_particles = number_particles
        self.dx = dx
        self.temperature = temperature

    def interaction(self, x, species):
        r2 = DistL2OnTorus(x)
        r2 = r2 + torch.eye(x.shape[0], device=x.device)
        U = self.model.U_ij(r2, species)
        return U

    def U(self, x, species):
        potential = self.model.U_x(x, species)
        mask = 1 - torch.eye(x.shape[0], device=x.device)
        interaction = (self.interaction(x, species) * mask).sum()
        return potential + interaction

    def _local_energy(self, x, species, j):
        """O(N) energy of particle j against every other particle -- the standard
        single-particle-move MC shortcut, used instead of two full O(N^2) U()
        calls per proposed move. Doubled to match U()'s own (i,j)+(j,i)
        double-counting convention: for any state, U(x,species) equals
        _local_energy(x,species,j) + (energy of every pair not involving j), and
        that second term is identical for x_curr/x_prop when only particle j
        moves, so it cancels exactly in the Metropolis U_diff.

        Delegates the actual pairwise formula to the model's own U_ij_row, so
        it's automatically correct for (and only for) whatever model classes
        implement it -- no guessing based on attribute types here. Returns
        None if the model doesn't implement U_ij_row, signalling the caller
        to fall back to the exact (but O(N^2)) `U()` computation instead of
        risking a silently-wrong fast path for an unverified model class.
        """
        diff = x - x[j]
        diff = torch.remainder(diff + 0.5, 1.0) - 0.5
        r2 = (diff**2).sum(-1)
        r2[j] = 1.0  # placeholder; excluded via mask below

        try:
            U_ij_row = self.model.U_ij_row(r2, species[j], species)
        except NotImplementedError:
            return None

        mask = torch.ones_like(U_ij_row)
        mask[j] = 0.0
        return 2 * (U_ij_row * mask).sum()

    def propose(self, x):
        x_prop = x.clone()
        z = torch.randn(x.shape, device=x.device) * torch.sqrt(torch.tensor(2 * self.dx))

        x_prop = x_prop + z
        x_prop = x_prop % 1
        return x_prop

    def init_positions(self, device):
        pos = torch.rand(self.number_particles, 3, device=device)

        num_species_particles = [int(self.number_particles * c) for c in self.concentration]
        # make sure that the sum is equal to the number of particles
        num_species_particles[-1] = self.number_particles - sum(num_species_particles[:-1])
        species = []
        for i, n in enumerate(num_species_particles):
            species += [i] * n
        species = torch.tensor(species, device=device)

        # def a loss function to spread the particles with the DistL2OnTorus function
        def loss_fn(pos):
            D = DistL2OnTorus(pos)
            mask = 1 - torch.eye(pos.shape[0], device=device)
            return ((1 / (D + 1e-4)) * mask).sum()

        optimizer = torch.optim.Adam([pos], lr=1e-4)

        def move(pos, optimizer):
            optimizer.zero_grad()
            pos.requires_grad = True
            loss = loss_fn(pos)
            loss.backward()
            optimizer.step()
            pos.data = pos.data % 1

            return pos, optimizer

        for i in range(10000):
            pos, optimizer = move(pos, optimizer)
            print(f"Init positions step {i}/10000          ", end="\r")

        return pos, species

    def sample(self, return_species=False):
        device = torch.device("cpu")

        # Initialize the positions
        pos, species = self.init_positions(device)

        x_curr = pos
        x_curr.requires_grad = False
        samples = []
        i = 0

        # Use the O(N) local-energy shortcut instead of two full O(N^2) U()
        # calls per proposed move, but only if (a) _local_energy actually
        # supports this model (returns a real value, not None) and (b) U_x is
        # identically zero for this model/state, so leaving it out of the
        # local-energy computation is exact rather than an approximation.
        use_fast_path = False
        test_local = self._local_energy(x_curr, species, 0)
        if test_local is not None:
            u_x_val = self.model.U_x(x_curr, species)
            if not torch.is_tensor(u_x_val) or torch.all(u_x_val == 0):
                use_fast_path = True

        while i < self.num_samples + self.burn_in:
            for j in range(len(x_curr)):
                x_prop = x_curr.clone()
                x_prop[j] = self.propose(x_curr[j])

                # calculate the energy of the current and proposed state
                if use_fast_path:
                    U_curr = self._local_energy(x_curr, species, j)
                    U_prop = self._local_energy(x_prop, species, j)
                else:
                    U_curr = self.U(x_curr, species)
                    U_prop = self.U(x_prop, species)

                U_diff = U_prop - U_curr

                acc_prob = torch.exp(-U_diff / self.temperature)
                rand = torch.rand(1, device=device)

                if rand < acc_prob:
                    x_curr[j] = x_prop[j]

            if i >= self.burn_in:
                samples.append((x_curr.clone(), species.clone()))
            i += 1
            print(f"Sample {i}/{self.num_samples + self.burn_in}                 ", end="\r")

        if return_species:
            return [s[0] for s in samples], [s[1] for s in samples]
        else:
            return [s[0] for s in samples]


class BatchedMixedLJMCMCSampler:
    """Runs several independent MixedLJMCMCSampler chains in parallel, as one
    batched tensor operation, instead of one after another -- valid whenever
    the chains share the same model/number_particles/dx/temperature and only
    differ in concentration (hence species assignment). Same O(N) local-energy
    shortcut as MixedLJMCMCSampler._local_energy, generalized with a leading
    batch dimension; raises NotImplementedError for models without U_ij_row
    (use MixedLJMCMCSampler for those).

    Batching changes how the global RNG stream is consumed (all B chains draw
    their proposal noise for a given move in one call), so trajectories differ
    from running the chains separately; each chain is still valid Metropolis
    MCMC sampling of its own target distribution.
    """

    def __init__(
        self,
        model,
        concentrations_list,
        number_particles,
        dx,
        num_samples=1000,
        burn_in=4000,
        temperature=1.0,
    ):
        for c in concentrations_list:
            assert abs(sum(c) - 1.0) < 1e-8, "Each concentration list should sum to 1.0"
        self.model = model
        self.concentrations_list = concentrations_list
        self.batch_size = len(concentrations_list)
        self.number_particles = number_particles
        self.dx = dx
        self.num_samples = num_samples
        self.burn_in = burn_in
        self.temperature = temperature

    def _local_energy_batch(self, x, species, j):
        """Same formula as MixedLJMCMCSampler._local_energy, generalized with a
        leading batch dimension: x is (B,N,3), species is (B,N). Returns a
        (B,) tensor, or None if the model doesn't implement U_ij_row (mirrors
        MixedLJMCMCSampler._local_energy's fallback rule). Relies on
        U_ij_row's own s_fixed.unsqueeze(-1) broadcasting to handle the batch
        dimension correctly -- the same method serves both the single-chain
        and batched callers."""
        diff = x - x[:, j : j + 1, :]
        diff = torch.remainder(diff + 0.5, 1.0) - 0.5
        r2 = (diff**2).sum(-1)  # (B,N)
        r2[:, j] = 1.0

        try:
            U_ij_row = self.model.U_ij_row(r2, species[:, j], species)
        except NotImplementedError:
            return None

        mask = torch.ones_like(U_ij_row)
        mask[:, j] = 0.0
        return 2 * (U_ij_row * mask).sum(-1)  # (B,)

    def _init_positions_batch(self, device):
        B, N = self.batch_size, self.number_particles
        pos = torch.rand(B, N, 3, device=device)

        species_list = []
        for c in self.concentrations_list:
            num_species_particles = [int(N * ci) for ci in c]
            num_species_particles[-1] = N - sum(num_species_particles[:-1])
            species = []
            for i, n in enumerate(num_species_particles):
                species += [i] * n
            species_list.append(species)
        species = torch.tensor(species_list, device=device)  # (B,N)

        eye = torch.eye(N, device=device).unsqueeze(0)

        def loss_fn(pos):
            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            diff = torch.remainder(diff + 0.5, 1.0) - 0.5
            D = (diff**2).sum(-1)
            mask = 1 - eye
            return ((1 / (D + 1e-4)) * mask).sum()

        pos.requires_grad_(True)
        optimizer = torch.optim.Adam([pos], lr=1e-4)
        for i in range(10000):
            optimizer.zero_grad()
            loss = loss_fn(pos)
            loss.backward()
            optimizer.step()
            pos.data = pos.data % 1
            print(f"Init positions step {i}/10000          ", end="\r")

        return pos.detach(), species

    def sample(self, return_species=False):
        device = torch.device("cpu")
        B, N = self.batch_size, self.number_particles

        x_curr, species = self._init_positions_batch(device)
        samples = []
        i = 0

        use_fast_path = self._local_energy_batch(x_curr, species, 0) is not None
        if use_fast_path:
            u_x_val = self.model.U_x(x_curr, species)
            use_fast_path = not torch.is_tensor(u_x_val) or torch.all(u_x_val == 0)
        if not use_fast_path:
            raise NotImplementedError(
                "BatchedMixedLJMCMCSampler only supports model types recognized by "
                "_local_energy_batch (LJModel, LJMixtureModel, LJMixtureModelTruncated) "
                "-- fall back to sequential MixedLJMCMCSampler calls for other model types."
            )

        noise_scale = torch.sqrt(torch.tensor(2 * self.dx))

        while i < self.num_samples + self.burn_in:
            for j in range(N):
                z = torch.randn(B, 3, device=device) * noise_scale
                x_prop = x_curr.clone()
                x_prop[:, j] = (x_prop[:, j] + z) % 1.0

                U_curr = self._local_energy_batch(x_curr, species, j)
                U_prop = self._local_energy_batch(x_prop, species, j)
                U_diff = U_prop - U_curr

                acc_prob = torch.exp(-U_diff / self.temperature)
                rand = torch.rand(B, device=device)
                accept = rand < acc_prob
                x_curr[:, j] = torch.where(accept.unsqueeze(-1), x_prop[:, j], x_curr[:, j])

            if i >= self.burn_in:
                samples.append((x_curr.clone(), species.clone()))
            i += 1
            print(f"Sample {i}/{self.num_samples + self.burn_in}                 ", end="\r")

        # reshape into per-chain (per-concentration) lists, matching what B
        # separate MixedLJMCMCSampler.sample(return_species=True) calls would
        # each return
        per_chain_samples = [[s[0][b] for s in samples] for b in range(B)]
        per_chain_species = [[s[1][b] for s in samples] for b in range(B)]

        if return_species:
            return per_chain_samples, per_chain_species
        else:
            return per_chain_samples


if __name__ == "__main__":
    model = LJModel()
    sampler = MixedLJMCMCSampler(model, num_samples=10, burn_in=100, number_particles=10)
    samples = sampler.sample()
    print(samples)
