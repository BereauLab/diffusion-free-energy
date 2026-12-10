import hashlib
import os.path as osp
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch_geometric.data import Data, InMemoryDataset

from src.data.components.mcmc_sampler import BatchedMixedLJMCMCSampler, MixedLJMCMCSampler
from src.data.components.models import LJMixtureModel, LJMixtureModelTruncated


DEFAULT_TRUNCATION_DISTANCE = 3.0 * (1 / 6)     # LJMixtureModelTruncated default (3 sigma, box units)


def mcmc_dataset_dirname(model, concentrations, number_particles, dx, num_samples_training, num_samples_test, temperature):
    """Cache directory name of an MCMC dataset. For the default cutoff (or untruncated models) the name encodes
    the full configuration, cut at 255 characters; other cutoffs get the class, the cutoff in sigma and a hash of
    the full configuration plus the cutoff."""
    name = (f"canonical_mcmc_{model.__class__.__name__}_{concentrations}_{number_particles}_{dx}_{num_samples_training}_"
            f"{num_samples_test}_{temperature}_{hashlib.md5(model.sigma.detach().cpu().numpy().tobytes()).hexdigest()}_"
            f"{hashlib.md5(model.eps.detach().cpu().numpy().tobytes()).hexdigest()}")
    trunc = getattr(model, "truncation_distance", None)
    if trunc is None or abs(float(trunc) - DEFAULT_TRUNCATION_DISTANCE) < 1e-12:
        return name[:255]
    rc_sigma = float(trunc) / float(torch.as_tensor(model.sigma).flatten()[0])
    digest = hashlib.md5(f"{name}_truncation{float(trunc)!r}".encode()).hexdigest()
    return f"canonical_mcmc_{model.__class__.__name__}_rc{rc_sigma:.4g}sigma_{temperature}_{digest}"


class LJMixtureMCMCDataset(InMemoryDataset):
    def __init__(
        self,
        root: str,
        train: bool = True,
        concentrations: list[list[float]] = [[0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.8, 0.2]],
        model: LJMixtureModelTruncated
        | LJMixtureModel = LJMixtureModel(
            num_species=2,
            sigma=torch.tensor([[1 / 6, 1 / 6], [1 / 6, 1 / 6]]),
            eps=torch.tensor([[0.4, 0.7 * 0.4], [0.7 * 0.4, 0.4]]),
        ),
        number_particles: list[int] = [
            int(0.6 * 216),
            int(0.6 * 216),
            int(0.6 * 216),
            int(0.6 * 216),
        ],
        dx: list[float] = [7e-6, 7e-6, 7e-6, 7e-6],
        num_samples_training: list[int] = [30000, 30000, 30000, 30000],
        num_samples_test: list[int] = [2000, 2000, 2000, 2000],
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        pre_filter: Optional[Callable] = None,
        temperature: float = 1.0,
    ):
        # The root directory name should add the dataset configuration
        root = osp.join(root, mcmc_dataset_dirname(model, concentrations, number_particles, dx, num_samples_training,
                                                   num_samples_test, temperature))
        self.concentrations = concentrations
        self.num_particles = number_particles
        self.dx = dx
        self.model = model
        self.num_samples_training = num_samples_training
        self.num_samples_test = num_samples_test
        self.temperature = temperature

        # check if everything has the right shapes
        assert (
            len(self.dx) == len(self.num_samples_training) == len(self.num_samples_test)
        ), "The length of the lists should be the same"
        for c in self.concentrations:
            assert (
                len(c) == model.num_species
            ), "The length of the concentration list should be equal to the number of species in the model"
            assert abs(sum(c) - 1.0) < 1e-5, "The concentrations should sum to 1"

        assert len(self.num_particles) == len(
            self.concentrations
        ), "The length of number_particles should be equal to the length of concentrations"

        super().__init__(root, transform, pre_transform, pre_filter)
        path = self.processed_paths[0] if train else self.processed_paths[1]
        self.data, self.slices = torch.load(path)

    @property
    def raw_file_names(self) -> List[str]:
        return []

    @property
    def processed_file_names(self) -> List[str]:
        return ["training.pt", "test.pt"]

    def download(self):
        warnings.warn("Downloading not implemented")

    def process(self):
        torch.save(self.process_set("train"), self.processed_paths[0])
        torch.save(self.process_set("test"), self.processed_paths[1])

    def _sample_all(self, num_samples_list, label):
        """Runs MixedLJMCMCSampler for every (concentration, N, dx) combination
        in this dataset's config, returning (samples, species) per combination
        in the original index order -- same result as calling
        MixedLJMCMCSampler(...).sample() once per combination sequentially,
        but combinations that share the same (N, dx, num_samples) run as one
        parallel BatchedMixedLJMCMCSampler call instead of one after another
        (they're independent chains, so this changes nothing about what gets
        sampled, only how many run at once). Groups of size 1 fall back to the
        plain single-chain sampler -- no need for batching machinery there.
        """
        groups: Dict[Tuple, List[int]] = {}
        for i in range(len(self.concentrations)):
            key = (self.num_particles[i], self.dx[i], num_samples_list[i])
            groups.setdefault(key, []).append(i)

        results = [None] * len(self.concentrations)
        for (N, dx, num_samples), indices in groups.items():
            concs_for_group = [self.concentrations[i] for i in indices]
            print(
                f"Generate {label} dataset for N={N}, dx={dx}, num_samples={num_samples}: "
                f"{len(indices)} concentration(s) {concs_for_group}"
            )
            if len(indices) == 1:
                sampler = MixedLJMCMCSampler(
                    self.model,
                    num_samples=num_samples,
                    number_particles=N,
                    dx=dx,
                    temperature=self.temperature,
                    concentrations=concs_for_group[0],
                )
                samples, species = sampler.sample(return_species=True)
                results[indices[0]] = (samples, species)
            else:
                batched_sampler = BatchedMixedLJMCMCSampler(
                    self.model,
                    concentrations_list=concs_for_group,
                    number_particles=N,
                    dx=dx,
                    num_samples=num_samples,
                    temperature=self.temperature,
                )
                per_chain_samples, per_chain_species = batched_sampler.sample(return_species=True)
                for idx, samples, species in zip(indices, per_chain_samples, per_chain_species):
                    results[idx] = (samples, species)

        return results

    def process_set(self, dataset: str) -> Tuple[Data, Dict[str, Tensor]]:
        data_list = []

        if dataset == "train":
            print("Generate training dataset")
            all_results = self._sample_all(self.num_samples_training, "training")
            for i, c in enumerate(self.concentrations):
                samples, species = all_results[i]
                for j in range(len(samples)):
                    data = Data(
                        pos=torch.Tensor(samples[j]).to(torch.float),
                        species=torch.tensor(species[j], dtype=torch.long),
                        temperature=torch.tensor([self.temperature], dtype=torch.float),
                        num_particles=torch.tensor([self.num_particles], dtype=torch.long),
                    )
                    data_list.append(data)

        elif dataset == "test":
            print("Generate test dataset")
            all_results = self._sample_all(self.num_samples_test, "test")
            for i, c in enumerate(self.concentrations):
                samples, species = all_results[i]
                for j in range(len(samples)):
                    data = Data(
                        pos=torch.Tensor(samples[j]).to(torch.float),
                        species=torch.tensor(species[j], dtype=torch.long),
                        temperature=torch.tensor([self.temperature], dtype=torch.float),
                        num_particles=torch.tensor([self.num_particles], dtype=torch.long),
                    )
                    data_list.append(data)
        else:
            raise ValueError("Unknown dataset")

        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        return self.collate(data_list)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({len(self)})"
