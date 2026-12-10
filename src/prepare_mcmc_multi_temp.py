"""Helper for src/learn_gauge.py: find the folder logs/train/runs/<log_number>_* of a training run."""

import argparse
import hashlib
import multiprocessing
import os
import os.path as osp
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import hydra.utils
import rootutils
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Data, InMemoryDataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

# this import registers custom omegaconf resolvers (e.g. ${eval:...}) used in saved configs
import src.utils.omegaconf_resolvers  # noqa: E402

from src.data.components.mcmc_sampler import MixedLJMCMCSampler  # noqa: E402


def find_run_folder(log_number: str) -> pathlib.Path:
    base_path = (
        pathlib.Path(rootutils.find_root(__file__, indicator=".project-root"))
        / "logs"
        / "train"
        / "runs"
    )
    matching = [f for f in os.listdir(base_path) if f.startswith(f"{log_number}_")]
    if len(matching) == 0:
        raise ValueError(f"No folder found starting with {log_number}_ in {base_path}")
    if len(matching) > 1:
        raise ValueError(
            f"Multiple folders found starting with {log_number}_ in {base_path}: {matching}"
        )
    return base_path / matching[0]
