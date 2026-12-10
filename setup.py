#!/usr/bin/env python

from setuptools import find_packages, setup

setup(
    name="diffusion-free-energy",
    version="1.0.0",
    description="Free-energy equations of state from energy-based diffusion models",
    author="Gerrit Gerhartz",
    install_requires=["lightning", "hydra-core"],
    packages=find_packages(),
    # use this to customize global commands available in the terminal after installing the package
    entry_points={
        "console_scripts": [
            "train_command = src.train:main",
        ]
    },
)
