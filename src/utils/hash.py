import hashlib


def hash_free_energy_config(
    config_dict,
    mala_kappa_cfg=None,
    use_gauge=False,
    corrector_method="mala_legacy",
    ghmc_alpha=0.9,
    integrate_to_zero=False,
):
    """MD5 hash of the free-energy dataset configuration (diffusion_steps, volume, sample_polygon,
    sample_mode, sample_mode_args). Non-default options are appended before hashing; the defaults add
    nothing:
      - mala_kappa_cfg, if enabled: "_kappa_<slope>_<intercept>"
      - use_gauge (gauge checkpoint from src/learn_gauge.py, see gauge_checkpoint_name): "_gauge" for
        True, "_gauge_<name>" for a named gauge such as "sigw"
      - corrector_method != "mala_legacy": "_corrector_<method>", plus "_alpha_<ghmc_alpha>" for "ghmc"
        ("mala_legacy" is the MALA corrector whose proposal densities ignore the periodic boundary)
      - integrate_to_zero (TI integral over [0, 1], see create_free_energy_dataset.integrate_dlogz): "_tzero"
    """

    hash_input = f"{config_dict.diffusion_steps}_{config_dict.volume}_{config_dict.sample_polygon}_{config_dict.sample_mode}_{config_dict.sample_mode_args}"
    if mala_kappa_cfg is not None and mala_kappa_cfg.get("enabled", False):
        hash_input += f"_kappa_{mala_kappa_cfg.slope}_{mala_kappa_cfg.intercept}"
    if use_gauge:
        hash_input += "_gauge" + ("" if use_gauge is True else f"_{use_gauge}")
    if corrector_method != "mala_legacy":
        hash_input += f"_corrector_{corrector_method}"
        if corrector_method == "ghmc":
            hash_input += f"_alpha_{ghmc_alpha}"
    if integrate_to_zero:
        hash_input += "_tzero"
    # Create an MD5 hash of the configuration string
    hash_value = hashlib.md5(hash_input.encode()).hexdigest()
    return hash_value


def gauge_checkpoint_name(use_gauge) -> str:
    """Checkpoint of the diffusion model: false -> last.ckpt, true -> last_gauge.ckpt (src/learn_gauge.py default
    output), a name such as "sigw" or "plain" -> last_gauge_<name>.ckpt (learn_gauge.py output=last_gauge_<name>.ckpt)."""
    if not use_gauge:
        return "last.ckpt"
    return "last_gauge.ckpt" if use_gauge is True else f"last_gauge_{use_gauge}.ckpt"


def free_energy_dataset_filename(hash_value: str, equilibrium_steps: int, free_energy_error: bool = False) -> str:
    """free_energy_dataset_<hash>[_<equilibrium_steps>][_err].h5; the "_err" suffix (free_energy_error) keeps
    datasets with per-sample errors apart from the others without changing the hash."""
    stem = f"free_energy_dataset_{hash_value}" + ("" if equilibrium_steps == 0 else f"_{equilibrium_steps}")
    return stem + ("_err" if free_energy_error else "") + ".h5"
