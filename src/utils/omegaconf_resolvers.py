import hashlib
import os
import re

from omegaconf import OmegaConf

from src.utils.counter_file import get_and_increment_counter

OmegaConf.register_new_resolver("eval", lambda x: eval(x))

# register a resolver that counts the number of runs in a directory
OmegaConf.register_new_resolver(
    "dir_counter",
    lambda path, length=2: str(
        get_and_increment_counter(os.path.join(path, ".run_counter"))
    ).zfill(length),
)


def create_and_return_dir(path):
    """Creates a directory and returns it."""
    os.makedirs(path, exist_ok=False)
    return path


OmegaConf.register_new_resolver("create_and_return_dir", create_and_return_dir)


def slash_to_backslash(path: str) -> str:
    """Converts slashes to backslashes."""
    return path.replace("/", "\\")


OmegaConf.register_new_resolver("slash_to_backslash", slash_to_backslash)


def _get_leaf_key(full_key: str) -> str:
    """Returns the leaf key of a full key: "key1.subkey1/subsubkey1" -> "subsubkey1" """
    return full_key.split(".")[-1].split("/")[-1]


def leafs_only_override_dirname(overrides_string: str) -> str:
    """Converts an override string of the form
    "key1.subkey1=value1,key2=value2,key3/subkey3=value3" to a more compact form "subkey1=value1,
    key2=value2, subkey3=value3".

    Args:
        overrides_string (str): The override string to compactify, as returned by ``${hydra.job.override_dirname}``.

    Returns:
        str: The compactified override string.
    """
    return ", ".join(
        [
            f'{_get_leaf_key(override.split("=")[0])}={override.split("=")[-1]}'
            for override in re.split(r",\s*(?![^[)]*\])", overrides_string)
        ]
    )


OmegaConf.register_new_resolver("leafs_only_override_dirname", leafs_only_override_dirname)


def values_only_override_dirname(overrides_string: str) -> str:
    """Converts an override string of the form
    "key1.subkey1=value1,key2=value2,key3/subkey3=value3" to a more compact form "value1, value2,
    value3".

    Args:
        overrides_string (str): The override string to compactify, as returned by ``${hydra.job.override_dirname}``.

    Returns:
        str: The compactified override string.
    """
    return ", ".join(
        [override.split("=")[-1] for override in re.split(r",\s*(?![^[)]*\])", overrides_string)]
    )


OmegaConf.register_new_resolver("values_only_override_dirname", values_only_override_dirname)


MAX_OVERRIDE_DIRNAME = 180


def smart_override_dirname(overrides_string: str) -> str:
    """Converts an override string of the form
    "key1.subkey1=value1,key2=value2,key3/subkey3=value3" to a directory name
    "subkey1-value1__key2-value2__subkey3-value3" (leaf key and value of every override joined by "__",
    slashes replaced by backslashes). Names longer than MAX_OVERRIDE_DIRNAME bytes are cut and end in
    "__" plus the first 8 hex digits of the MD5 hash of the full override string.

    Args:
        overrides_string (str): The override string to compactify, as returned by ``${hydra.job.override_dirname}``.

    Returns:
        str: The compactified override string.
    """
    # If the length is less than 3, there can't be an override with a = sign
    if len(overrides_string) < 3:
        return ""
    result = []

    for override in re.split(r",\s*(?![^[)]*\])", overrides_string):
        full_key, value = override.split("=")
        # check if value is numeric
        try:
            float(value)
            result.append(f"{_get_leaf_key(full_key)}-{value}")
        except ValueError:
            try:
                bool(value)
                result.append(f"{_get_leaf_key(full_key)}-{value}")
            except ValueError:
                result.append(value)

    name = "__".join(result).replace("/", "\\")
    # a path component may have at most 255 bytes; leave room for the run counter and task name in front.
    # Longer names are cut and tagged with a hash of the full override string (still unique per run).
    if len(name.encode()) > MAX_OVERRIDE_DIRNAME:
        digest = hashlib.md5(overrides_string.encode()).hexdigest()[:8]
        name = name.encode()[: MAX_OVERRIDE_DIRNAME - 10].decode(errors="ignore") + "__" + digest
    return name


OmegaConf.register_new_resolver("smart_override_dirname", smart_override_dirname)
