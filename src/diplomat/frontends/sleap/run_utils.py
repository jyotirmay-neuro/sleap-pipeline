from inspect import signature
from pathlib import Path
from typing import Optional, Type

from diplomat.processing import Config, Predictor
from diplomat.utils.lazy_import import resolve_lazy_imports

from .sleap_imports import omegaconf, sleap_nn

TRAINING_CONFIG_NAME = "training_config.yaml"


def _dict_get_path(dict_obj, key, default=None):
    """Walk a key path through nested mappings.

    Handles OmegaConf containers as well as plain dicts: sleap-nn hands back
    ``DictConfig`` objects, which are not ``dict`` instances, so an isinstance
    check against ``dict`` would make every lookup silently return the default.
    """
    for k_p in key:
        if dict_obj is None:
            return default
        try:
            if k_p not in dict_obj:
                return default
            dict_obj = dict_obj[k_p]
        except (TypeError, KeyError, AttributeError):
            return default

    return default if dict_obj is None else dict_obj


def _find_key_nested(data: dict, key: str, default=None):
    for k, v in data.items():
        if k == key:
            return v
        if isinstance(v, dict):
            guess = _find_key_nested(v, key)
            if guess is not None:
                return guess

    return default


def _paths_to_str(paths):
    if isinstance(paths, (list, tuple)):
        return [str(p) for p in paths]
    else:
        return [str(paths)]


@resolve_lazy_imports
def _load_model_configs(model_paths):
    """Load the training config of each model directory passed.

    Returns a list of ``(model_directory, config)`` pairs. Accepts either a
    model directory or a direct path to its ``training_config.yaml``.
    """
    cfgs = []

    for model_path in model_paths:
        path = Path(model_path)

        if path.is_dir():
            config_path = path / TRAINING_CONFIG_NAME
        else:
            config_path = path
            path = path.parent

        if not config_path.is_file():
            raise FileNotFoundError(
                f"No {TRAINING_CONFIG_NAME} found for model: {model_path}"
            )

        cfgs.append((str(path), omegaconf.OmegaConf.load(str(config_path))))

    return cfgs


def _get_default_value(func, attr, fallback):
    param = signature(func).parameters.get(attr, None)
    return fallback if (param is None) else param.default


def _get_predictor_settings(
    predictor_cls: Type[Predictor], user_passed_settings
) -> Optional[Config]:
    settings_backing = predictor_cls.get_settings()

    if settings_backing is None:
        return None

    return Config(user_passed_settings, settings_backing)
