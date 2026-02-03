import argparse
import os
from typing import Any, Dict

import yaml


def dict2namespace(config: Dict[str, Any]) -> argparse.Namespace:
    """
    Recursively convert a dict into argparse.Namespace.
    """
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            setattr(namespace, key, dict2namespace(value))
        else:
            setattr(namespace, key, value)
    return namespace


def load_config(config_path: str) -> argparse.Namespace:
    """
    Load YAML config and convert into Namespace.
    """
    with open(os.path.join(config_path), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return dict2namespace(config)

