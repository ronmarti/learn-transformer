"""Saving and loading trained networks in the safetensors format."""

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_model, save_model

from training.lit_module import LitClassifier
from training.network import Network


def save_safetensors(model: LitClassifier, path: str | Path) -> None:
    """Save the network weights, with the settings needed to rebuild it as metadata."""
    keys = ("input_dim", "hidden_dim", "num_classes", "dropout")
    config = {key: model.hparams[key] for key in keys}
    # Safetensors metadata only holds strings, hence the JSON.
    save_model(model.network, str(path), metadata={"config": json.dumps(config)})


def load_safetensors(path: str | Path, device: str = "cpu") -> Network:
    """Rebuild the network from a file written by save_safetensors, ready for inference."""
    with safe_open(str(path), framework="pt") as file:
        config = json.loads(file.metadata()["config"])
    network = Network(**config).to(device)
    load_model(network, str(path), device=device)
    return network.eval()
