# PyTorch Lightning base

A starting point for deep learning projects: a small three-layer network trained with [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/), TensorBoard logging, Poetry dependencies and a GPU dev container. Fork it and replace the dummy parts.

## Get started

You need Docker, VS Code with the Dev Containers extension, and an NVIDIA GPU with its driver and the NVIDIA Container Toolkit (on Windows, Docker Desktop with WSL2). Without a GPU, remove `--gpus=all` from `.devcontainer/devcontainer.json` and change `--extras cuda` to `--extras cpu` in `.devcontainer/Dockerfile`.

1. Fork and clone this repository.
2. Set your project's `name`, `description` and `authors` in `pyproject.toml`.
3. Open the folder in VS Code and run **Dev Containers: Reopen in Container**. Dependencies are installed during the build.
4. Train the dummy model:

   ```sh
   poetry run python -m training.train
   ```

5. Watch the results at [http://localhost:6006](http://localhost:6006):

   ```sh
   poetry run tensorboard --logdir runs
   ```

To work without the container, install Python 3.11+ and Poetry, then run `poetry install --extras cuda` or `poetry install --extras cpu`.

## Make it yours

| File | What to change |
|---|---|
| `training/network.py` | The architecture, in plain PyTorch |
| `training/data.py` | The dataset and its train/validation/test splits |
| `training/lit_module.py` | The loss, metrics, optimizer and learning-rate schedule |
| `training/train.py` | Command-line options, callbacks and trainer settings |

## Everyday commands

```sh
poetry run python -m training.train --help            # all options
poetry run python -m training.train --fast-dev-run    # one batch, to catch bugs quickly
poetry run python -m training.train --max-epochs 50 --precision 16-mixed --run-name my-idea
poetry run python -m training.train --max-epochs 50 --precision 16-mixed --run-name my-idea --resume runs/my-idea/version_0/checkpoints/last.ckpt
poetry run python -m training.train --save-safetensors # also export the best weights
poetry run python -m pytest                           # tests
poetry run ruff check --fix && poetry run ruff format   # lint and format
poetry add <package> --lock && poetry install --extras cuda   # new dependency
```

Always pass `--extras cuda` to `poetry install`, and use `--lock` with `poetry add`. Without them, Poetry switches PyTorch to the CPU build.

To continue an interrupted run, repeat its original options and add `--resume`, as above. Keep `--max-epochs` the same, because the learning-rate schedule is restored from the checkpoint.

Each run is saved in `runs/<run-name>/version_<n>/`, with its logs, hyperparameters, and the `best.ckpt` and `last.ckpt` checkpoints. Training stops early when the validation loss has not improved for five epochs, then tests the best checkpoint.

Load a trained model with:

```python
from training.lit_module import LitClassifier

model = LitClassifier.load_from_checkpoint("runs/baseline/version_0/checkpoints/best.ckpt")
model.eval()
```

With `--save-safetensors`, the best weights are also saved as `best.safetensors`, next to `best.ckpt`. This file holds only the network, so use it for inference or sharing, and the `.ckpt` files to resume training:

```python
from training.export import load_safetensors

network = load_safetensors("runs/baseline/version_0/checkpoints/best.safetensors")
```

If you change the arguments of `Network`, update the `keys` in `training/export.py` to match.

## Upgrade dependencies

`poetry.lock` records the exact version of every package, so each build gets the same environment. Keep it in git and don't delete it: the Docker builds need it. Upgrade from a terminal inside the running dev container instead.

1. Commit your work, including the current `poetry.lock`, so you can go back to it.
2. Update the lock file:

   ```sh
   poetry show --outdated --top-level   # see what is out of date
   poetry update <package> --lock       # upgrade one package
   poetry lock --regenerate             # or upgrade everything
   ```

3. Install the new versions and check that everything still works:

   ```sh
   poetry install --extras cuda
   poetry run python -m pytest
   poetry run python -m training.train --fast-dev-run
   ```

4. If it works, commit `poetry.lock`. If not, go back to the old versions:

   ```sh
   git restore poetry.lock
   poetry install --extras cuda
   ```

These commands stay within the version ranges in `pyproject.toml`. To go beyond a range, edit it there first, then start from step 2.

PyTorch is pinned to an exact version. To upgrade it, change `torch (==...)` in `pyproject.toml`. If the new version uses a different CUDA release, also change the `pytorch-cuda` URL there (`cu132` means CUDA 13.2). Update the `FROM pytorch/pytorch:...` image in `.devcontainer/Dockerfile` to match, then rebuild the dev container.

## Train in a production image

```sh
docker compose up --build                                                       # CPU
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml up --build     # NVIDIA GPU
```

Results are written to `runs/` on the host.

## License

[MIT](LICENSE)
