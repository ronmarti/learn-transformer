"""Datasets and data loaders."""

import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split


class DummyDataModule(L.LightningDataModule):
    """Serves a synthetic classification dataset. Replace it with your own data."""

    def __init__(
        self,
        num_samples: int = 6000,
        input_dim: int = 20,
        num_classes: int = 3,
        batch_size: int = 64,
        num_workers: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage: str) -> None:
        """Create the splits. For real data, download files in prepare_data() instead."""
        if hasattr(self, "train_set"):
            return
        # A dedicated generator keeps the splits identical across runs and processes.
        generator = torch.Generator().manual_seed(self.hparams.seed)
        centers = torch.randn(self.hparams.num_classes, self.hparams.input_dim, generator=generator)
        y = torch.randint(
            self.hparams.num_classes, (self.hparams.num_samples,), generator=generator
        )
        noise = torch.randn(self.hparams.num_samples, self.hparams.input_dim, generator=generator)
        dataset = TensorDataset(centers[y] + 1.5 * noise, y)
        self.train_set, self.val_set, self.test_set = random_split(
            dataset, [0.8, 0.1, 0.1], generator=generator
        )

    def train_dataloader(self) -> DataLoader:
        """Return the shuffled training batches."""
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """Return the validation batches."""
        return self._loader(self.val_set)

    def test_dataloader(self) -> DataLoader:
        """Return the test batches."""
        return self._loader(self.test_set)

    def _loader(self, dataset: Dataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            persistent_workers=self.hparams.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )
