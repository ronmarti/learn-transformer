import lightning as L
import torch

from training.data import DummyDataModule
from training.export import load_safetensors, save_safetensors
from training.lit_module import LitClassifier


def test_forward_returns_one_logit_per_class():
    model = LitClassifier(input_dim=8, num_classes=4)
    assert model(torch.randn(5, 8)).shape == (5, 4)


def test_model_learns_and_checkpoint_reloads(tmp_path):
    L.seed_everything(0)
    data = DummyDataModule(num_samples=1000, num_workers=0)
    model = LitClassifier(learning_rate=1e-2)
    trainer = L.Trainer(
        max_epochs=3,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(model, datamodule=data)
    metrics = trainer.test(model, datamodule=data)[0]
    assert metrics["test/accuracy"] > 0.7  # Guessing scores about 0.33.

    path = tmp_path / "model.ckpt"
    trainer.save_checkpoint(path)
    restored = LitClassifier.load_from_checkpoint(path, map_location="cpu").eval()
    x = torch.randn(4, 20)
    assert torch.equal(restored(x), model.cpu().eval()(x))


def test_safetensors_round_trip(tmp_path):
    model = LitClassifier(input_dim=8, hidden_dim=16, num_classes=4).eval()
    path = tmp_path / "model.safetensors"
    save_safetensors(model, path)
    x = torch.randn(5, 8)
    assert torch.equal(load_safetensors(path)(x), model(x))
