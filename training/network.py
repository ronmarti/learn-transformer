"""The neural network itself, in plain PyTorch."""

from torch import Tensor, nn


class Network(nn.Module):
    """Three-layer fully connected classifier. Replace it with your own architecture."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return unnormalized class scores (logits) of shape (batch, num_classes)."""
        return self.layers(x)
