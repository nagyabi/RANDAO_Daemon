import torch
import torch.nn as nn
import torch.nn.functional as F


class Small1DNet(nn.Module):
    def __init__(self, input_size: int, m: int | None = None):
        """
        Args:
        input_size (int): Length of each input array (bin_array, vote_array).
        m (int | None): Number of classes for softmax.
        If None -> regression (single float output).
        """
        super().__init__()
        self.input_size = input_size
        self.m = m

        # Learnable scalar weights for aggregation
        self.w1 = nn.Parameter(torch.tensor(0.1))
        self.w2 = nn.Parameter(torch.tensor(0.1))
        self.w3 = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.zeros(1))

        # Gamma parameter (positive enforced via softplus)
        # self.gamma_param = nn.Parameter(torch.tensor(0.8))

        # Small convolutional feature extractor
        self.conv = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )

        # Fully connected head
        if m is None:
            self.fc = nn.Linear(16, 1)
        else:
            self.fc = nn.Linear(16, m)

    def forward(self, bin_array: torch.Tensor, vote_array: torch.Tensor):
        """
        Args:
        bin_array: Tensor of shape (batch, N) or (N,)
        vote_array: Tensor of same shape as bin_array
        Returns:
        Regression -> (batch,) or scalar
        Classification -> (batch, m)
        """
        if bin_array.ndim == 1:
            bin_array = bin_array.unsqueeze(0)
            vote_array = vote_array.unsqueeze(0)

        bin_array = bin_array.float()
        vote_array = vote_array.float()

        # Aggregation step
        aggregated = (
            bin_array * vote_array * self.w1
            + bin_array * self.w2
            + vote_array * self.w3
            + self.bias
        )

        # gamma = torch.sigmoid(self.gamma_param)  # enforce [0, 1]
        # device = aggregated.device
        # pos_weights = gamma ** torch.arange(
        #    self.input_size, device=device, dtype=aggregated.dtype
        # )
        # aggregated = aggregated * pos_weights.unsqueeze(0)

        # Convolutional feature extraction
        x = aggregated.unsqueeze(1)  # (batch, 1, N)
        features = self.conv(x).squeeze(-1)  # (batch, 16)

        out = self.fc(features)

        if self.m is None:
            return out.squeeze(-1)  # regression
        else:
            return F.softmax(out, dim=-1)  # classification


class Med1DNet(nn.Module):
    def __init__(self, input_size: int, m: int | None = None):
        super().__init__()
        self.input_size = input_size
        self.m = m

        # Learnable scalar weights for aggregation
        self.w1 = nn.Parameter(torch.tensor(0.1))
        self.w2 = nn.Parameter(torch.tensor(0.1))
        self.w3 = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.zeros(1))

        # Gamma parameter (restricted to (0,1) via sigmoid)
        # self.gamma_param = nn.Parameter(torch.tensor(0.1))

        # Light convolutional stem
        self.conv = nn.Sequential(nn.Conv1d(1, 4, kernel_size=3, padding=1), nn.ReLU())

        # MLP layers
        hidden_dim = 64
        self.mlp = nn.Sequential(
            nn.Linear(input_size * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # Final output head
        if m is None:
            self.fc = nn.Linear(hidden_dim, 1)
        else:
            self.fc = nn.Linear(hidden_dim, m)

    def forward(self, bin_array, vote_array):
        if bin_array.ndim == 1:
            bin_array = bin_array.unsqueeze(0)
            vote_array = vote_array.unsqueeze(0)

        bin_array = bin_array.float()
        vote_array = vote_array.float()

        aggregated = (
            bin_array * vote_array * self.w1
            + bin_array * self.w2
            + vote_array * self.w3
            + self.bias
        )

        # Constrain gamma to (0,1)
        # gamma = torch.sigmoid(self.gamma_param)
        # device = aggregated.device
        # pos_weights = gamma ** torch.arange(self.input_size, device=device, dtype=aggregated.dtype)
        # aggregated = aggregated * pos_weights.unsqueeze(0)

        # Convolutional feature extraction (light)
        x = aggregated.unsqueeze(1)  # (batch, 1, N)
        features = self.conv(x)  # (batch, 4, N)
        features = features.flatten(start_dim=1)  # (batch, 4*N)

        # MLP processing
        hidden = self.mlp(features)

        out = self.fc(hidden)

        if self.m is None:
            return out.squeeze(-1)
        else:
            return F.softmax(out, dim=-1)


class Bigger1DNet(nn.Module):
    def __init__(self, input_size: int, m: int | None = None):
        super().__init__()
        self.input_size = input_size
        self.m = m

        # Learnable scalar weights for aggregation
        self.w1 = nn.Parameter(torch.tensor(0.1))
        self.w2 = nn.Parameter(torch.tensor(0.1))
        self.w3 = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.zeros(1))

        # Pure MLP (no convolution, no gamma)
        hidden_dim = 128
        self.mlp = nn.Sequential(
            nn.Linear(input_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        # Final output head
        if m is None:
            self.fc = nn.Linear(hidden_dim // 2, 1)
        else:
            self.fc = nn.Linear(hidden_dim // 2, m)

    def forward(self, bin_array, vote_array):
        if bin_array.ndim == 1:
            bin_array = bin_array.unsqueeze(0)
            vote_array = vote_array.unsqueeze(0)

        bin_array = bin_array.float()
        vote_array = vote_array.float()

        aggregated = (
            bin_array * vote_array * self.w1
            + bin_array * self.w2
            + vote_array * self.w3
            + self.bias
        )

        # Flatten directly, no convolution, no gamma weighting
        features = aggregated  # (batch, N)

        hidden = self.mlp(features)
        out = self.fc(hidden)

        if self.m is None:
            return out.squeeze(-1)
        else:
            return F.softmax(out, dim=-1)
