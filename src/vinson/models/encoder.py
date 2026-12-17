import torch
from torch import nn
from torch.nn.functional import mse_loss

import lightning as L

from typing import Union, Optional

from vinson.models.shared import MLPBlock

import numpy as np

"""
Some notes:
-- Use ridge regression to evaluate the baseline performance of MLP encoder and for feature selection
"""

class Encoder(MLPBlock):
    """
    MLP encoder that maps input features to a latent embedding.

    The input is passed through the MLP layers defined by `hidden_dims`, then
    projected to `latent_dim` and finally to `embed_dim`. The encoder stores
    optional embedding mean and standard deviation buffers for standardizing
    tensors. During training, multiplicative feature dropout can be applied to
    the input features before encoding.

    Parameters
    ----------
    n_inputs : int
        Number of input features.
    embed_dim : int
        Dimension of the output embedding.
    latent_dim : int, optional
        Dimension of the intermediate latent representation. Default is 64.
    hidden_dims : int or list[int], optional
        Output dimensions of the MLP hidden layers. Default is (512,).
    feature_dropout : float, optional
        Probability of dropping individual input features during training.
        Default is 0.2.
    embed_mu : numpy.ndarray, optional
        Per-embedding mean values used by `standardize`. If omitted, zeros are
        used.
    embed_std : numpy.ndarray, optional
        Per-embedding standard deviation values used by `standardize`. If
        omitted, ones are used.
    **mlp_kwargs
        Additional keyword arguments passed to `MLPBlock`.
    """
    def __init__(self,
                 n_inputs: int,
                 embed_dim: int,
                 latent_dim: int = 64,
                 hidden_dims: Union[int, list[int]] = (512,),
                 feature_dropout: float = 0.2,
                 embed_mu: Optional[np.ndarray] = None,
                 embed_std: Optional[np.ndarray] = None,
                 **mlp_kwargs):
        
        super().__init__(n_inputs, hidden_dims, **mlp_kwargs)

        self.latent_layer = nn.Linear(hidden_dims[-1], latent_dim)
        self.embed_layer = nn.Linear(latent_dim, embed_dim)

        self.feature_dropout = feature_dropout

        if not embed_mu:
            embed_mu = np.zeros(embed_dim)
        if not embed_std:
            embed_std = np.ones(embed_dim)

        # assert embed_mu.shape == embed_std.shape

        self.register_buffer("embed_mu", torch.as_tensor(embed_mu, dtype=torch.float32))
        self.register_buffer("embed_std", torch.as_tensor(embed_std, dtype=torch.float32).clamp_min(1e-6))

    def standardize(self, x: torch.Tensor) ->  torch.Tensor:
        return (x - self.embed_mu) / self.embed_std

    def rescale(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed_mu + self.embed_std * x

    @torch.no_grad()
    def rebase_stats(self, mu, std):
        """
        Rebase the output embedding coordinates to a new mean and standard
        deviation.

        This updates the final linear layer so that encoded outputs preserve
        their values under the affine coordinate transformation from the
        current embedding distribution to the new distribution.

        Parameters
        ----------
        mu : array-like
            New per-embedding mean values.
        std : array-like
            New per-embedding standard deviation values. Values below 1e-6 are
            clamped to 1e-6.

        Returns
        -------
        None
        """

        device = self.embed_mean.device
        mu = torch.as_tensor(mu, dtype=torch.float32, device=device)
        std = torch.as_tensor(std, dtype=torch.float32, device=device).clamp_min(1e-6)

        # Rescale embed layer
        l = self.embed_layer
        l.weight.mul_((self.embed_std / std)[:, None])
        l.bias.copy_((self.embed_mu + self.embed_std * l.bias - mu) / std)

        self.embed_mu.copy_(mu)
        self.embed_std.copy_(std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.feature_dropout > 0:
            keep = (torch.rand_like(x) >= self.feature_dropout).to(x.dtype)
            x = x * keep / (1.0 - self.feature_dropout)

        return self.embed_layer(self.latent_layer(super().forward(x)))
        

class EncoderPretrainModel(L.LightningModule):
    def __init__(self, encoder_model: Encoder):
        
        super().__init__()
        self.model = encoder_model

        #TODO: Add performance metrics

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def step(self, batch, batch_idx):
        y_hat = self(batch["features"])
        y = batch["embed"]

        loss = mse_loss(y_hat, self.model.standardize(y))

        return loss, self.model.rescale(y_hat), y

    def training_step(self, batch, batch_idx):
        loss, *_ = self.step(batch, batch_idx)

        self.log("loss", loss, on_step=True, on_epoch=False, sync_dist=True)

        return loss

    def validation_step(self, batch, batch_idx):
        loss, y_hat, y = self.step(batch, batch_idx)

        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)

        return loss

    def predict_step(self, batch, batch_idx: int = None) -> torch.Tensor:
        return self.model.rescale(self(batch))

    def on_validation_epoch_end(self):
        pass


