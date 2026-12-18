import torch
from torch import nn
from torch.nn.functional import mse_loss

import lightning as L

from typing import Dict, Union, Optional, Any

from vinson.models.shared import MLPBlock, StochasticGate

from vinson.utils.optim import configure_optimizer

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
                 embed_mu: Optional[np.ndarray] = None,
                 embed_std: Optional[np.ndarray] = None,
                 feature_dropout: float = 0.2,
                 **mlp_kwargs):

        super().__init__(n_inputs, hidden_dims, **mlp_kwargs)

        self.latent_layer = nn.Linear(self.hidden_dims[-1], latent_dim)
        self.embed_layer = nn.Linear(latent_dim, embed_dim)

        self.feature_dropout = feature_dropout

        if embed_mu is None:
            embed_mu = np.zeros(embed_dim)
        if embed_std is None:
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

        device = self.embed_mu.device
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
        

class EncoderModel(L.LightningModule):
    def __init__(self, 
                 encoder_model: Encoder,
                 optimizer_kwargs: Optional[Dict[str, Any]] = None,
                 lr_scheduler: Optional[str] = None,
                 lr_scheduler_kwargs: Optional[Dict[str, Any]] = None):
        
        super().__init__()
        self.model = encoder_model

        self.optimizer_kwargs = optimizer_kwargs
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = lr_scheduler_kwargs

        #TODO: Add performance metrics

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def step(self, batch, batch_idx, weighting=False):
        y_hat = self(batch["features"])
        y = batch["embed"]

        loss = mse_loss(y_hat, self.model.standardize(y), reduction="none").mean(dim=1)

        # Add weighting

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
        #TODO: finish with logs
        pass

    def configure_optimizers(self) -> Union[torch.optim.Optimizer, Dict[str, Any]]:
        return configure_optimizer(
            module_parameters=self.parameters(),
            optimizer_kwargs=self.optimizer_kwargs,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_kwargs=self.lr_scheduler_kwargs,
        )

# The following are a set of models used for encoder feature selection

class EncoderFeatureSelectionModel(EncoderModel):
    def __init__(self, encoder_model, features_lambda: Optional[np.ndarray] = None):
        super().__init__(encoder_model)

        if features_lambda is not None:
            self.register_buffer("features_lambda", features_lambda, dtype=torch.float32)

class EncoderStochasticGatesModel(EncoderFeatureSelectionModel):
    """Training model implementing stochastic gates for feature selection"""

    def __init__(self, 
                 encoder_model, 
                 feature_gates_sigma: float = 0.5,
                 feature_gates_lr: float = 0.05,
                 **kwargs):
        
        super().__init__(encoder_model, **kwargs)

        self.feature_gates = StochasticGate(encoder_model.fcs[0].n_inputs, sigma=feature_gates_sigma)
        self.feature_gates_lr = feature_gates_lr
        
        def forward(self, x):
            x = self.features_gates(x)
            return super().forward(x)

        def training_step(self, batch, batch_idx):
            loss, *_ = self.step(batch, batch_idx)
            loss = loss + self.feature_gates.penalty(self.features_lambda)

            self.log("loss", loss, on_step=True, on_epoch=False, sync_dist=True)

            return loss

        def configure_optimizers(self):
            """Two learning rates"""

            gate_params = list(self.feature_gates.parameters())
            gate_ids = {id(p) for p in gate_params}

            param_groups = [{"params": [p for p in self.parameters() if id(p) not in gate_ids]}]
            param_groups.append({"params": gate_params, "lr": self.feature_gates_lr, "weight_decay": 0.0})

            return configure_optimizer(
                module_parameters=param_groups,
                optimizer_kwargs=self.optimizer_kwargs,
                lr_scheduler=self.lr_scheduler,
                lr_scheduler_kwargs=self.lr_scheduler_kwargs,
            )
        
class EncoderGroupLassoModel(EncoderFeatureSelectionModel):
    """Training model using grouped lasso feature selection"""

    def __init__(self, encoder_model, **kwargs):
        super().__init__(encoder_model, **kwargs)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Apply group-wise LASSO after each batch"""
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        step_size_lambda = lr * self.features_lambda

        with torch.no_grad():
            norm = self.model.fcs[0].weight.norm(dim=0).clamp_min(1e-12)
            self.model.fcs[0].weight.mul_(torch.clamp(1 - step_size_lambda / norm, min=0))
