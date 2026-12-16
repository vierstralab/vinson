import torch
from torch import nn

from typing import Union

from vinson.models.shared import MLPBlock

class Encoder(MLPBlock):
    """
    MLP encoder that maps input features to a latent embedding.

    The input is passed through the MLP layers defined by `hidden_dims`, then
    projected to `latent_dim` and finally to `embed_dim`. During training,
    multiplicative feature dropout can be applied to the input features before
    encoding.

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
    **mlp_kwargs
        Additional keyword arguments passed to `MLPBlock`.
    """
    def __init__(self,
                 n_inputs: int,
                 embed_dim: int,
                 latent_dim: int = 64,
                 hidden_dims: Union[int, list[int]] = (512,),
                 feature_dropout: float = 0.2,
                 **mlp_kwargs):
        
        super().__init__(n_inputs, hidden_dims, **mlp_kwargs)

        self.latent_layer = nn.Linear(hidden_dims[-1], latent_dim)
        self.embed_layer = nn.Linear(latent_dim, embed_dim)

        self.feature_dropout = feature_dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.feature_dropout > 0:
            keep = (torch.rand_like(x) >= self.feature_dropout).to(x.dtype)
            x = x * keep / (1.0 - self.feature_dropout)

        return self.embed_layer(self.latent_layer(super().forward(x)))
        
