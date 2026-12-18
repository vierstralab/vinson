import torch
import torch.nn as nn

from typing import Union

from vinson.utils.hparams import get_activations, get_hidden_dims, get_batchnorms


def initialize_weights(m):
    if isinstance(m, nn.Conv1d):
        n = m.kernel_size[0] * m.out_channels
        m.weight.data.normal_(0, (2 / n) ** 0.5)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight.data, 1)
        nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0, 0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


class MLPBlock(nn.Module):
    """
    Multi-layer perceptron block with batch normalization and dropout.

    This module implements a stack of fully connected layers defined by
    `hidden_dims`, where each layer applies a linear transformation followed by dropout, activation function and batch normalization.

    Parameters
    ----------
    n_inputs : int
        Number of input features.
    hidden_dims : int or list[int]
        Output dimensions of each hidden layer. A scalar creates a single layer.
    dropout : float, optional
        Dropout probability applied after the activation in each layer.
    activations : str or list[str], optional
        Activation function(s) to use per layer. Scalars are broadcasted across layers.
    batch_norm : bool or list[bool], optional
        Whether to apply batch normalization after each layer. Scalars are broadcasted.
    batch_norm_momentum : float, optional
        Momentum parameter for batch normalization layers.
    order : str, optional
        Order of operations in each layer. Default is 'fc-drop-act-bn' (fully connected, dropout, activation, batch norm). Other valid order is 'fc-bn-act-drop'.
    """
    def __init__(
        self,
        n_inputs: int,
        hidden_dims: Union[int, list[int]],
        dropout: float = 0.2,
        batch_norm: Union[bool, list[bool]] = True,
        activations: Union[list[str], str] = "silu",
        batch_norm_momentum: float = 0.1,
        order: str = "fc-drop-act-bn",
    ):
        super().__init__()

        self.hidden_dims = get_hidden_dims(hidden_dims)

        self.order = order
        n_layers = len(self.hidden_dims)

        dims = [n_inputs] + self.hidden_dims

        assert n_layers >= 1, "n_layers must be at least 1"

        self.n_inputs = n_inputs
        self.n_layers = n_layers

        self.fcs = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers)]
        )

        self.batch_norms = torch.nn.ModuleList(
            get_batchnorms(
                batch_norm,
                hidden_dims,
                momentum=batch_norm_momentum
            )
        )

        self.activations = torch.nn.ModuleList(
            get_activations(activations, n_layers)
        )

        self.dropouts = torch.nn.ModuleList(
            [torch.nn.Dropout(p=dropout) for _ in range(n_layers)]
        )

        assert len(self.fcs) == len(self.batch_norms) == len(self.activations) == len(self.dropouts) == n_layers

        self.output_dim = self.hidden_dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the MLP.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, n_inputs).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, hidden_dims[-1]).
        """
        for fc, bn, act, drop in zip(
            self.fcs, self.batch_norms, self.activations, self.dropouts
        ):
            order = self.order.split("-")
            order_map = {
                "fc": fc,
                "bn": bn,
                "act": act,
                "drop": drop
            }
            for layer in order:
                x = order_map[layer](x)
                
        return x

class StochasticGate(nn.Module):
    """
    Apply learnable stochastic gates to input features. Used for feature selection.

    The gate stores one learned mean value per feature. During training, it
    adds multiplicative Gaussian-style noise to those means and clamps the
    resulting gates to the interval [0, 1]. During evaluation, it applies the
    deterministic clamped means directly.

    Parameters
    ----------
    n : int
        Number of input features and gate mean values.
    sigma : float, optional
        Scale of the stochastic noise added to the gate means during training.
        Default is 0.5.

    Attributes
    ----------
    mu : torch.nn.Parameter
        Learnable gate mean values, initialized to 0.5.
    sigma : float
        Scale of training-time gate noise.
    """

    def __init__(self,
                 n: int,
                 sigma: float = 0.5):
        super().__init__()
        self.mu = nn.Parameter(torch.full((n,), 0.5))
        self.sigma = sigma

    def forward(self, x):
        if self.training:
            return x * (self.mu + self.sigma * torch.rand_like(x)).clamp(0, 1)
        return x * self.mu.clamp(0, 1)

    def penalty(self, lam):
        return (lam * 0.5 * (1 + torch.erf(self.mu / (self.sigma * 2 ** 0.5)))).sum()
    