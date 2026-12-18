from typing import Any, Dict, Optional, Tuple, Union, List

import lightning as L

from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAveragePrecision,
    BinaryMatthewsCorrCoef,
    BinaryAUROC,
)
from torchmetrics.regression import PearsonCorrCoef

import math
import torch
import torch.nn as nn
from torch.nn.functional import mse_loss
from torch.nn import BCEWithLogitsLoss

from vinson.optim.loss import PoissonNLLLoss, NegativeBinomialLoss
from vinson.utils.optim import configure_optimizer

from vinson.models.shared import MLPBlock, initialize_weights


## Lightning Models ##
class AbstractSequenceModel(L.LightningModule):
    def __init__(
        self,
        trunk_model: torch.nn.Module,
        head_model: MLPBlock,
        n_tasks=1,
        lr_scheduler: Optional[str] = None,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        lr_scheduler_kwargs: Optional[Dict[str, Any]] = None,
        init_weights: bool = True,
    ) -> None:
        super().__init__()
        self.n_tasks = n_tasks

        self.trunk_model = trunk_model
        self.head_model = head_model

        self.final = torch.nn.Linear(self.head_model.output_dim, n_tasks)

        # Optimizer setup
        self.optimizer_kwargs = optimizer_kwargs
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = lr_scheduler_kwargs

        self.train_metrics = MetricCollection({}, prefix="train_")
        self.valid_metrics = MetricCollection({}, prefix="val_")

        if init_weights:
            self.trunk_model.apply(initialize_weights)
            self.head_model.apply(initialize_weights)
            self.final.apply(initialize_weights)

    def init_metrics(self) -> None:
        raise NotImplementedError(
            "Subclasses of AbstractBaseSequenceModel must implement init_metrics method."
        )

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.valid_metrics.compute(), sync_dist=True)
        self.valid_metrics.reset()

    def configure_optimizers(self) -> Union[torch.optim.Optimizer, Dict[str, Any]]:
        return configure_optimizer(
            module_parameters=self.parameters(),
            optimizer_kwargs=self.optimizer_kwargs,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_kwargs=self.lr_scheduler_kwargs,
        )


class SequenceOnlyModel(AbstractSequenceModel):
    def __init__(
        self,
        trunk_model: torch.nn.Module,
        head_model: MLPBlock,
        regression: bool = False,
        log_output: bool = False,
        n_tasks: int = 1,
        lr_scheduler: Optional[str] = None,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        lr_scheduler_kwargs: Optional[Dict[str, Any]] = None,
        save_hyperparameters: bool = True,
        init_weights: bool = True,
    ) -> None:
        super().__init__(
            trunk_model=trunk_model,
            head_model=head_model,
            lr_scheduler=lr_scheduler,
            optimizer_kwargs=optimizer_kwargs,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            n_tasks=n_tasks,
            init_weights=init_weights,
        )
        self.regression = regression
        self.log_output = log_output

        self.criterion = (
            PoissonNLLLoss(log_input=log_output, reduction="none")
            if self.regression
            else BCEWithLogitsLoss(reduction="none")
        )
        self.init_metrics()
        if save_hyperparameters:
            self.save_hyperparameters(ignore=["trunk_model", "head_model"])

    def init_metrics(self) -> None:
        if self.regression:
            self.train_metrics = MetricCollection(
                {
                    "pcc": PearsonCorrCoef(num_outputs=self.n_tasks),
                },
                prefix="train_",
            )
        else:
            self.train_metrics = MetricCollection(
                {
                    "auroc": BinaryAUROC(),
                    "aupr": BinaryAveragePrecision(),
                    "mcc": BinaryMatthewsCorrCoef(),
                },
                prefix="train_",
            )

        self.valid_metrics = self.train_metrics.clone(prefix="val_")

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        features = self.trunk_model(seq)

        x = self.head_model(features)
        x = self.forward_final(x)

        return x

    def forward_final(self, x: torch.Tensor) -> torch.Tensor:
        x = self.final(x)
        if not self.log_output:
            x = torch.nn.Softplus()(x)
        return x

    def _forward_from_batch(self, batch: Dict[str, Any]) -> torch.Tensor:
        X_seq = batch["ohe_seq"]
        y = self(X_seq).squeeze(-1)
        return y

    def _run_step_regression(
        self,
        y: torch.Tensor,
        read_depth: torch.Tensor,
        bg: torch.Tensor,
        density: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        million = torch.tensor(1e6, device=self.device)

        if self.log_output:
            input = torch.logaddexp(
                y - million.log() + torch.log(read_depth), torch.log(bg)
            )
        else:
            input = y / million * read_depth + bg

        target_counts = torch.clip(density / million * read_depth, bg, None)

        return input, target_counts  # y_hat, y

    def _run_step_classification(
        self, y: torch.Tensor, indicator: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return y, indicator.float()  # y_hat, y

    def _run_step(self, batch: Dict[str, Any]):
        """
        Internal step function to parse batch and run forward + step

        Returns:
        y: model predictions
        target: ground truth values
        """
        weight = batch["weight"]

        y = self._forward_from_batch(batch)
        if self.regression:
            return (
                self._run_step_regression(
                    y,
                    read_depth=batch["read_depth"],
                    bg=batch["bg"],
                    density=batch["density"],
                ),
                weight,
                y,
            )
        else:
            return self._run_step_classification(y, batch["class"] == 1), weight

    def step(
        self, batch: Dict[str, Any], batch_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TODO: turn off weighting for validation pass?"""
        
        (y_hat, y), weight, y_density = self._run_step(batch)

        loss = self.criterion(y_hat, y)
        if loss.ndim == 1:
            loss = loss * weight
        else:
            loss = loss * weight[:, None]
        loss = loss.mean()

        return loss, y_hat, y, y_density

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        loss, *_ = self.step(batch, batch_idx)

        self.log("loss", loss, on_step=True, on_epoch=False, sync_dist=True)

        return loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        loss, y_hat, y, y_density = self.step(batch, batch_idx)

        if self.regression:
            if not self.log_output:
                y_hat = torch.log(y_hat + 1e-6)

            y = torch.log(y + 1e-6).squeeze(-1)
            self.valid_metrics.update(y_hat, y)  # correlation of log counts
        else:
            self.valid_metrics.update(torch.sigmoid(y_hat), y.int())

        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)

        return loss

    def predict_step(self, batch, batch_idx: int = None) -> torch.Tensor:
        return self._forward_from_batch(batch)

    def on_validation_epoch_end(self):
        metrics = self.valid_metrics.compute()
        out = {}

        for k, v in metrics.items():
            v = torch.as_tensor(v)
            if v.numel() > 1:
                # Log each task separately (Need to check which sample perform better)
                for j in range(v.numel()):
                    out[f"{k}_task{j:02d}"] = v[j]

                out[k] = v.mean()  # log mean over tasks for multi-task
            else:
                out[k] = v.item()

        self.log_dict(out, sync_dist=True)
        self.valid_metrics.reset()


class SequenceEmbedModel(SequenceOnlyModel):
    """Sequence with embeddings model"""

    def __init__(
        self,
        trunk_model: nn.Module,
        head_model: MLPBlock,
        lr_scheduler: Optional[str] = None,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        lr_scheduler_kwargs: Optional[Dict[str, Any]] = None,
        init_weights: bool = True,
        save_hyperparameters: bool = True,
        **kwargs,
    ):
        super().__init__(
            trunk_model=trunk_model,
            head_model=head_model,
            lr_scheduler=lr_scheduler,
            optimizer_kwargs=optimizer_kwargs,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            init_weights=init_weights,
            save_hyperparameters=False,
            **kwargs,
        )

        if save_hyperparameters:
            self.save_hyperparameters(ignore=["trunk_model", "head_model"])

    def forward(self, seq: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        x = self.trunk_model(seq, embedding)
        x = self.head_model(x)
        x = self.forward_final(x)

        return x

    def _forward_from_batch(self, batch: Dict[str, Any]) -> torch.Tensor:
        X_seq = batch["ohe_seq"]
        X_embed = batch["embed"]
        y = self(X_seq, X_embed).squeeze(-1)
        return y

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        return super().training_step(batch, batch_idx)

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        return super().validation_step(batch, batch_idx)


class SequenceRNAEmbedModel(SequenceEmbedModel):
    def __init__(self,
                 trunk_model,
                 head_model,
                 encoder_model,
                 freeze_decoder: bool = True,
                 encoder_loss_weight: float = 1.0,
                 **kwargs):
        super().__init__(trunk_model=trunk_model, head_model=head_model, save_hyperparameters=False, **kwargs)

        self.encoder_model = encoder_model
        self.freeze_decoder = freeze_decoder
        self.encoder_loss_weight = encoder_loss_weight

    def step(self, batch: Dict[str, Any], batch_idx: int):
        features = batch["features"]

        embed = batch["embed"]
        embed_hat = self.encoder_model(features)

        # Rewrite the embed in the batch to the predicted embeddding with
        # the encoder predictions rescaled to the observed
        batch = {**batch, "embed": self.encoder_model.rescale(embed_hat)}

        loss_density, *_ = super().step(batch, batch_idx)
        loss_embed = mse_loss(
            embed_hat, # the encoder outputs standardized values 
            self.encoder_model.standardize(embed))

        loss = loss_density + self.encoder_loss_weight * loss_embed

        return loss
    
class SequenceEmbedProfileModel(SequenceEmbedModel):
    """Extension of sequence-by-embedding model to predict
    per-nucleotide cleavage deviations."""

    def __init__(
        self,
        trunk_model: nn.Module,
        head_model: MLPBlock,
        lr_scheduler: Optional[str] = None,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        lr_scheduler_kwargs: Optional[Dict[str, Any]] = None,
        init_weights: bool = True,
        n_lfc_outputs=151,
        **kwargs,
    ):
        super().__init__(
            trunk_model=trunk_model,
            head_model=head_model,
            lr_scheduler=lr_scheduler,
            optimizer_kwargs=optimizer_kwargs,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            init_weights=init_weights,
            save_hyperparameters=False,
            **kwargs,
        )

        self.criterion = NegativeBinomialLoss(reduction="none")
        self.total_criterion = PoissonNLLLoss(log_input=False, reduction="none")

        self.val_density_pcc = PearsonCorrCoef()

        self.final_density = self.final

        self.n_lfc_outputs = n_lfc_outputs
        self.final_lfc = torch.nn.Linear(self.head_model.output_dim, self.n_lfc_outputs)

        self.save_hyperparameters(ignore=["trunk_model", "head_model"])
    
    def forward(self, seq, embedding):
        features = self.trunk_model(seq, embedding)
        x = self.head_model(features)

        # density head
        density = torch.nn.functional.softplus(self.final_density(x))

        # lfc head -- no activation (predicting in logit space)
        lfc = self.final_lfc(x)
        lfc = torch.log_softmax(lfc, dim=-1) + math.log(lfc.shape[-1])
        return density, lfc

    def _forward_from_batch(self, batch):
        X_seq = batch["ohe_seq"]
        X_embed = batch["embed"]
        y_density, y_lfc = self(X_seq, X_embed)
        return y_density.squeeze(-1), y_lfc
    
    @staticmethod
    def predict_expected(y_density, y_lfc, obs, exp, density, mu_params):
        """
        Predicted expected counts (in exp units): exp-weighted softmax shape times predicted total.

        Returns
        -------
        exp_hat : (B, L) predicted expected counts
        rel_lfc : (B, L) log(predicted share / bias-expected share), exp-weighted LSE = 0
        valid   : (B,) windows with exp > 0 and density > 0
        """
        valid = (exp.sum(-1) > 0) & (density > 0)
        log_e = torch.where(valid[:, None], torch.log(exp), 0.0)
        shape = torch.softmax(y_lfc + log_e, dim=-1)
        kappa = obs.sum(-1) / NegativeBinomialLoss.dispersion_mu(exp, mu_params).sum(-1)
        total = exp.sum(-1) * kappa * y_density / torch.where(valid, density, 1.0)
        rel_lfc = torch.log(shape) - log_e + torch.log(exp.sum(-1, keepdim=True))
        return shape * total[:, None], rel_lfc, valid

    def step(self, batch, batch_idx=None):

        y_density, y_lfc = self._forward_from_batch(batch)

        weight = batch["weight"]

        read_depth = batch["read_depth"]
        bg = batch["bg"]
        density = batch["density"]  # full density (not bg-corrected)

        obs = batch["obs"]  # true observed counts
        exp = batch["exp"]  # true expected counts
        lfc = torch.log((obs + 1) / (exp + 1))
        # normalized like y_lfc: mean fold over the window = 1
        lfc = lfc - torch.logsumexp(lfc, dim=-1, keepdim=True) + math.log(lfc.shape[-1])

        # parameters for the negative binomial distributions
        mu_params = batch["mu_params"]
        r_params = batch["r_params"]

        # predicted expected counts (scale true expected counts by
        # predicted LFC) with further scaling by the density output head
        # to force model to also remember the normalized read depth 
        # per peak
        exp_hat, _, valid = self.predict_expected(
            y_density, y_lfc, obs, exp, density, mu_params
        )

        # negative binomial loss (windows with expected counts and density > 0)
        profile_loss = self.criterion(exp_hat, obs, mu_params, r_params)
        profile_loss = (profile_loss * (weight * valid)[:, None]).sum(-1)

        # Poisson loss on total counts for the remaining windows
        # (e.g. negatives with zero density), as in the density model
        million = 1e6
        total_hat = y_density / million * read_depth + bg
        total = torch.clip(density / million * read_depth, bg, None)
        total_loss = self.total_criterion(total_hat, total) * weight * ~valid

        # NLL per window
        loss = (profile_loss + total_loss).mean()

        return loss, y_density, y_lfc, lfc, exp_hat, valid

    @staticmethod
    def rowwise_pearson(x, y, eps=1e-8):
        xc = x - x.mean(-1, keepdim=True)
        yc = y - y.mean(-1, keepdim=True)
        return (xc * yc).sum(-1) / (xc.norm(dim=-1) * yc.norm(dim=-1)).clamp_min(eps)

    def validation_step(self, batch, batch_idx):
        loss, y_density, y_lfc, lfc, exp_hat, valid = self.step(batch, batch_idx)
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)

        self.val_density_pcc.update(torch.log1p(y_density), torch.log1p(batch["density"]))
        self.log("val_density_pcc", self.val_density_pcc, on_step=False, on_epoch=True)

        if valid.any():
            n = int(valid.sum())
            profile_pcc = self.rowwise_pearson(y_lfc[valid], lfc[valid])
            self.log("val_profile_pcc", profile_pcc.mean(),
                     on_step=False, on_epoch=True, batch_size=n, sync_dist=True)

            mu = NegativeBinomialLoss.dispersion_mu(exp_hat[valid], batch["mu_params"][valid])
            r = NegativeBinomialLoss.dispersion_r(exp_hat[valid], batch["r_params"][valid])
            var_total = (mu + mu ** 2 / r).sum(-1)
            z2 = (batch["obs"][valid].sum(-1) - mu.sum(-1)) ** 2 / var_total
            self.log("val_total_z2", z2.mean(),
                     on_step=False, on_epoch=True, batch_size=n, sync_dist=True)

        return loss
