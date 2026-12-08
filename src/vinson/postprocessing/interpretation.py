import torch
from tqdm import tqdm
import itertools
from collections.abc import Iterable

from vinson.utils.sequence_utils import force_strict_ohe

from tangermeme.ersatz import dinucleotide_shuffle as dinuc_shuffle
#from tangermeme.predict import predict as tangermeme_predict
from tangermeme.product import _apply
from tangermeme.deep_lift_shap import deep_lift_shap, _nonlinear
import copy


def dinucleotide_shuffle(X, **kwargs):
    """
    Shuffle input sequences while preserving dinucleotide composition.

    This function ensures the input tensor is strictly one-hot encoded, then applies
    dinucleotide shuffling to each sequence. Dinucleotide shuffling randomizes the
    sequence order while maintaining the original dinucleotide (adjacent base pair)
    frequencies, which is useful for generating background/control sequences in
    sequence analysis tasks.

    Parameters
    ----------
    X : torch.Tensor
        Input tensor of shape (batch, 4, sequence_length), representing one-hot encoded sequences.
    **kwargs
        Additional keyword arguments passed to the underlying dinucleotide shuffling function.

    Returns
    -------
    torch.Tensor
        Tensor of the same shape as X, with each sequence dinucleotide-shuffled.
    """
    X_ = force_strict_ohe(X)
    return dinuc_shuffle(X_, **kwargs)


def apply_product(
    func,
    model,
    X,
    product_func=lambda x: (x[0], list(zip(*x[1:]))),
    order=None,
    batch_size=32,
    device="cuda",
    additional_func_kwargs={},
    verbose=False,
    **kwargs,
):
    """Apply a function on the cartesian product between X and each args.

    This function will take the provided function and apply it in a batched
    manner across the cartesian product of `X` and each of the arguments
    provided in `args`. Because this is a cartesian product, the number of
    examples that need to be processed will quickly grow with respect to the
    number of arguments being passed in. Each of the tensors in `args` must
    be one input to `model`, in the order that they are specified by the
    forward function.

    This function can accept in any other function -- be it predictions,
    attributions, or marginalizations. If the provided function itself has
    parameters that need to be specified, you can provide them directly to
    this function in the order that they appear in the provided function.


    Parameters
    ----------
    func: function
        A function, likely implemented in tangermeme, to apply in a batched
        manner across the product of examples.

    model: torch.nn.Module
        The PyTorch model to use to make predictions.

    X: tuple or list
        A tuple or list of model inputs.

    product_func: function
        A function to group the inputs for the product

    batch_size: int, optional
        The number of examples to make predictions for at a time. Default is 32.

    device: str or torch.device
        The device to move the model and batches to when making predictions. If
        set to 'cuda' without a GPU, this function will crash and must be set
        to 'cpu'. Default is 'cuda'.

    additional_func_kwargs: dict, optional
        Additional named arguments to pass into the function when it is called.
        This is provided as an alternate path to route arguments into the
        function in case they overlap, name-wise, with those in this function,
        or if you want to be absolutely sure that the arguments are making
        their way into the function. Default is {}.

    verbose: bool, optional
        Whether to display a progress bar as spacings are evaluated. Default
        is False.

    kwargs: optional
        Additional named arguments that will get passed into the function when
        it is called. Default is no arguments are passed in.


    Returns
    -------
    y: torch.Tensor or list/tuple of torch.Tensors
        The output from the model for each input example. The precise format
        is determined by the model. If the model outputs a single tensor,
        y is a single tensor concatenated across all batches. If the model
        outputs multiple tensors, y is a list of tensors which are each
        concatenated across all batches.
    """

    model = model.to(device).eval()

    n_inputs = len(X)

    prod_args = product_func(X)

    if not order:
        order = list(range(n_inputs))

    y, args_ = [], [[] for _ in range(n_inputs)]

    for x in tqdm(itertools.product(*prod_args), disable=not verbose):
        # Flatten args
        _args = ()
        for arg in x:
            if not isinstance(arg, Iterable):
                arg = (arg,)
            _args += arg

        # Re-order args for model forward pass
        [args_[order[i]].append(a) for i, a in enumerate(_args)]

        if len(args_[0]) == batch_size:
            y_ = _apply(
                func,
                model,
                args_[0],
                args=args_[1:],
                batch_size=batch_size,
                device=device,
                verbose=verbose,
                additional_func_kwargs=additional_func_kwargs,
                **kwargs,
            )
            y.append(y_)

            args_ = [[] for _ in range(n_inputs)]
        else:
            if len(args_[0]) > 0:
                y_ = _apply(
                    func,
                    model,
                    args_[0],
                    args=args_[1:],
                    batch_size=batch_size,
                    device=device,
                    verbose=verbose,
                    additional_func_kwargs=additional_func_kwargs,
                    **kwargs,
                )
                y.append(y_)

    Xal = [len(args) for args in prod_args]

    # If there is only a single output, just concatenate the tensors
    if isinstance(y[0], torch.Tensor):
        yl = y[0].shape[1:]
        y = torch.cat(y).reshape(*Xal, *yl)
    else:
        _y = []

        # If either the function or the model have multiple outputs, but the
        # other has a single output, then concatenate tensors across the
        # outputs appropriately.
        if isinstance(y[0][0], torch.Tensor):
            for y_ in list(zip(*y)):
                yl = y_[0].shape[1:]
                _y.append(torch.cat(y_).reshape(*Xal, *yl))

        # If both the function and the model have multiple outputs then you
        # have to go one layer deeper when concatenating the tensors.
        else:
            for y_task in list(zip(*y)):
                _y.append([])

                for y_ in list(zip(*y_task)):
                    yl = y_[0].shape[1:]
                    _y[-1].append(torch.cat(y_).reshape(*Xal, *yl))

        y = _y

    return y


class _Exp(torch.nn.Module):
    def __init__(self):
        super(_Exp, self).__init__()

    def forward(self, X):
        return torch.exp(X)


class ModelWrapper(torch.nn.Module):
    """
    Wraps a DHS model so its forward pass always returns accessibility (undoing the model's internal
    log-transform if it has one, via `model.log_output`), for use with `deep_lift_shap`-based
    attribution (`get_sequence_attributions`).
    """

    def __init__(self, model):
        super().__init__()
        self.model = model.eval()
        self.exp = _Exp()

    def forward(self, seq, embed):
        x = self.model(seq, embed)
        if hasattr(self.model, "log_output"):
            if getattr(self.model, "log_output"):
                x = self.exp(x)
        return x

    def get_sequence_attributions(self, X, X_embed, print_convergence_deltas=True, random_state=42, **kwargs):
        """
        DeepLIFT/SHAP base-level attributions for a batch of one-hot sequences, using dinucleotide-
        shuffled sequences as the reference distribution.

        Parameters
        ----------
        X : torch.Tensor
            Batch of one-hot encoded sequences, shape (batch, 4, seqlen).
        X_embed : torch.Tensor
            Batch of cell-type embeddings matching `X`.
        print_convergence_deltas : bool, default True
            Whether `deep_lift_shap` should print its convergence-check deltas.
        random_state : int, default 42
            Seed for the reference shuffles.
        **kwargs
            Forwarded to `tangermeme.deep_lift_shap.deep_lift_shap`.

        Returns
        -------
        torch.Tensor
            Per-base attribution scores, same shape as `X`.
        """
        device = self.model.device
        X, X_embed = X.to(device), X_embed.to(device)
        attributions = deep_lift_shap(
            self,
            X,
            args=(X_embed,),
            device=str(device),  # tangermeme passes it to torch.autocast, which needs a string ('cpu', 'cuda:0', ...)
            print_convergence_deltas=print_convergence_deltas,
            references=dinucleotide_shuffle,
            additional_nonlinear_ops={
                _Exp: _nonlinear
            },
            random_state=random_state,
            **kwargs,
        )
        return attributions

class _DeepLiftMultiplyFunction(torch.autograd.Function):
    """
    Multiplication with a DeepLIFT-compatible backward rule.

    Forward is exactly:
        x * gate

    During Tangermeme DeepLIFT-SHAP, the batch contains paired
    actual/reference examples. The backward pass uses a symmetric
    finite-difference decomposition that preserves summation-to-delta.
    """

    @staticmethod
    def forward(ctx, x, gate):
        ctx.save_for_backward(x, gate)
        return x * gate

    @staticmethod
    def backward(ctx, grad_output):
        x, gate = ctx.saved_tensors

        # Normal forward/backward outside Tangermeme's paired
        # actual/reference calculation.
        if x.shape[0] % 2 != 0:
            grad_x = grad_output * gate
            grad_gate = (grad_output * x).sum(
                dim=-1,
                keepdim=True,
            )
            return grad_x, grad_gate

        # Tangermeme DeepLIFT-SHAP constructs:
        # [actual examples, reference examples]
        n = x.shape[0] // 2

        x_actual = x[:n]
        x_reference = x[n:]

        gate_actual = gate[:n]
        gate_reference = gate[n:]

        # Symmetric DeepLIFT multipliers for z = x * gate.
        #
        # These satisfy:
        #
        #   Δz =
        #       ((gate + gate0) / 2) * Δx
        #       +
        #       ((x + x0) / 2) * Δgate
        #
        x_multiplier = 0.5 * (
            gate_actual + gate_reference
        )

        gate_multiplier = 0.5 * (
            x_actual + x_reference
        )

        # Apply the same multiplier to the actual/reference
        # member of each pair.
        x_multiplier = torch.cat(
            [x_multiplier, x_multiplier],
            dim=0,
        )

        gate_multiplier = torch.cat(
            [gate_multiplier, gate_multiplier],
            dim=0,
        )

        grad_x = grad_output * x_multiplier

        # gate has shape [B, C, 1] and is broadcast across
        # sequence length, so reduce the sequence dimension.
        grad_gate = (
            grad_output * gate_multiplier
        ).sum(
            dim=-1,
            keepdim=True,
        )

        return grad_x, grad_gate


class _DeepLiftMultiply(torch.nn.Module):
    """Explicit multiplication used by the attribution-only SE layer."""

    def forward(self, x, gate):
        return _DeepLiftMultiplyFunction.apply(
            x,
            gate,
        )


class _DeepLiftSELayer(torch.nn.Module):
    """
    Functionally identical copy of an SE layer with an explicit
    DeepLIFT-compatible multiplication operation.

    This changes attribution propagation only; the forward
    computation is unchanged.
    """

    def __init__(self, original_se):
        super().__init__()

        self.fc = copy.deepcopy(
            original_se.fc
        )

        self.multiply = _DeepLiftMultiply()

    def forward(self, x):
        batch_size, channels, _ = x.size()

        gate = x.view(
            batch_size,
            channels,
            -1,
        ).mean(dim=2)

        gate = self.fc(gate).view(
            batch_size,
            channels,
            1,
        )

        return self.multiply(x, gate)


def _prepare_trunk_for_deeplift(trunk):
    """
    Replace the SE layers in a copied LegNet trunk with
    functionally identical DeepLIFT-compatible versions.
    """

    for block in trunk.blocks_dict.values():
        eff_block = block[2].fn.block

        original_se = eff_block[6]

        eff_block[6] = _DeepLiftSELayer(
            original_se
        )

    return trunk
class _DeepLiftVariantModel(torch.nn.Module):
    """
    Attribution-only equivalent of VariantEmbedModel.

    Uses separate copies of the REF and ALT trunks so Tangermeme's
    DeepLIFT hooks cannot overwrite state between the two passes.

    The SE layers in each trunk use the DeepLIFT-compatible
    multiplication rule defined above.
    """

    def __init__(self, model):
        super().__init__()

        # Separate trunk copies prevent Tangermeme hook-state
        # collisions between REF and ALT.
        self.trunk_ref = copy.deepcopy(
            model.trunk_model
        )

        self.trunk_alt = copy.deepcopy(
            model.trunk_model
        )

        # Replace SE multiplication only in the attribution copies.
        self.trunk_ref = _prepare_trunk_for_deeplift(
            self.trunk_ref
        )

        self.trunk_alt = _prepare_trunk_for_deeplift(
            self.trunk_alt
        )

        # Head/final are each called once, so normal copies are fine.
        self.head_model = copy.deepcopy(
            model.head_model
        )

        self.final = copy.deepcopy(
            model.final
        )

    def forward(
        self,
        seq_ref,
        seq_alt,
        embed,
    ):
        ref_features = self.trunk_ref(
            seq_ref,
            embed.clone(),
        )

        alt_features = self.trunk_alt(
            seq_alt,
            embed.clone(),
        )

        x = torch.cat(
            [ref_features, alt_features],
            dim=-1,
        )

        x = self.head_model(x)
        x = self.final(x)

        return x




class VariantModelWrapper(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model.eval()
        self.attribution_model = (
            _DeepLiftVariantModel(model).eval()
        )

    def forward(
        self,
        seq_ref,
        seq_alt,
        embed,
    ):
        return self.model(
            seq_ref,
            seq_alt,
            embed,
        )
    def _check_attribution_model(
        self,
        ref_seq,
        alt_seq,
        embed,
        atol=1e-5,
    ):
        """
        Verify that the attribution-only model has the same
        forward output as the original trained model.
        """

        with torch.no_grad():
            original_output = self.model(
                ref_seq,
                alt_seq,
                embed,
            )

            attribution_output = (
                self.attribution_model(
                    ref_seq,
                    alt_seq,
                    embed,
                )
            )

        max_diff = (
            original_output
            - attribution_output
        ).abs().max().item()

        if max_diff > atol:
            raise RuntimeError(
                "DeepLIFT attribution model does not match "
                "the original model. "
                f"Maximum difference: {max_diff:.3e}"
            )

        return max_diff


    def get_variant_sequence_attributions(
        self,
        ref_seq,
        alt_seq,
        embed,
        device=None,
        random_state=42,
    	print_convergence_deltas=False,
    	check_model=False,
        **kwargs,
    ):

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.to(device)
        self.eval()

        ref_seq = ref_seq.to(device)
        alt_seq = alt_seq.to(device)
        embed = embed.to(device)
        if check_model:
            self._check_attribution_model(
                ref_seq,
                alt_seq,
                embed,
            )

        ref_attr = deep_lift_shap(
            self.attribution_model,
            ref_seq,
            args=(
                alt_seq,
                embed,
            ),
            device=str(device),
            references=dinucleotide_shuffle,
            random_state=random_state, 
            print_convergence_deltas=(
                print_convergence_deltas
            ),
            **kwargs,
        )


        alt_attr = deep_lift_shap(
            self.attribution_model,
            alt_seq,
            args=(
                ref_seq,
                embed,
            ),
            device=str(device),
            references=dinucleotide_shuffle,
            random_state=random_state, 
            print_convergence_deltas=(
                print_convergence_deltas
            ),
            **kwargs,
        )


        return {
            "ref": ref_attr.detach().cpu(),
            "alt": alt_attr.detach().cpu(),
        }

