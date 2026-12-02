import torch
import numpy as np
import argparse

from torch.utils.data import DataLoader

from vinson.from_config import read_configs, variant_model_from_config
from vinson.utils.data_formatting import VariantVinsonData
from vinson.inference import score_variants_with_variant_model
from vinson.datasets.variant import InferenceVariantEmbedDataset

from genome_tools.data.anndata import read_zarr_backed


device = 'cuda' if torch.cuda.is_available() else 'cpu'


def make_loader(vinson_data, fasta_file, genotype_file=None, batch_size=128, num_workers=8):
    dataset = InferenceVariantEmbedDataset(
        data=vinson_data,
        fasta_file=fasta_file,
        genotype_file=genotype_file,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device == 'cuda',
        drop_last=False,
    )


def stack_predictions(predictions):
    """
    Single-output models (`VariantEmbedModel`) -> (n,) array.
    Multi-output models (`VariantEmbedDensityModel`) -> (n, n_outputs) array, columns in model output order.
    """
    if isinstance(predictions, tuple):
        return np.stack(predictions, axis=1)
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict variants with Vinson variant model")
    parser.add_argument("anndata", type=str, help="Path to reference zarr AnnData (motif embeddings are read from .obsm)")
    parser.add_argument("fasta_file", type=str, help="Path to reference FASTA file")
    parser.add_argument("model_checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument("model_config_path", type=str, help="Path to model config YAML file")
    parser.add_argument("--h5_file", type=str, required=True, help="H5 file with variants to predict")
    parser.add_argument("--genotype_file", type=str, default=None, help="Path to TABIX indexed genotype file (optional)")

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--output", type=str, required=True, help="Path to save model predictions (.npy file)")
    args = parser.parse_args()

    adata = read_zarr_backed(args.anndata)

    model_config = read_configs(args.model_config_path)
    model_predict = variant_model_from_config(
        model_config,
        checkpoint_path=args.model_checkpoint,
        device=device
    ).eval()

    vinson_data = VariantVinsonData.from_h5(
        args.h5_file,
        adata.obsm['motif_embeddings'],
        is_inference=True
    )

    dataloader = make_loader(
        vinson_data,
        fasta_file=args.fasta_file,
        genotype_file=args.genotype_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    predictions = score_variants_with_variant_model(
        dataloader,
        model_predict,
        device=device
    )

    np.save(args.output, stack_predictions(predictions))
