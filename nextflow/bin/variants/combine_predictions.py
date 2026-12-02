import sys
import h5py
import numpy as np
import pandas as pd

h5_file = sys.argv[1]
pred_file = sys.argv[2]
group_name = sys.argv[3]
outfile = sys.argv[4]


def load_h5_as_df(h5_file):
    with h5py.File(h5_file, "r") as f:
        data = {}

        for key in f.keys():
            ds = f[key]

            # decodes both fixed-length and variable-length (VinsonData.write_h5) strings
            if h5py.check_string_dtype(ds.dtype) is not None:
                arr = ds.asstr()[()]
            else:
                arr = ds[()]

            data[key] = arr

    return pd.DataFrame(data)


def prediction_columns(preds):
    """
    Map predictions saved by predict_variant_model.py to output columns.

    (n,) -> 'pred' (allelic imbalance logit, VariantEmbedModel)
    (n, k) -> VariantEmbedDensityModel outputs; the last column is the logit ('pred'),
        the preceding ones are density predictions.
    """
    if preds.ndim == 1:
        return {"pred": preds}

    density_names = {
        1: ["pred_density"],
        2: ["pred_density_ref", "pred_density_alt"],
    }
    n_density = preds.shape[1] - 1
    if n_density not in density_names:
        raise ValueError(f"Unexpected number of prediction columns: {preds.shape[1]}")

    columns = dict(zip(density_names[n_density], preds[:, :-1].T))
    columns["pred"] = preds[:, -1]
    return columns


df = load_h5_as_df(h5_file)

preds = np.load(pred_file)

if len(df) != len(preds):
    raise ValueError(
        f"{group_name}: "
        f"{len(df)} rows but {len(preds)} predictions"
    )

for column, values in prediction_columns(preds).items():
    df[column] = values
df["group_id"] = group_name


df.to_parquet(outfile, index=False)