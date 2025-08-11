import numpy as np
from pytorch_forecasting import TimeSeriesDataSet
from tft.model.tft import TFTModel


class InvertedTFT:
    """
    Inverted TFT: trains the TFT on an inverted target (e.g. -Close for the bear phase).
    If dataset is already ready (TimeSeriesDataSet), it is assumed that target is already inverted.
    If dataset has a .dataframe or is a regular DataFrame, a TimeSeriesDataSet is created with target inverted.
    """

    def __init__(self, dataset, **tft_kwargs):
        if isinstance(dataset, TimeSeriesDataSet):
            self.model = TFTModel(dataset, **tft_kwargs)
            self.inverted = True
            self.dataset = dataset
            return

        # If it is an object with .dataframe and .target
        if hasattr(dataset, "dataframe"):
            df = dataset.dataframe.copy()
            target_col = dataset.target
            enc_len = getattr(dataset, "max_encoder_length", 60)
            hor_len = getattr(dataset, "max_prediction_length", 5)
            static_categoricals = getattr(dataset, "static_categoricals", ["asset_id"])
            static_reals = getattr(dataset, "static_reals", [])
            tv_known_cat = getattr(dataset, "time_varying_known_categoricals", [])
            tv_known_real = getattr(
                dataset, "time_varying_known_reals", ["time_idx", "log_return"]
            )
            tv_unkn_cat = getattr(dataset, "time_varying_unknown_categoricals", [])
            tv_unkn_real = getattr(
                dataset, "time_varying_unknown_reals", ["Close", "Volume"]
            )
        else:
            # If this is a normal DataFrame
            df = dataset.copy()
            target_col = "Close"
            enc_len = 60
            hor_len = 5
            static_categoricals = ["asset_id"]
            static_reals = []
            tv_known_cat = []
            tv_known_real = ["time_idx", "log_return"]
            tv_unkn_cat = []
            tv_unkn_real = ["Close", "Volume"]

        # Invert target only
        df[target_col] = -df[target_col]

        # Recalculate log_return
        if "log_return" in df.columns:
            df["log_return"] = np.log(df["Close"] / df["Close"].shift(1)).fillna(0.0)

        # Ensure that all required columns are present
        required_cols = (
            static_categoricals
            + static_reals
            + tv_known_cat
            + tv_known_real
            + tv_unkn_cat
            + tv_unkn_real
            + ["asset_id", "time_idx", "Close", "Volume"]
        )
        for col in set(required_cols):
            if col not in df.columns:
                df[col] = 0

        if "time_idx" not in df.columns:
            df["time_idx"] = np.arange(len(df))

        group_ids = static_categoricals if static_categoricals else ["asset_id"]

        # Create TimeSeriesDataSet
        inverted_ds = TimeSeriesDataSet(
            df,
            time_idx="time_idx",
            target=target_col,
            group_ids=group_ids,
            max_encoder_length=enc_len,
            max_prediction_length=hor_len,
            static_categoricals=static_categoricals,
            static_reals=static_reals,
            time_varying_known_categoricals=tv_known_cat,
            time_varying_known_reals=tv_known_real,
            time_varying_unknown_categoricals=tv_unkn_cat,
            time_varying_unknown_reals=tv_unkn_real,
            add_relative_time_idx=True,
            add_target_scales=True,
            allow_missing_timesteps=True,
        )

        self.model = TFTModel(inverted_ds, **tft_kwargs)
        self.inverted = True
        self.dataset = inverted_ds

    def fit(self, *args, **kwargs):
        """Train the underlying TFT model on the inverted data."""
        return self.model.fit(*args, **kwargs)

    def predict(self, *args, **kwargs):
        """Invert predictions back to original sign."""
        pred = self.model.predict(*args, **kwargs)
        return -pred
