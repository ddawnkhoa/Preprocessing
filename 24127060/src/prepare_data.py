"""Load the pinned public datasets and prepare local analysis tables."""

from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CACHE = PROJECT_ROOT / "data" / "raw" / "huggingface"
PROCESSED = PROJECT_ROOT / "data" / "processed"
ELECTRICITY_REVISION = "1543ace631117eb8a4df6bfbd01c6a8fdad74c6c"
IMDB_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"


def _download(repo_id, revision, filename):
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            filename=filename,
            cache_dir=RAW_CACHE,
            token=False,
        )
    )


def prepare_electricity():
    """Select three complete daily series using the source row order."""
    path = _download(
        "sktime/tsf-datasets",
        ELECTRICITY_REVISION,
        "electricity_hourly_dataset/electricity_hourly_dataset.tsf",
    )
    overview, selected = [], []
    with path.open(encoding="cp1252") as source:
        for line in source:
            if line.strip().lower() == "@data":
                break
        for line in source:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, start, values = line.split(":", maxsplit=2)
            values = np.array(
                [float(value) if value != "?" else np.nan for value in values.split(",")]
            )
            values[~np.isfinite(values)] = np.nan
            index = pd.date_range(
                pd.to_datetime(start, format="%Y-%m-%d %H-%M-%S"),
                periods=len(values),
                freq="h",
            )
            series = pd.Series(values, index=index, name=name)
            overview.append(
                {
                    "series": name,
                    "start": index[0],
                    "end": index[-1],
                    "hourly_points": len(series),
                    "missing_hours": int(series.isna().sum()),
                }
            )
            if len(selected) == 3:
                continue
            # Count source timestamps separately from non-missing measurements.
            days = series.resample("D")
            complete_days = days.size().eq(24)
            daily = days.mean().loc[complete_days]
            enough_history = (
                not daily.empty
                and daily.index[-1] + pd.Timedelta(days=1)
                >= daily.index[0] + pd.DateOffset(years=2)
            )
            if (
                enough_history
                and series.notna().all()
                and daily.gt(0).all()
                and daily.nunique() > 1
            ):
                selected.append(daily)

    if len(selected) != 3:
        raise ValueError("Expected three usable electricity series.")
    daily = pd.concat(selected, axis=1, join="inner").asfreq("D")
    daily.index.name = "date"
    if (
        daily.empty
        or daily.index[-1] + pd.Timedelta(days=1)
        < daily.index[0] + pd.DateOffset(years=2)
        or daily.isna().any().any()
    ):
        raise ValueError("Selected series must share at least two complete years.")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(PROCESSED / "electricity_daily.parquet")
    return pd.DataFrame(overview).set_index("series", verify_integrity=True), daily


def prepare_imdb():
    """Keep the official test set and remove exact overlap from training."""
    splits, overview = {}, []
    for split in ("train", "test"):
        path = _download(
            "stanfordnlp/imdb", IMDB_REVISION, f"plain_text/{split}-00000-of-00001.parquet"
        )
        frame = pd.read_parquet(path, columns=["text", "label"])
        overview.append(
            {
                "split": split,
                "rows": len(frame),
                "negative": int(frame["label"].eq(0).sum()),
                "positive": int(frame["label"].eq(1).sum()),
                "missing_text": int(frame["text"].isna().sum()),
                "blank_text": int(frame["text"].str.strip().eq("").sum()),
                "missing_label": int(frame["label"].isna().sum()),
                "duplicate_text_rows": int(frame["text"].duplicated().sum()),
            }
        )
        splits[split] = frame
    summary = pd.DataFrame(overview).set_index("split")
    bad_rows = summary[["missing_text", "blank_text", "missing_label"]].to_numpy().any()
    if bad_rows or not all(
        len(frame) >= 10_000 and set(frame["label"]) == {0, 1}
        for frame in splits.values()
    ):
        raise ValueError("IMDB must provide two usable labeled splits.")
    train = splits["train"]
    overlap_mask = train["text"].isin(splits["test"]["text"])
    overlap = {
        "shared_texts": train.loc[overlap_mask, "text"].nunique(),
        "excluded_train_rows": int(overlap_mask.sum()),
    }
    train = train.loc[~overlap_mask]
    # Exclude conflicting labels and keep one training row per exact text.
    label_counts = train.groupby("text", sort=False)["label"].transform("nunique")
    overlap["conflicting_train_rows"] = int(label_counts.gt(1).sum())
    train = train.loc[label_counts.eq(1)]
    overlap["duplicate_train_rows_removed"] = int(train["text"].duplicated().sum())
    splits["train"] = train.drop_duplicates(subset="text").reset_index(drop=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for split, frame in splits.items():
        frame.to_parquet(PROCESSED / f"imdb_{split}.parquet", index=False)
    return splits, summary, overlap
