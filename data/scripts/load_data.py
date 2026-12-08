import os
from pathlib import Path
from datasets import load_dataset


# def load_data(train: bool):

DATA_PATH = Path("data").resolve()  # .resolve() is preferred over abspath() for absolute paths
path = DATA_PATH / "cleaned_wikimedia"
print(path)

ds = load_dataset(str(path))

df = ds["train"].to_pandas()

print(df.head())
print(df.columns.tolist())

df_sample = df[:100].to_csv("sample_clean.csv", index=False)

