from datasets import load_dataset

ds = load_dataset("wikimedia/wikipedia", "20231101.en")

df = ds["train"].to_pandas()

print(df.head())
print(df.columns.tolist())

df_sample = df[:100].to_csv("sample.csv", index=False)
