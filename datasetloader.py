from datasets import load_dataset
import pandas as pd

def load_boolq_dataset(sample_size=10):
    # Load the full BoolQ dataset
    dataset = load_dataset("google/boolq", split="train")

    # Sample a subset for faster testing (can increase later)
    sampled = dataset.shuffle(seed=42).select(range(sample_size))

    # Convert to DataFrame
    df = pd.DataFrame(sampled)
    df["label"] = df["answer"].apply(lambda x: "yes" if x else "no")
    df["task"] = "BoolQ"
    df["id"] = [f"boolq_{i+1:03d}" for i in range(len(df))]
    df = df.rename(columns={"question": "input"})

    return df[["id", "task", "input", "label"]]
