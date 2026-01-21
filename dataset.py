import pandas as pd
from config import DATA_PATH

def load_dataset():
    questions = [
        ("Is the sky blue?", True),
        ("Can dogs bark?", True),
        ("Is water dry?", False),
        ("Do birds swim?", False),
        ("Can humans breathe air?", True)
    ]
    data = [{
        "id": f"boolq_{i+1:03d}",
        "task": "BoolQ",
        "input": q,
        "label": "yes" if a else "no"
    } for i, (q, a) in enumerate(questions)]
    df = pd.DataFrame(data)
    df.to_csv(DATA_PATH, index=False)
    return df