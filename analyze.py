import pandas as pd
from models import run_model
from metrics import psi_discrete, psi_semantic

# def analyze_model(data, model_name, prompts):
#     results = []
#     for _, row in data.iterrows():
#         input_text, task = row['input'], row['task']
#         variants = prompts[task]
#         outputs = [run_model(model_name, input_text, p) for p in variants]
#         results.append({
#             "id": row["id"],
#             "task": task,
#             "psi_discrete": round(psi_discrete(outputs), 3),
#             "psi_semantic": round(psi_semantic(outputs), 3),
#             "model": model_name
#         })
#     return pd.DataFrame(results)


def analyze_model(data, model_name, prompts, preloaded_model):
    results = []
    for _, row in data.iterrows():
        input_text, task = row['input'], row['task']
        variants = prompts[task]
        outputs = [run_model(preloaded_model, input_text, p) for p in variants]
        results.append({
            "id": row["id"],
            "task": task,
            "psi_discrete": round(psi_discrete(outputs), 3),
            "psi_semantic": round(psi_semantic(outputs), 3),
            "model": model_name
        })
    return pd.DataFrame(results)