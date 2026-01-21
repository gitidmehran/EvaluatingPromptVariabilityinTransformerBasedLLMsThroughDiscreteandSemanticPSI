import pandas as pd
from config import OUTPUT_DIR, DATA_PATH
from prompts import PROMPTS
from datasetloader import load_boolq_dataset
from analyze import analyze_model
from visualize import visualize
from models import preload_models
MODELS = [
    "facebook/bart-large",
    "t5-large",
    "google/flan-t5-large",
    "allenai/unifiedqa-t5-large"
    # "google/t5-v1_1-large"
]

if __name__ == "__main__":
    df_data = load_boolq_dataset(sample_size=100)
    df_data.to_csv(DATA_PATH, index=False)

    preloaded_models = preload_models(MODELS)

    all_dfs = []
    for model_name in MODELS:
        print(f"Running: {model_name}")
        result = analyze_model(df_data, model_name, PROMPTS, preloaded_models[model_name])
        all_dfs.append(result)

    final_df = pd.concat(all_dfs)
    final_df.to_csv(f"{OUTPUT_DIR}/results.csv", index=False)
    visualize(final_df, OUTPUT_DIR)

    summary = final_df.groupby("model")[["psi_discrete", "psi_semantic"]].agg(['mean', 'std'])
    summary.to_csv(f"{OUTPUT_DIR}/summary_statistics.csv")


# if __name__ == "__main__":
#     # Load dataset using Hugging Face BoolQ
#     df_data = load_boolq_dataset(sample_size=100)
#     df_data.to_csv(DATA_PATH, index=False)

#     all_dfs = []
#     for model in MODELS:
#         print(f"Running: {model}")
#         result = analyze_model(df_data, model, PROMPTS)
#         all_dfs.append(result)

#     final_df = pd.concat(all_dfs)
#     final_df.to_csv(f"{OUTPUT_DIR}/results.csv", index=False)
#     visualize(final_df, OUTPUT_DIR)

#     summary = final_df.groupby("model")[["psi_discrete", "psi_semantic"]].agg(['mean', 'std'])
#     summary.to_csv(f"{OUTPUT_DIR}/summary_statistics.csv")
