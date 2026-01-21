from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import os

def preload_models(model_names, cache_dir="./models"):
    os.makedirs(cache_dir, exist_ok=True)
    models = {}

    for name in model_names:
        print(f"Downloading and loading: {name}")
        model_path = os.path.join(cache_dir, name.replace("/", "_"))

        # Download and cache in custom path
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(name, cache_dir=model_path)

        models[name] = {"tokenizer": tokenizer, "model": model, "local_path": model_path}

    return models
def run_model(preloaded, input_text, prompt):
    tokenizer = preloaded["tokenizer"]
    model = preloaded["model"]
    inputs = tokenizer(prompt + input_text, return_tensors="pt", truncation=True)
    output = model.generate(**inputs)
    return tokenizer.decode(output[0], skip_special_tokens=True)