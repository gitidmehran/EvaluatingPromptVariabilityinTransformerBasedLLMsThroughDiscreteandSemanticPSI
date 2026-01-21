from itertools import combinations
from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def psi_discrete(outputs):
    pairs = list(combinations(outputs, 2))
    disagree = sum(1 for a, b in pairs if a.strip().lower() != b.strip().lower())
    return disagree / len(pairs)

def psi_semantic(outputs):
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased")
    model.eval()

    embeddings = []
    with torch.no_grad():
        for text in outputs:
            tokens = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
            out = model(**tokens)
            cls = out.last_hidden_state[:, 0, :].squeeze(0).numpy()
            embeddings.append(cls)

    scores = []
    for i in range(len(embeddings)):
        for j in range(i+1, len(embeddings)):
            sim = 1 - cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]
            scores.append(sim)
    return np.mean(scores)