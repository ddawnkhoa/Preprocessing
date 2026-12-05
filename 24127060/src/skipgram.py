"""Skip-gram with negative sampling implemented using PyTorch."""

from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size, dimensions):
        super().__init__()
        self.input_embeddings = nn.Embedding(vocab_size, dimensions, sparse=True)
        self.output_embeddings = nn.Embedding(vocab_size, dimensions, sparse=True)
        nn.init.uniform_(self.input_embeddings.weight, -0.5 / dimensions, 0.5 / dimensions)
        nn.init.zeros_(self.output_embeddings.weight)

    def forward(self, centers, contexts, negatives):
        center = self.input_embeddings(centers)
        positive = self.output_embeddings(contexts)
        negative = self.output_embeddings(negatives)
        positive_score = torch.sum(center * positive, dim=1)
        negative_score = torch.bmm(negative, center.unsqueeze(2)).squeeze(2)
        return -(F.logsigmoid(positive_score) + F.logsigmoid(-negative_score).sum(dim=1)).mean()


def train_skipgram(documents, *, seed=42, dimensions=50, window=2, min_count=2,
                   max_tokens=120, negative_samples=5, epochs=3, batch_size=2048):
    """Train on train documents only; randomly sample one context per center."""
    if not documents or window < 1 or negative_samples < 1:
        raise ValueError("Documents, window and negative sample count must be non-empty.")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    tokenized = [text.split()[:max_tokens] for text in documents]
    counts = Counter(word for tokens in tokenized for word in tokens)
    vocabulary = sorted(word for word, count in counts.items() if count >= min_count)
    if len(vocabulary) < 2:
        raise ValueError("At least two distinct words are required.")
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    weights = np.array([counts[word] for word in vocabulary], dtype=np.float64) ** 0.75
    weights /= weights.sum()
    centers, contexts = [], []
    for tokens in tokenized:
        ids = np.array([word_to_id[word] for word in tokens if word in word_to_id], dtype=np.int64)
        if len(ids) < 2:
            continue
        positions = np.arange(len(ids))
        offsets = rng.integers(-window, window, size=len(ids))
        offsets[offsets >= 0] += 1
        context_positions = positions + offsets
        valid = (context_positions >= 0) & (context_positions < len(ids))
        centers.append(ids[positions[valid]])
        contexts.append(ids[context_positions[valid]])
    if not centers:
        raise ValueError("No valid word-context pairs were produced.")
    centers = np.concatenate(centers)
    contexts = np.concatenate(contexts)
    model = SkipGramNS(len(vocabulary), dimensions)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.01)
    distribution = torch.tensor(weights, dtype=torch.float32)
    losses = []
    for epoch in range(epochs):
        order = rng.permutation(len(centers))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            center_batch = torch.from_numpy(centers[indices])
            context_batch = torch.from_numpy(contexts[indices])
            negative_batch = torch.multinomial(
                distribution, len(indices) * negative_samples, replacement=True
            ).reshape(len(indices), negative_samples)
            optimizer.zero_grad()
            loss = model(center_batch, context_batch, negative_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        losses.append(total_loss / len(order))
        print(f"Epoch {epoch + 1}/{epochs}: loss = {losses[-1]:.6f}")
    vectors = model.input_embeddings.weight.detach().numpy().copy()
    return word_to_id, vectors, losses, len(centers)


def mean_document_vector(text, word_to_id, vectors):
    """Average known word vectors; return zero if no word is known."""
    indices = [word_to_id[word] for word in text.split() if word in word_to_id]
    if not indices:
        return np.zeros(vectors.shape[1], dtype=np.float32)
    return vectors[indices].mean(axis=0)
