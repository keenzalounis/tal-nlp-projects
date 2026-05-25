# vectorize.py
from __future__ import annotations

from typing import Dict, List, Union

from constants import UNK_ID, UNK_TOKEN

try:
    import numpy as np
except ImportError:  # numpy is optional by course rules
    np = None  # type: ignore


Vocab = Dict[str, int]
SparseVec = Dict[int, int]
DenseVec = "np.ndarray"  # type: ignore[name-defined]
Vector = Union[SparseVec, DenseVec]


def build_vocab(tokenized_texts: List[List[str]], vocab_size: int) -> Vocab:
    """
    Build token->id vocabulary from tokenized TRAIN texts only.

    Requirements:
      - reserve id 0 for <unk>
      - keep top (vocab_size-1) tokens by frequency
      - tie-break tokens with same frequency lexicographically
    """
    #Compter les fréquences globales de chaque token
    token_freqs: Dict[str, int] = {}
    for sentence in tokenized_texts:
        for token in sentence:
            token_freqs[token] = token_freqs.get(token, 0) + 1
    #trie d'abord par nom (alphabétique)
    all_tokens = sorted(token_freqs.keys())
    #trie par fréquence (décroissant)
    top_tokens = sorted(all_tokens, key=lambda t: token_freqs[t], reverse=True)

    #Garder les meilleurs
    selected_tokens = top_tokens[:vocab_size - 1]

    #Construire le dictionnaire final
    vocab: Vocab = {UNK_TOKEN: UNK_ID} 
    for idx, token in enumerate(selected_tokens, start=1):
        vocab[token] = idx

    return vocab
    raise NotImplementedError


def vectorize_counts(tokens: List[str], vocab: Vocab) -> Vector:
    """
    Convert a token list into a sentence vector.

    Allowed return types (your choice):
      - Sparse: {token_id: count}
      - Dense: numpy array shape (len(vocab),), dtype int

    Unknown tokens map to UNK_ID.
    """
    sparse_vector: SparseVec = {}

    for token in tokens:
        token_id = vocab.get(token, UNK_ID)
        sparse_vector[token_id] = sparse_vector.get(token_id, 0) + 1
    return sparse_vector
    raise NotImplementedError


def vectorize_corpus(tokenized_texts: List[List[str]], vocab: Vocab) -> List[Vector]:
    return [vectorize_counts(toks, vocab) for toks in tokenized_texts]


def get_count(x: Vector, idx: int) -> int:
    """
    Representation-independent access to a token count.
    Must work for both sparse dict and dense numpy array.
    """
    # If students return dense numpy arrays, np will typically be available.
    if np is not None and isinstance(x, np.ndarray):
        return int(x[idx])
    # Otherwise assume sparse dict
    return int(x.get(idx, 0))  # type: ignore[union-attr]
