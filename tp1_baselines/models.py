# models.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Set

from bpe import encode_word, Merges
from constants import UNK_ID
from vectorize import Vector, Vocab, get_count


@dataclass
class MajorityBaseline:
    majority_label: int = 0

    def fit(self, y_train: Sequence[int]) -> None:
        """
        Store the most frequent label in y_train.
        In case of tie, predict 1 (deterministic).
        """
       # On compte les occurrences de 1
        num_pos = sum(y_train)
        num_neg = len(y_train) - num_pos
        
        # Règle : Si égalité ou majorité de 1 -> 1, sinon 0.
        self.majority_label = 1 if num_pos >= num_neg else 0

    def predict(self, X: Sequence[Vector]) -> List[int]:
        return [self.majority_label for _ in X]


@dataclass
class LexiconHeuristic:
    pos_words: List[str]
    neg_words: List[str]
    threshold: int = 0  # score >= threshold => predict 1

    pos_ids: Set[int] = None
    neg_ids: Set[int] = None

    def fit(self, merges: Merges, vocab: Vocab) -> None:
        """
        Tokenize each lexicon word with BPE (encode_word),
        map BPE tokens to ids using vocab, store as sets pos_ids/neg_ids.
        Unknown tokens map to UNK_ID.
        """
        self.pos_ids = set()
        self.neg_ids = set()

        # On traite les mots positifs
        for word in self.pos_words:
            tokens = encode_word(word, merges)
            for tok in tokens:
                # On récupère l'ID 
                self.pos_ids.add(vocab.get(tok, UNK_ID))

        # On traite les mots négatifs
        for word in self.neg_words:
            tokens = encode_word(word, merges)
            for tok in tokens:
                self.neg_ids.add(vocab.get(tok, UNK_ID))

    def predict(self, X: Sequence[Vector]) -> List[int]:
        """
        score(x) = sum_{i in pos_ids} count(x,i) - sum_{i in neg_ids} count(x,i)
        predict 1 if score >= threshold else 0
        """
        predictions = []
        for x in X:
            # Calcul de la somme des comptes pour les IDs positifs
            score_pos = sum(get_count(x, i) for i in self.pos_ids)
            # Calcul de la somme des comptes pour les IDs négatifs
            score_neg = sum(get_count(x, i) for i in self.neg_ids)
            
            score = score_pos - score_neg
            predictions.append(1 if score >= self.threshold else 0)
            
        return predictions
