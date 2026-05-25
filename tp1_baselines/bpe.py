# bpe.py
from __future__ import annotations

from typing import Dict, List, Tuple

from constants import EOW_TOKEN


Pair = Tuple[str, str]
Merges = List[Pair]
WordFreq = Dict[str, int]


def build_word_freq(pretokenized_sentences: List[List[str]]) -> WordFreq:
    """
    Count word (pre-token) frequencies from pretokenized training data.
    """
    freq: WordFreq = {}
    for sent in pretokenized_sentences:
        for w in sent:
            freq[w] = freq.get(w, 0) + 1
    return freq


def init_representation(word: str) -> List[str]:
    """
    rho_0(word): list of characters + EOW marker.
    Example: "good" -> ["g","o","o","d","</w>"]
    """
    # On transforme le mot en liste de caractères et on ajoute la constante EOW_TOKEN
    return list(word)+[EOW_TOKEN]
    raise NotImplementedError


def merge_pair_in_sequence(seq: List[str], a: str, b: str, new_sym: str) -> List[str]:
    """
    Replace every non-overlapping occurrence of adjacent pair (a,b) by new_sym,
    scanning left-to-right.

    Example:
      seq = ["a","b","a","b"], merge (a,b)->"ab" => ["ab","ab"]
    """
    #scanner la liste et fusionner deux éléments adjacents()
    new_seq=[]
    i=0
    while i< len(seq):
    # Si on trouve la paire (a, b)
        if i < len(seq) - 1 and seq[i] == a and seq[i+1] == b:
            new_seq.append(new_sym)
            i += 2  # On saute les deux éléments fusionnés
        else:
            new_seq.append(seq[i])
            i += 1
    return new_seq
    raise NotImplementedError


def count_pairs(word_freq: WordFreq, reps: Dict[str, List[str]]) -> Dict[Pair, int]:
    """
    Compute weighted adjacent pair counts:
      count(a,b) = sum_w freq(w) * (# occurrences of (a,b) in reps[w])
    """
    pair_counts: Dict[Pair, int] = {}
    # On parcourt chaque mot (w) et sa représentation actuelle 
    for w, symbols in reps.items():
        freq = word_freq[w] # Fréquence du mot dans le corpus 
        
        # On parcourt la liste des symboles pour trouver les paires adjacentes
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i+1])
            
            pair_counts[pair] = pair_counts.get(pair, 0) + freq
            
    return pair_counts
    raise NotImplementedError


def choose_best_pair(pair_counts: Dict[Pair, int]) -> Pair:
    """
    Deterministic choice:
      1) maximum count
      2) if tied, prefer pairs that do NOT contain EOW_TOKEN
      3) if still tied, lexicographically smallest pair
    """
    pairs = sorted(pair_counts.keys())
    best = max(pairs, key=lambda p: (pair_counts[p], EOW_TOKEN not in p))
    return best
    raise NotImplementedError


def train_bpe(word_freq: WordFreq, merges: int) -> Merges:
    """
    Train word-level BPE and return the merge list [(a1,b1),...,(aM,bM)].

    Notes:
      - Represent each word as chars + </w>
      - Each merge creates new_sym = a+b (string concatenation)
      - Apply merge to ALL word representations
    """
    reps = {w: init_representation(w) for w in word_freq.keys()}
    merges_list: Merges = []

    for _ in range(merges):
        pair_counts = count_pairs(word_freq, reps)
        
        if not pair_counts:
            break
            
        best_pair = choose_best_pair(pair_counts)
        a, b = best_pair
        new_sym = a + b 

        merges_list.append(best_pair)
     
        for w in reps:
            reps[w] = merge_pair_in_sequence(reps[w], a, b, new_sym)

    return merges_list
    raise NotImplementedError


def encode_word(word: str, merges_list: Merges) -> List[str]:
    """
    Encode a single pre-token word using learned merges.
    Must remove the standalone </w> in the final output.
    """
    symbols = init_representation(word)
    for a, b in merges_list:
        new_sym = a + b
        symbols = merge_pair_in_sequence(symbols, a, b, new_sym)
    return [s for s in symbols if s != EOW_TOKEN]
    raise NotImplementedError


def encode_sentence(words: List[str], merges_list: Merges) -> List[str]:
    """
    Encode a sentence (list of pre-token words) as a flat list of BPE tokens.
    """
    encoded_sentence = []
    for w in words:
        # On encode chaque mot et on ajoute ses tokens à la liste globale
        encoded_sentence.extend(encode_word(w, merges_list))
    return encoded_sentence
    raise NotImplementedError
    
    word = "hug"
    rep = init_representation(word)
    print(f"Représentation de '{word}': {rep}") 
    # Attendu: ['h', 'u', 'g', '</w>']
