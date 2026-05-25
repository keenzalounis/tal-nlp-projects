# pretokenize.py
from __future__ import annotations

import re
from typing import List

# Fixed rule from the lab sheet
#le regex qui detecte les mots les chiffre et tou ce qui nest ni un mot ni un chiffre 
PRETOKENIZE_PATTERN = re.compile(r" [a-z]+(?:'[a-z]+)? | \d+ |[^\w\s]")


def pretokenize(text: str) -> List[str]:
    """
    Deterministic pre-tokenization:
      - lowercase
      - regex findall with PRETOKENIZE_PATTERN
    """
    #tout mettre en minuscule
    text = text.lower()
    #La méthode findall parcourt le texte et extrait toutes les parties qui correspondent à la regex définie plus haut et les retourne sous forme de lise
    return PRETOKENIZE_PATTERN.findall(text)
