import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


# Stop words that we avoid transforming -- these are mostly function words whose
# substitution would hurt fluency without adding realistic perturbation.
_STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now",
}


# Neighbors on a US-QWERTY keyboard (same row + horizontally adjacent in the row
# above/below). Used to simulate realistic typos from fat-fingered key presses.
_KEYBOARD_NEIGHBORS = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr",
    "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn",
    "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp",
    "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy",
    "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu",
    "z": "asx",
}


def _get_synonym(word):
    """Return a single-word WordNet synonym for `word` or None if none available."""
    lower = word.lower()
    synonyms = set()
    for syn in wordnet.synsets(lower):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ")
            if " " in name:
                continue
            if name.lower() == lower:
                continue
            if not name.isalpha():
                continue
            synonyms.add(name)
    if not synonyms:
        return None
    return random.choice(sorted(synonyms))


def _introduce_typo(word):
    """Replace one random letter of `word` with a QWERTY-neighbor key.

    Returns the perturbed word or the original if no letter can be perturbed.
    """
    if len(word) < 4:
        return word
    # Pick an index away from word boundaries (users rarely mistype first/last
    # letter without noticing -- but interior typos slip through).
    candidate_idxs = [i for i in range(1, len(word) - 1) if word[i].isalpha()]
    if not candidate_idxs:
        return word
    idx = random.choice(candidate_idxs)
    ch = word[idx]
    neighbors = _KEYBOARD_NEIGHBORS.get(ch.lower())
    if not neighbors:
        return word
    new_ch = random.choice(neighbors)
    if ch.isupper():
        new_ch = new_ch.upper()
    return word[:idx] + new_ch + word[idx + 1 :]


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Transformation: combined WordNet synonym replacement + light QWERTY
    # keyboard typos. For every content token (alphabetic, length >= 4, not a
    # stop word) we first try with probability 0.5 to replace it with a
    # random single-word WordNet synonym (preserving the original capitaliza-
    # tion). Independently, every such content token (including ones already
    # replaced) is subjected with probability 0.20 to a keyboard typo that
    # substitutes one interior letter with a neighboring QWERTY key.
    #
    # This is a "reasonable" transformation because real users:
    #   * paraphrase reviews using different vocabulary (synonym swap), and
    #   * frequently make small typos when typing quickly on a keyboard.
    # The result is readable to a human who would still assign the same
    # sentiment label; it is *not* gibberish.

    text = example["text"]
    # Replace HTML line breaks that are common in IMDB reviews.
    text = text.replace("<br />", " ")

    tokens = word_tokenize(text)
    p_synonym = 0.5
    p_typo = 0.2
    new_tokens = []
    for tok in tokens:
        lower = tok.lower()
        is_content = (
            tok.isalpha()
            and len(tok) >= 4
            and lower not in _STOP_WORDS
        )
        current = tok
        if is_content and random.random() < p_synonym:
            syn = _get_synonym(tok)
            if syn is not None:
                if tok.isupper():
                    syn = syn.upper()
                elif tok[0].isupper():
                    syn = syn.capitalize()
                current = syn
        # A second, independent chance to introduce a typo in the (possibly
        # already replaced) content token.
        if is_content and len(current) >= 4 and current.isalpha() and random.random() < p_typo:
            current = _introduce_typo(current)
        new_tokens.append(current)

    example["text"] = TreebankWordDetokenizer().detokenize(new_tokens)

    ##### YOUR CODE ENDS HERE ######

    return example
