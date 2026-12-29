import argparse
import math
import torch
from .generate import load_model
from .ipa import arpabet_to_ipa, get_stress_pattern

@torch.inference_mode()
def score_pronunciation(model, tokenizer, pronunciation):
    if not pronunciation:
        raise ValueError("Pronunciation cannot be empty!")
    valid_phonemes = set(tokenizer.tokens[3:])