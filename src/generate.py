import argparse
import math
import torch
from .model import PhonotaxisModel
from .tokenizer import PhonemeTokenizer
from .dataset import load_dictionary
from .training_data import collect_pronunciations

