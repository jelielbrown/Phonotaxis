import torch
from torch.utils.data import Dataset
from .dataset import load_dictionary
from .tokenizer import PhonemeTokenizer, extract_phonemes

import random
from functools import partial
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

def collect_pronunciations(dictionary):
    pronunciations = set()
    for variants in dictionary.values():
        for pronunciation in variants:
            pronunciations.add(tuple(pronunciation))
    return sorted(pronunciations)

def split_pronunciations(pronunciations, seed=42):
    # the seed being 42 is arbitrary
    shuffled = list(pronunciations)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    train_end = int(total * 0.8)
    val_end = int(total * 0.9)
    train = shuffled[:train_end]
    validation = shuffled[train_end:val_end]
    test = shuffled[val_end:]
    return train, validation, test

class PronunciationDataset(Dataset):
    def __init__(self, pronunciations, tokenizer):
        self.pronunciations = pronunciations
        self.tokenizer = tokenizer
    def __len__(self):
        return len(self.pronunciations)
    def __getitem__(self, index):
        pronunciation = self.pronunciations[index]
        encoded = self.tokenizer.encode(pronunciation)
        inputs = torch.tensor(encoded[:-1], dtype=torch.long)
        targets = torch.tensor(encoded[1:], dtype=torch.long)
        return inputs, targets
    
def collate_batch(batch, pad_id):
    inputs, targets = zip(*batch)
    inputs = pad_sequence(
        inputs,
        batch_first=True,
        padding_value=pad_id
    )
    targets = pad_sequence(
        targets,
        batch_first=True,
        padding_value=pad_id
    )
    return inputs, targets

def create_dataloaders(pronunciations, tokenizer, batch_size=64, seed=42):
    train, validation, test = split_pronunciations(
        pronunciations, seed
    )

    train_dataset = PronunciationDataset(train, tokenizer)
    val_dataset = PronunciationDataset(validation, tokenizer)
    test_dataset = PronunciationDataset(test, tokenizer)
    
    collate = partial(
        collate_batch,
        pad_id=tokenizer.pad_id
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate
    )

    return train_loader, val_loader, test_loader

def main():
    dictionary = load_dictionary()
    phonemes = extract_phonemes(dictionary)
    tokenizer = PhonemeTokenizer(phonemes)
    pronunciations = collect_pronunciations(dictionary)
    
    train, validation, test = create_dataloaders(
        pronunciations, tokenizer
    )

    print("Training samples:", len(train.dataset))
    print("Validation samples:", len(validation.dataset))
    print("Testing samples:", len(test.dataset))
    inputs, targets = next(iter(train))
    print("Input dimensions:", inputs.shape)
    print("Target dimensions:", targets.shape)
    
    print("Example input:", inputs[0])
    print("Example target:", targets[0])

if __name__ == "__main__":
    main()
