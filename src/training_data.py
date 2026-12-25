import torch
from torch.utils.data import Dataset
from .dataset import load_dictionary
from .tokenizer import PhonemeTokenizer, extract_phonemes

def collect_pronunciations(dictionary):
    pronunciations = set()
    for variants in dictionary.values():
        for pronunciation in variants:
            pronunciations.add(tuple(pronunciation))
    return sorted(pronunciations)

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
    
def main():
    dictionary = load_dictionary()
    phonemes = extract_phonemes(dictionary)
    tokenizer = PhonemeTokenizer(phonemes)
    pronunciations = collect_pronunciations(dictionary)
    dataset = PronunciationDataset(pronunciations, tokenizer)
    
    print("Unique pronunciations:", len(dataset))
    print("Vocabulary size:", tokenizer.vocab_size)

    inputs, targets = dataset[0]

    print("Original pronunciation:", pronunciations[0])
    print("Input tensor:", inputs)
    print("Target tensor:", targets)

if __name__ == "__main__":
    main()
