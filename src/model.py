# NOTE FROM JELIEL BROWN
# Goal: Gated Recurrent Unit neural network.
# A GRU would be most suited for processing sequential information.
# In the field of phonotactics, the
# plausibility of a phoneme very often
# depends on the preceding phonemes.

import torch
from torch import nn
from .dataset import load_dictionary
from .tokenizer import PhonemeTokenizer, extract_phonemes
from .training_data import collect_pronunciations, create_dataloaders

class PhonotaxisModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=32, hidden_dim=64, pad_id=0):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id
        )
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            batch_first=True
        )
        self.output = nn.Linear(
            hidden_dim,
            vocab_size
        )
    
    def forward(self, inputs, hidden=None):
        embedded = self.embedding(inputs)
        gru_output, hidden = self.gru(embedded, hidden)
        logits = self.output(gru_output)
        return logits, hidden
    
def main():
    dictionary = load_dictionary()
    phonemes = extract_phonemes(dictionary)
    tokenizer = PhonemeTokenizer(phonemes)
    pronunciations = collect_pronunciations(dictionary)

    train_loader, _, _ = create_dataloaders(
        pronunciations, tokenizer
    )
    model = PhonotaxisModel(
        tokenizer.vocab_size,
        pad_id=tokenizer.pad_id
    )

    inputs, targets = next(iter(train_loader))
    with torch.no_grad():
        logits, hidden = model(inputs)

    print(model)
    print("Input shape:", inputs.shape)
    print("Target shape:", targets.shape)
    print("Output shape:", logits.shape)
    print("Hidden state shape:", hidden.shape)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)

if __name__ == "__main__":
    main()
