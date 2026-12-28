import argparse
import csv
import math
import time
from pathlib import Path
import torch
from torch import nn
from .dataset import load_dictionary
from .tokenizer import PhonemeTokenizer, extract_phonemes
from .training_data import collect_pronunciations, create_dataloaders
from .model import PhonotaxisModel

def run_epoch(model, loader, criterion, pad_id, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0
    total_tokens = 0

    for batch_number, (inputs, targets) in enumerate(loader, 1):
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            logits, _ = model(inputs)
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()
        token_count = (targets != pad_id).sum().item()
        total_loss += loss.item() * token_count
        total_tokens += token_count

        if training and batch_number % 200 == 0:
            print(
                "Batch:", batch_number,
                "/", len(loader),
                "| Loss:", round(total_loss / total_tokens, 4),
                flush=True
            )
    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    dictionary = load_dictionary()
    phonemes = extract_phonemes(dictionary)
    tokenizer = PhonemeTokenizer(phonemes)
    pronunciations = collect_pronunciations(dictionary)

    train_loader, val_loader, test_loader = create_dataloaders(
        pronunciations,
        tokenizer,
        batch_size=args.batch_size
    )
    model = PhonotaxisModel(
        tokenizer.vocab_size,
        pad_id=tokenizer.pad_id
    )
    criterion = nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_id
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    best_val_loss = float("inf")

    print("Beginning Phonotaxis training...")
    print("Training pronunciations:", len(train_loader.dataset))
    print("Validation pronunciations:", len(val_loader.dataset))
    print("Epochs:", args.epochs)

    with open("results/training_history.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "epoch",
            "train_loss",
            "validation_loss",
            "validation_perplexity",
            "seconds"
        ])

        for epoch in range(1, args.epochs + 1):
            start_time = time.time()
            print("\nEpoch", epoch, "/", args.epochs)

            train_loss = run_epoch(
                model,
                train_loader,
                criterion,
                tokenizer.pad_id,
                optimizer
            )
            val_loss = run_epoch(
                model,
                val_loader,
                criterion,
                tokenizer.pad_id
            )

            perplexity = math.exp(val_loss)
            elapsed = time.time() - start_time

            print("Training loss:", round(train_loss, 4))
            print("Validation loss:", round(val_loss, 4))
            print("Validation perplexity:", round(perplexity, 4))
            print("Epoch duration:", round(elapsed, 1), "seconds")

            writer.writerow([
                epoch,
                train_loss,
                val_loss,
                perplexity,
                elapsed
            ])
            file.flush()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "tokens": tokenizer.tokens,
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": 32,
                    "hidden_dim": 64,
                    "pad_id": tokenizer.pad_id,
                    "epoch": epoch,
                    "validation_loss": val_loss
                }, "models/phonotaxis_en.pt")
                print("The best model has been saved.")


    print("\nTraining complete!")
    print("Best validation loss:", round(best_val_loss, 4))

if __name__ == "__main__":
    main()

