import argparse
import math
import torch
from .model import PhonotaxisModel
from .tokenizer import PhonemeTokenizer
from .dataset import load_dictionary
from .training_data import collect_pronunciations
from .ipa import arpabet_to_ipa, get_stress_pattern

def load_model(checkpoint_path="models/phonotaxis_en.pt"):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )
    tokenizer = PhonemeTokenizer(
        checkpoint["tokens"][3:]
    )

    if tokenizer.tokens != checkpoint["tokens"]:
        raise ValueError("Checkpoint vocabulary mismatch.")

    model = PhonotaxisModel(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        pad_id=checkpoint["pad_id"]
    )
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_pronunciation(model, tokenizer, temperature=0.8, min_phonemes=2, max_phonemes=18):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive.")
    if min_phonemes < 1 or max_phonemes < min_phonemes:
        raise ValueError("Invalid pronunciation length limits.")
    generated = [tokenizer.start_id]

    current_token = torch.tensor(
        [[tokenizer.start_id]],
        dtype=torch.long
    )
    hidden = None

    for step in range(max_phonemes + 1):
        logits, hidden = model(current_token, hidden)
        next_logits = logits[0, -1].clone()
        next_logits[tokenizer.pad_id] = float("-inf")
        next_logits[tokenizer.start_id] = float("-inf")

        if step < min_phonemes:
            next_logits[tokenizer.end_id] = float("-inf")

        probabilities = torch.softmax(
            next_logits / temperature,
            dim=-1
        )

        next_id = torch.multinomial(
            probabilities,
            num_samples=1
        ).item()

        if next_id == tokenizer.end_id:
            return tokenizer.decode(generated)
        if step == max_phonemes:
            return None
        generated.append(next_id)

        current_token = torch.tensor(
            [[next_id]],
            dtype=torch.long
        )

    return None

def generate_words(model, tokenizer, count=10, temperature=0.8, excluded=None):
    results = []
    seen = set(excluded or [])
    attempts = 0

    while len(results) < count and attempts < count * 100:
        pronunciation = generate_pronunciation(
            model,
            tokenizer,
            temperature=temperature
        )
        attempts += 1

        if pronunciation is None:
            continue
        key = tuple(pronunciation)
        if key not in seen:
            results.append(pronunciation)
            seen.add(key)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--allow-known", action="store_true")
    args = parser.parse_args()

    if args.count < 1:
        parser.error("Count must be positive.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Temperature must be positive.")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    model, tokenizer = load_model()

    if args.allow_known:
        known = None
    else:
        dictionary = load_dictionary()
        known = collect_pronunciations(dictionary)

    words = generate_words(
        model,
        tokenizer,
        count=args.count,
        temperature=args.temperature,
        excluded=known
    )

    print("\nEnglish Phonological Generator")
    print("Temperature:", args.temperature)
    print()

    for index, pronunciation in enumerate(words, 1):
        ipa = arpabet_to_ipa(pronunciation)
        stress = get_stress_pattern(pronunciation)
        stress_string = "-".join(
            str(value) for value in stress
        )

        if not stress_string:
            stress_string = "none"
        
        print(str(index) + ".", ipa)
        print("    ARPAbet:", " ".join(pronunciation))
        print("    Stress:", stress_string)

    print("\nGenerated sequences:", len(words))

    if len(words) < args.count:
        print("Generation attempt limit reached.")

if __name__ == "__main__":
    main()
