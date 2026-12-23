from .dataset import load_dictionary

def extract_phonemes(dictionary):
    phonemes = set()
    for pronunciations in dictionary.values():
        for pronunciation in pronunciations:
            phonemes.update(pronunciation)
    return sorted(phonemes)

class PhonemeTokenizer:
    def __init__(self, phonemes):
        # Constructor
        self.tokens = ["<PAD>", "<START>", "<END>"]
        self.tokens += sorted(set(phonemes))
        self.token_to_id = {}
        self.id_to_token = {}

        for index, token in enumerate(self.tokens):
            self.token_to_id[token] = index
            self.id_to_token[index] = token

        self.pad_id = self.token_to_id["<PAD>"]
        self.start_id = self.token_to_id["<START>"]
        self.end_id = self.token_to_id["<END>"]
        self.vocab_size = len(self.tokens)
    
    def encode(self, phonemes):
        # Encoding logic
        encoded = [self.start_id]

        for phoneme in phonemes:
            encoded.append(self.token_to_id[phoneme])
        encoded.append(self.end_id)
        return encoded
    
    def decode(self, token_ids):
        # Decoding logic
        decoded = []

        for token_id in token_ids:
            token = self.id_to_token[token_id]
            if token not in ["<PAD>", "<START>", "<END>"]:
                decoded.append(token)
        return decoded
    
def main():
    dictionary = load_dictionary()
    phonemes = extract_phonemes(dictionary)
    tokenizer = PhonemeTokenizer(phonemes)
    print("Phoneme Inventory:", phonemes)
    print("Phoneme Count:", len(phonemes))
    print("Vocabulary Size:", tokenizer.vocab_size)
    word = input("Enter an English word: ").lower()

    if word in dictionary:
        for pronunciation in dictionary[word]:
            encoded = tokenizer.encode(pronunciation)
            decoded = tokenizer.decode(encoded)
            print("Original:", pronunciation)
            print("Encoded:", encoded)
            print("Decoded:", decoded)
    else:
        print("Word not found.")

if __name__ == "__main__":
    main()
    