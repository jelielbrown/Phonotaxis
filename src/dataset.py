import cmudict

def load_dictionary():
    return cmudict.dict()

def main():
    dictionary = load_dictionary()
    print("Dictionary size:", len(dictionary))
    word = input("Enter an English word: ").lower()

    if word in dictionary:
        pronunciations = dictionary[word]
        for pronunciation in pronunciations:
            print(pronunciation)
    else:
        print("Word not found.")

if __name__ == "__main__":
    main()

# The cmudict.dict() function returns a Python dictionary that maps words to lists of pronunciations
# Conceptually, it looks like this below (nested lists are because words can have many pronunciations):

# {
#    "cat": [["K", "AE1", "T"]],
#    "dog": [["D", "AO1", "G"]],
#    "fish": [["F", "IH1", "SH"]],
#    "read": [
#        ["R", "EH1", "D"],
#        ["R", "IY1", "D"]
#    ]
# }
