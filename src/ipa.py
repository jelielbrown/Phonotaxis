# Author note: this module converts generated phonemes into
# the International Phonetic Alphabet (IPA), standardly used
# by linguists.
CONSONANTS = {
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ"
}

VOWELS = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "ER": "ɝ",
    "EY": "eɪ",
    "IH": "ɪ",
    "IY": "i",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "u"
}

def arpabet_to_ipa(pronunciation):
    symbols = []

    for phoneme in pronunciation:
        if phoneme in CONSONANTS:
            symbols.append(CONSONANTS[phoneme])
        elif phoneme == "AH0":
            symbols.append("ə")
        elif phoneme == "ER0":
            symbols.append("ɚ")
        elif (
            phoneme[:-1] in VOWELS and phoneme[-1:] in ("0", "1", "2")
        ):
            symbols.append(VOWELS[phoneme[:-1]])
        else:
            raise ValueError("Unknown phoneme: " + phoneme)
    return "/" + "".join(symbols) + "/"

def get_stress_pattern(pronunciation):
    stress = []

    for phoneme in pronunciation:
        if (
            phoneme[:-1] in VOWELS and phoneme[-1:] in ("0", "1", "2")
        ):
            stress.append(int(phoneme[-1]))
    return stress
