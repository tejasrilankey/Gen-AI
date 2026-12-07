from transformers import AutoTokenizer

print("Loading BPE - GPT-2...")
bpe = AutoTokenizer.from_pretrained("gpt2")

print("Loading WordPiece - Multilingual BERT...")
wordpiece = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

print("Loading SentencePiece - XLM-R...")
sentencepiece = AutoTokenizer.from_pretrained("xlm-roberta-base")

samples = {
    "English": "Artificial intelligence is changing the world.",
    "Telugu": "కృత్రిమ మేధస్సు ప్రపంచాన్ని మారుస్తోంది.",
    "Hindi": "कृत्रిమ बुद्धिमत्ता दुनिया को बदल रही है।"
}

for language, text in samples.items():
    print("\n" + "=" * 60)
    print("LANGUAGE:", language)
    print("INPUT TEXT:", text)

    for name, tokenizer in [
        ("BPE - GPT-2", bpe),
        ("WordPiece - Multilingual BERT", wordpiece),
        ("SentencePiece - XLM-R", sentencepiece)
    ]:
        tokens = tokenizer.tokenize(text)
        ids = tokenizer.encode(text, add_special_tokens=False)

        print("\n", name)
        print("Tokens:", tokens)
        print("Token IDs:", ids)
        print("Token Count:", len(tokens))