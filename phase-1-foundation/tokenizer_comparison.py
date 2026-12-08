
from transformers import AutoTokenizer

# Sample resume text in three languages
resume_texts = {
    "English": "I know Python, Java, SQL and Machine Learning.",
    "Telugu": "నాకు Python మరియు Java ప్రోగ్రామింగ్ తెలుసు.",
    "Hindi": "मुझे Python और Java प्रोग्रामिंग आती है।"
}

# Load three different tokenizers
print("Loading tokenizers...")

gpt2_tokenizer = AutoTokenizer.from_pretrained("gpt2")

bert_tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-multilingual-cased"
)

xlmr_tokenizer = AutoTokenizer.from_pretrained(
    "xlm-roberta-base"
)

print("All tokenizers loaded successfully!")

# Compare tokenizers for each language
for language, text in resume_texts.items():

    print("\n" + "=" * 60)
    print("LANGUAGE:", language)
    print("ORIGINAL TEXT:", text)

    # GPT-2 uses BPE
    gpt2_tokens = gpt2_tokenizer.tokenize(text)

    # Multilingual BERT uses WordPiece
    bert_tokens = bert_tokenizer.tokenize(text)

    # XLM-R uses SentencePiece
    xlmr_tokens = xlmr_tokenizer.tokenize(text)

    print("\nGPT-2 (BPE)")
    print("Tokens:", gpt2_tokens)
    print("Token Count:", len(gpt2_tokens))

    print("\nMultilingual BERT (WordPiece)")
    print("Tokens:", bert_tokens)
    print("Token Count:", len(bert_tokens))

    print("\nXLM-R (SentencePiece)")
    print("Tokens:", xlmr_tokens)
    print("Token Count:", len(xlmr_tokens))

print("\n" + "=" * 60)
print("TOKENIZER COMPARISON COMPLETED!")