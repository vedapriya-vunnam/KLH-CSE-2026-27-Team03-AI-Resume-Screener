from sentence_transformers import SentenceTransformer


# Load the embedding model
MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(texts):

    # Convert text into numerical vectors
    embeddings = model.encode(texts)

    return embeddings


# Main program
if __name__ == "__main__":

    sample_texts = [
        "Python programming and machine learning",
        "Java development and data structures",
        "Python backend development using FastAPI"
    ]

    embeddings = generate_embeddings(sample_texts)

    print("\nEMBEDDINGS GENERATED")
    print("--------------------")

    print("Number of sentences:", len(embeddings))
    print("Vector dimensions:", embeddings.shape)

    for index, embedding in enumerate(embeddings):

        print(f"\nSentence {index + 1}:")
        print("First 5 values:", embedding[:5])