import faiss
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from pprint import pprint
import tensorflow_hub as hub
import re


class FAISSemanticSimilarityExample:
    def __init__(self):
        newsgroups = fetch_20newsgroups(subset="all")
        self.embed = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
        self.documents = newsgroups.data

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess the input text by removing email headers, email addresses,
        punctuations, numbers, and converting to lowercase.
        """
        # Remove email headers
        text = re.sub(r"^From:.*\n?", "", text, flags=re.MULTILINE)
        # Remove email addresses
        text = re.sub(r"\S*@\S*\s?", "", text)
        # Remove punctuations and numbers
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        # Convert to lowercase
        text = text.lower()
        # Remove excess whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def embed_text(self, text):
        return self.embed(text).numpy()

    def universal_sentence_encoder(self) -> np.ndarray:
        """
        Generate embeddings for the given text using Universal Sentence Encoder.
        """
        processed_documents = [self.preprocess_text(doc) for doc in self.documents]

        # Function to generate embeddings

        # Generate embeddings for each preprocessed document
        return np.vstack([self.embed_text([doc]) for doc in processed_documents])

    def build_faiss_index(self, X_use: np.ndarray):
        dimension = X_use.shape[1]
        index = faiss.IndexFlatL2(dimension)  # Creating a FAISS index
        index.add(X_use)  # Adding the document vectors to the index
        return index

    def search(self, query_text, k=5):
        # Preprocess the query text
        preprocessed_query = self.preprocess_text(query_text)
        # Generate the query vector
        query_vector = self.embed_text([preprocessed_query])
        # Perform the search
        X_use = self.universal_sentence_encoder()
        index = self.build_faiss_index(X_use)
        distances, indices = index.search(query_vector.astype("float32"), k)
        return distances, indices


def main():
    example = FAISSemanticSimilarityExample()
    query = "motorcycle"
    distances, indices = example.search(query)
    print("Distances:", distances)
    print("Indices:", indices)
    print("Most similar documents:")
    for idx in indices[0]:
        pprint(example.documents[idx])


if __name__ == "__main__":
    main()
