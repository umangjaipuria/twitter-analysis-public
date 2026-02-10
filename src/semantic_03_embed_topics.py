#!/usr/bin/env python3
"""
Embed Normalized Topics

Generates embeddings for all normalized topics.

Run: uv run python src/semantic_03_embed_topics.py
"""

import json
import numpy as np
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = Path("output/semantic")


def load_topics():
    """Load normalized topics."""
    data = json.loads((OUTPUT_DIR / "topics_normalized.json").read_text())
    topic_counts = data["topic_counts"]
    # Return as list sorted by frequency
    return list(topic_counts.keys())


def embed_topics(topics, model="text-embedding-3-large"):
    """Embed topic strings using OpenAI."""
    client = OpenAI()

    print(f"Embedding {len(topics)} topics using {model}...")

    embeddings = []
    batch_size = 2000  # API limit

    for i in range(0, len(topics), batch_size):
        batch = topics[i:i + batch_size]
        response = client.embeddings.create(
            model=model,
            input=batch
        )
        for item in response.data:
            embeddings.append(item.embedding)
        print(f"  Embedded {min(i + batch_size, len(topics))}/{len(topics)}")

    return np.array(embeddings)


def main():
    print("=" * 60)
    print("Embedding Normalized Topics")
    print("=" * 60)

    # Load topics
    topics = load_topics()
    print(f"\nLoaded {len(topics)} topics")

    # Embed
    embeddings = embed_topics(topics)
    print(f"\nEmbeddings shape: {embeddings.shape}")

    # Save
    embeddings_path = OUTPUT_DIR / "topics_normalized_embeddings.npy"
    topics_path = OUTPUT_DIR / "topics_normalized_list.json"

    np.save(embeddings_path, embeddings)
    topics_path.write_text(json.dumps(topics, indent=2))

    print(f"\nSaved:")
    print(f"  Embeddings: {embeddings_path}")
    print(f"  Topic list: {topics_path}")


if __name__ == "__main__":
    main()
