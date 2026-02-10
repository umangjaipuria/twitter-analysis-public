#!/usr/bin/env python3
"""
Normalize Topics

Collapses duplicate-ish topics:
1. Case normalization (lowercase)
2. Singular/plural (prefer plural for count nouns)
3. Formatting variants (e-commerce = ecommerce)
4. Common abbreviations (UX = User Experience)

Run: uv run python src/semantic_02_normalize_topics.py
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

OUTPUT_DIR = Path("output/semantic")


def load_data():
    data = json.loads((OUTPUT_DIR / "topic_labeling_results.json").read_text())
    return data["tweet_topics"]


# Manual mappings for abbreviations and known synonyms
MANUAL_MAPPINGS = {
    # Abbreviations
    "ai": "AI",
    "ml": "Machine Learning",
    "llm": "LLMs",
    "llms": "LLMs",
    "pm": "Product Management",
    "ux": "UX",
    "user experience": "UX",
    "ui": "UI",
    "user interface": "UI",
    "sf": "San Francisco",
    "vc": "Venture Capital",
    "saas": "SaaS",
    "software as a service": "SaaS",
    "api": "APIs",
    "apis": "APIs",
    "nft": "NFTs",
    "nfts": "NFTs",
    "ceo": "CEO",
    "cto": "CTO",
    "cfo": "CFO",
    "tv": "TV",
    "pr": "PR",
    "hr": "HR",
    "us": "US",
    "uk": "UK",
    "eu": "EU",

    # Platform names (preserve casing)
    "twitter": "Twitter",
    "facebook": "Facebook",
    "instagram": "Instagram",
    "linkedin": "LinkedIn",
    "tiktok": "TikTok",
    "youtube": "YouTube",
    "netflix": "Netflix",
    "spotify": "Spotify",
    "amazon": "Amazon",
    "google": "Google",
    "apple": "Apple",
    "microsoft": "Microsoft",
    "openai": "OpenAI",
    "chatgpt": "ChatGPT",
    "gmail": "Gmail",
    "iphone": "iPhone",
    "ipad": "iPad",
    "ios": "iOS",
    "android": "Android",
    "whatsapp": "WhatsApp",
    "uber": "Uber",
    "airbnb": "Airbnb",
    "slack": "Slack",
    "figma": "Figma",

    # Formatting standardization
    "e-commerce": "E-commerce",
    "ecommerce": "E-commerce",
    "e commerce": "E-commerce",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "ai/ml": "AI/ML",
    "ai/llms": "AI/LLMs",
    "sf/bay area": "SF/Bay Area",
    "san francisco": "San Francisco",

    # Common conflations
    "social media": "Social Media",
    "product management": "Product Management",
    "product design": "Product Design",
    "venture capital": "Venture Capital",
    "machine learning": "Machine Learning",
    "artificial intelligence": "AI",
    "remote work": "Remote Work",
    "climate change": "Climate Change",
    "user research": "User Research",
    "data science": "Data Science",
    "web development": "Web Development",
    "mobile apps": "Mobile Apps",
    "mobile app": "Mobile Apps",
}

# Plural preferences (if both exist, use this form)
PLURAL_FORMS = {
    "startup": "Startups",
    "movie": "Movies",
    "book": "Books",
    "podcast": "Podcasts",
    "newsletter": "Newsletters",
    "restaurant": "Restaurants",
    "quote": "Quotes",
    "meme": "Memes",
    "blog": "Blogs",
    "article": "Articles",
    "video": "Videos",
    "photo": "Photos",
    "app": "Apps",
    "game": "Games",
    "show": "Shows",
    "tv show": "TV Shows",
    "career": "Careers",
    "conference": "Conferences",
}


def normalize_topic(topic):
    """Normalize a single topic."""
    original = topic
    lower = topic.lower().strip()

    # Check manual mappings first
    if lower in MANUAL_MAPPINGS:
        return MANUAL_MAPPINGS[lower]

    # Check plural preferences
    if lower in PLURAL_FORMS:
        return PLURAL_FORMS[lower]
    if lower.endswith('s') and lower[:-1] in PLURAL_FORMS:
        return PLURAL_FORMS[lower[:-1]]

    # Title case for multi-word topics, preserve original for single words
    words = topic.split()
    if len(words) > 1:
        # Title case but preserve acronyms
        result = []
        for word in words:
            if word.isupper() and len(word) <= 4:
                result.append(word)  # Keep acronyms
            else:
                result.append(word.capitalize())
        return " ".join(result)

    # Single word - capitalize first letter
    return topic.capitalize()


def normalize_all_topics(tweet_topics):
    """Normalize all topics and return new mapping."""
    normalized_tweet_topics = {}
    all_normalized = []

    for tweet_id, topics in tweet_topics.items():
        new_topics = []
        for topic in topics:
            norm = normalize_topic(topic)
            new_topics.append(norm)
            all_normalized.append(norm)
        # Remove duplicates within a tweet (after normalization)
        normalized_tweet_topics[tweet_id] = list(dict.fromkeys(new_topics))

    return normalized_tweet_topics, Counter(all_normalized)


def print_stats(original_counts, normalized_counts):
    """Print before/after stats."""
    print("=" * 60)
    print("NORMALIZATION RESULTS")
    print("=" * 60)

    print(f"\nBefore: {len(original_counts):,} unique topics")
    print(f"After:  {len(normalized_counts):,} unique topics")
    print(f"Reduction: {len(original_counts) - len(normalized_counts):,} ({(len(original_counts) - len(normalized_counts))/len(original_counts)*100:.1f}%)")

    print("\n" + "=" * 60)
    print("TOP 40 NORMALIZED TOPICS")
    print("=" * 60)
    for topic, count in normalized_counts.most_common(40):
        print(f"  {count:4d}  {topic}")

    # Distribution
    freq_dist = Counter(normalized_counts.values())
    print("\n" + "=" * 60)
    print("DISTRIBUTION")
    print("=" * 60)
    print(f"Topics with 1 tweet:     {freq_dist[1]:,} ({freq_dist[1]/len(normalized_counts)*100:.1f}%)")
    print(f"Topics with 2 tweets:    {freq_dist[2]:,}")
    print(f"Topics with 3-5 tweets:  {sum(freq_dist[i] for i in range(3,6)):,}")
    print(f"Topics with 6-10 tweets: {sum(freq_dist[i] for i in range(6,11)):,}")
    print(f"Topics with 11-50 tweets: {sum(freq_dist[i] for i in range(11,51)):,}")
    print(f"Topics with 50+ tweets:  {sum(v for k,v in freq_dist.items() if k > 50):,}")


def main():
    print("Loading topics...")
    tweet_topics = load_data()

    # Get original counts
    original_all = []
    for topics in tweet_topics.values():
        original_all.extend(topics)
    original_counts = Counter(original_all)

    # Normalize
    print("Normalizing...")
    normalized_tweet_topics, normalized_counts = normalize_all_topics(tweet_topics)

    # Print stats
    print_stats(original_counts, normalized_counts)

    # Save
    output = {
        "tweet_topics": normalized_tweet_topics,
        "topic_counts": dict(normalized_counts.most_common()),
    }

    output_path = OUTPUT_DIR / "topics_normalized.json"
    output_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
