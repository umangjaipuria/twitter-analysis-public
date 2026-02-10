#!/usr/bin/env python3
"""
LLM-Based Topic Labeling

Two-step approach:
1. Label each tweet with free-form topics (batch API)
2. Consolidate unique topics into 15-25 categories (single LLM call)

Run: uv run python src/semantic_01_label_tweets.py
"""

import json
import time
import os
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Config
PREP_DIR = Path("output/prep")
OUTPUT_DIR = Path("output/semantic")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Pricing (per 1M tokens) - GPT-5 Mini as of Jan 2026
INPUT_PRICE_PER_M = 0.15
OUTPUT_PRICE_PER_M = 0.60

MODEL = "gpt-5-mini"
TWEETS_PER_REQUEST = 10  # Group tweets to reduce API overhead


def load_original_tweets():
    """Load only original tweets (no replies, quotes, RTs)."""
    tweets = json.loads((PREP_DIR / "tweets.json").read_text())

    original = []
    for t in tweets:
        year = t.get("year", 0)
        if year < 2008 or year > 2025:
            continue

        # Skip replies
        if t.get("is_reply"):
            continue

        # Skip quote tweets
        if t.get("quoted_username"):
            continue

        # Skip retweets
        text = t.get("full_text", "")
        if text.startswith("RT @"):
            continue

        original.append(t)

    return original


def create_labeling_requests(tweets):
    """Create batch requests to label tweets with topics."""
    requests = []

    # Group tweets into batches
    for i in range(0, len(tweets), TWEETS_PER_REQUEST):
        batch = tweets[i:i + TWEETS_PER_REQUEST]

        # Format tweets for the prompt
        tweet_list = []
        for j, t in enumerate(batch):
            tweet_list.append(f"{j+1}. [{t['year']}] {t['full_text']}")

        tweets_text = "\n\n".join(tweet_list)
        tweet_ids = [t["id"] for t in batch]

        requests.append({
            "custom_id": f"batch-{i//TWEETS_PER_REQUEST}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": """You are labeling tweets with topic tags. For each tweet, identify 1-5 relevant topics.

Rules:
- Use short, specific topic labels (1-3 words)
- Be concrete: "AI/LLMs" not "Technology", "Tennis" not "Sports"
- Include both subject matter and domain when relevant
- Don't force topics - some tweets may only have 1 clear topic
- Common topics: AI, Startups, Product Management, Fintech, India, SF/Bay Area, Movies/TV, Books, Music, Travel, Food, Fitness, Politics, etc."""
                    },
                    {
                        "role": "user",
                        "content": f"""Label each tweet with 1-5 topic tags.

TWEETS:
{tweets_text}

Respond in JSON format:
{{
  "labels": [
    {{"index": 1, "topics": ["topic1", "topic2"]}},
    {{"index": 2, "topics": ["topic1"]}},
    ...
  ]
}}"""
                    }
                ],
                "response_format": {"type": "json_object"},
            },
            "_tweet_ids": tweet_ids,  # Store for later mapping
        })

    return requests


def submit_batch(requests, batch_name):
    """Submit batch job to OpenAI."""
    client = OpenAI()

    # Write requests to JSONL file (exclude our metadata)
    batch_input_path = OUTPUT_DIR / f"{batch_name}_input.jsonl"
    with open(batch_input_path, "w") as f:
        for req in requests:
            # Remove our custom fields before submitting
            req_copy = {k: v for k, v in req.items() if not k.startswith("_")}
            f.write(json.dumps(req_copy) + "\n")

    print(f"Created batch input: {batch_input_path}")
    print(f"  {len(requests)} requests")

    # Upload file
    with open(batch_input_path, "rb") as f:
        batch_file = client.files.create(file=f, purpose="batch")

    print(f"Uploaded file: {batch_file.id}")

    # Create batch
    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )

    print(f"Submitted batch: {batch.id}")
    print(f"Status: {batch.status}")

    # Save batch ID for recovery
    (OUTPUT_DIR / f"{batch_name}_batch_id.txt").write_text(batch.id)

    return batch.id


def poll_batch(batch_id, poll_interval=30):
    """Poll for batch completion."""
    client = OpenAI()

    print(f"\nPolling for completion (every {poll_interval}s)...")

    while True:
        batch = client.batches.retrieve(batch_id)
        now = datetime.now().strftime("%H:%M:%S")

        if batch.status == "completed":
            print(f"[{now}] Completed!")
            return batch
        elif batch.status in ("failed", "cancelled", "expired"):
            print(f"[{now}] Failed: {batch.status}")
            if batch.errors:
                print(f"Errors: {batch.errors}")
            return None
        else:
            progress = ""
            if batch.request_counts:
                c = batch.request_counts.completed
                t = batch.request_counts.total
                progress = f" ({c}/{t})"
            print(f"[{now}] Status: {batch.status}{progress}")
            time.sleep(poll_interval)


def download_batch_results(batch):
    """Download and parse batch results."""
    client = OpenAI()

    results = {}

    if batch.error_file_id:
        print(f"  Batch has errors. Downloading error file...")
        error_file = client.files.content(batch.error_file_id)
        print(f"  Errors:\n{error_file.text[:2000]}")

    if not batch.output_file_id:
        print("  ERROR: No output file available.")
        return results, {}

    result_file = client.files.content(batch.output_file_id)
    results_text = result_file.text

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    for line in results_text.strip().split("\n"):
        if not line:
            continue
        item = json.loads(line)
        custom_id = item["custom_id"]

        if item["response"]["status_code"] == 200:
            content = item["response"]["body"]["choices"][0]["message"]["content"]
            try:
                results[custom_id] = json.loads(content)
            except json.JSONDecodeError:
                results[custom_id] = {"raw": content}

            usage = item["response"]["body"].get("usage", {})
            total_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            total_usage["completion_tokens"] += usage.get("completion_tokens", 0)
        else:
            results[custom_id] = {"error": item["response"]}

    return results, total_usage


def parse_labeling_results(results, requests):
    """Parse labeling results and map back to tweet IDs."""
    tweet_topics = {}  # tweet_id -> list of topics

    # Build request lookup
    request_lookup = {req["custom_id"]: req["_tweet_ids"] for req in requests}

    for custom_id, result in results.items():
        if "error" in result or "labels" not in result:
            continue

        tweet_ids = request_lookup.get(custom_id, [])
        labels = result.get("labels", [])

        for label in labels:
            idx = label.get("index", 0) - 1  # 1-indexed to 0-indexed
            topics = label.get("topics", [])

            if 0 <= idx < len(tweet_ids):
                tweet_id = tweet_ids[idx]
                tweet_topics[tweet_id] = topics

    return tweet_topics


def consolidate_topics(all_topics):
    """Use LLM to consolidate topics into 15-25 categories using ID mapping."""
    client = OpenAI()

    # Count topic frequencies
    topic_counts = Counter(all_topics)

    # Sort by frequency and assign IDs
    sorted_topics = sorted(topic_counts.items(), key=lambda x: -x[1])
    id_to_topic = {i: topic for i, (topic, count) in enumerate(sorted_topics)}
    topic_to_id = {topic: i for i, topic in id_to_topic.items()}

    # Format for prompt: "ID. topic (count)"
    topics_text = "\n".join([
        f"{i}. {topic} ({count})"
        for i, (topic, count) in enumerate(sorted_topics)
    ])

    print(f"\nConsolidating {len(topic_counts)} unique topics...")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """You are a taxonomy builder. Your job is to categorize topic labels.

IMPORTANT: Do NOT ask clarifying questions. Do NOT explain what you're about to do. Just output the JSON mapping directly. The user wants exactly 20 categories with all topic IDs assigned."""
            },
            {
                "role": "user",
                "content": f"""Categorize these {len(topic_counts)} topics into exactly 20 categories.

{topics_text}

Output ONLY valid JSON with this structure (no explanation, no questions):
{{
  "categories": [
    {{"name": "Category Name", "description": "Brief description", "topic_ids": [0, 5, 23, ...]}},
    ...
  ]
}}

Every topic ID (0 to {len(topic_counts)-1}) must appear in exactly one category's topic_ids array."""
            }
        ],
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    result = json.loads(content)

    # Convert IDs back to topic names
    for cat in result.get("categories", []):
        topic_ids = cat.get("topic_ids", [])
        cat["topics"] = [id_to_topic.get(tid, f"unknown-{tid}") for tid in topic_ids]

    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
    }

    return result, usage, topic_to_id


def build_topic_mapping(categories):
    """Build a mapping from topic -> category."""
    topic_to_category = {}

    for cat in categories.get("categories", []):
        cat_name = cat["name"]
        for topic in cat.get("topics", []):
            topic_to_category[topic.lower()] = cat_name

    return topic_to_category


def calculate_costs(usage):
    """Calculate costs from token usage."""
    input_cost = (usage["prompt_tokens"] / 1_000_000) * INPUT_PRICE_PER_M
    output_cost = (usage["completion_tokens"] / 1_000_000) * OUTPUT_PRICE_PER_M
    return {
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"],
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def main():
    print("=" * 60)
    print("LLM-Based Topic Labeling")
    print(f"Model: {MODEL}")
    print("=" * 60)

    # Check for existing labeling batch
    labeling_batch_path = OUTPUT_DIR / "topic_labeling_batch_id.txt"
    labeling_results_path = OUTPUT_DIR / "topic_labeling_results.json"

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    if labeling_results_path.exists():
        print(f"\nFound existing labeling results: {labeling_results_path}")
        saved = json.loads(labeling_results_path.read_text())
        tweet_topics = saved["tweet_topics"]
        total_usage = saved.get("usage", total_usage)
        print(f"  {len(tweet_topics)} tweets labeled")
    else:
        # Load tweets
        print("\nLoading original tweets...")
        tweets = load_original_tweets()
        print(f"  {len(tweets)} original tweets")

        if labeling_batch_path.exists():
            batch_id = labeling_batch_path.read_text().strip()
            print(f"\nFound existing batch: {batch_id}")
            print("Resuming...")

            # Need to recreate requests to get tweet IDs
            requests = create_labeling_requests(tweets)
        else:
            # Create and submit batch
            print("\nCreating labeling requests...")
            requests = create_labeling_requests(tweets)
            print(f"  {len(requests)} batch requests ({TWEETS_PER_REQUEST} tweets each)")

            print("\nSubmitting batch...")
            batch_id = submit_batch(requests, "topic_labeling")

        # Poll for completion
        batch = poll_batch(batch_id)

        if batch is None:
            print("Batch failed!")
            return

        # Download results
        print("\nDownloading results...")
        results, batch_usage = download_batch_results(batch)
        total_usage["prompt_tokens"] += batch_usage.get("prompt_tokens", 0)
        total_usage["completion_tokens"] += batch_usage.get("completion_tokens", 0)

        # Parse results
        print("\nParsing labeling results...")
        tweet_topics = parse_labeling_results(results, requests)
        print(f"  {len(tweet_topics)} tweets labeled")

        # Save intermediate results
        labeling_results_path.write_text(json.dumps({
            "tweet_topics": tweet_topics,
            "usage": total_usage,
        }, indent=2))
        print(f"Saved: {labeling_results_path}")

        # Clean up batch ID
        labeling_batch_path.unlink(missing_ok=True)

    # Collect all topics
    all_topics = []
    for topics in tweet_topics.values():
        all_topics.extend(topics)

    unique_topics = set(all_topics)
    print(f"\n{len(all_topics)} total topic assignments")
    print(f"{len(unique_topics)} unique topics")

    # Show top topics
    topic_counts = Counter(all_topics)
    print("\nTop 20 topics:")
    for topic, count in topic_counts.most_common(20):
        print(f"  {topic}: {count}")

    # Consolidate topics into categories
    categories, consolidation_usage, _ = consolidate_topics(all_topics)
    total_usage["prompt_tokens"] += consolidation_usage["prompt_tokens"]
    total_usage["completion_tokens"] += consolidation_usage["completion_tokens"]

    print(f"\nCreated {len(categories.get('categories', []))} categories:")
    for cat in categories.get("categories", []):
        print(f"  - {cat['name']}: {len(cat.get('topics', []))} topics")

    # Build topic -> category mapping
    topic_to_category = build_topic_mapping(categories)

    # Map tweets to categories
    tweet_categories = {}
    for tweet_id, topics in tweet_topics.items():
        cats = set()
        for topic in topics:
            cat = topic_to_category.get(topic.lower())
            if cat:
                cats.add(cat)
        tweet_categories[tweet_id] = list(cats)

    # Count tweets per category
    category_counts = Counter()
    for cats in tweet_categories.values():
        for cat in cats:
            category_counts[cat] += 1

    print("\nTweets per category:")
    for cat, count in category_counts.most_common():
        pct = count / len(tweet_categories) * 100
        print(f"  {cat}: {count} ({pct:.1f}%)")

    # Calculate costs
    costs = calculate_costs(total_usage)

    print("\n### USAGE & COSTS ###")
    print(f"Input tokens:  {costs['input_tokens']:,}")
    print(f"Output tokens: {costs['output_tokens']:,}")
    print(f"Total cost:    ${costs['total_cost']:.4f}")

    # Save final results
    output = {
        "categories": categories,
        "topic_to_category": topic_to_category,
        "tweet_topics": tweet_topics,
        "tweet_categories": tweet_categories,
        "category_counts": dict(category_counts),
        "unique_topics": list(unique_topics),
        "costs": costs,
    }

    output_path = OUTPUT_DIR / "topic_labeling_final.json"
    output_path.write_text(json.dumps(output, indent=2))
    print(f"\nFinal results saved to: {output_path}")


if __name__ == "__main__":
    main()
