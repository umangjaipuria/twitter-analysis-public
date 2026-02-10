#!/usr/bin/env python3
"""
Twitter Archive Data Preparation Script

Parses archive files, checks URL liveness, and fetches content via Jina Reader.

Run: uv run python src/prep_data.py
"""

import json
import re
import time
import os
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse
from collections import defaultdict

import httpx
from dotenv import load_dotenv

load_dotenv()

# Paths
DATA_DIR = Path("twitter-archive-data/data")
PREP_DIR = Path("output/prep")
PREP_DIR.mkdir(exist_ok=True)

# Rate limiting
LIVENESS_DELAY = 0.2  # 200ms between HEAD requests
JINA_DELAY = 1.2  # 50 RPM = 1.2s between requests (with buffer)
JINA_TIMEOUT = 20

# API keys
JINA_API_KEY = os.getenv("JINA_API_KEY")


def parse_js_file(filepath: Path) -> list:
    """Parse Twitter archive JS file to JSON."""
    content = filepath.read_text(encoding="utf-8")
    # Remove window.YTD.*.part0 = prefix
    json_str = re.sub(r"^window\.YTD\.\w+\.part0\s*=\s*", "", content)
    return json.loads(json_str)


def parse_twitter_date(date_str: str) -> dict:
    """Parse Twitter's date format to ISO 8601 with extracted fields."""
    # Format: "Thu Jan 15 01:42:48 +0000 2026"
    dt = datetime.strptime(date_str, "%a %b %d %H:%M:%S %z %Y")
    return {
        "created_at": dt.isoformat(),
        "year": dt.year,
        "month": dt.month,
        "day": dt.day,
        "hour": dt.hour,
        "day_of_week": dt.strftime("%A"),
    }


def extract_quoted_info(url: str) -> dict | None:
    """Extract username and tweet ID from Twitter/X quote tweet URLs."""
    parsed = urlparse(url)
    if parsed.netloc not in ("twitter.com", "x.com", "www.twitter.com", "www.x.com"):
        return None

    # Match /username/status/id pattern
    match = re.match(r"/([^/]+)/status/(\d+)", parsed.path)
    if match:
        return {
            "quoted_username": match.group(1),
            "quoted_tweet_id": match.group(2),
        }
    return None


def process_tweets(raw_tweets: list) -> list:
    """Process raw tweets: clean timestamps, extract URLs and mentions."""
    processed = []

    for item in raw_tweets:
        tweet = item.get("tweet", item)

        # Parse timestamp
        time_info = parse_twitter_date(tweet["created_at"])

        # Extract mentions
        mentions = []
        if "entities" in tweet and "user_mentions" in tweet["entities"]:
            mentions = [m["screen_name"] for m in tweet["entities"]["user_mentions"]]

        # Extract hashtags
        hashtags = []
        if "entities" in tweet and "hashtags" in tweet["entities"]:
            hashtags = [h["text"] for h in tweet["entities"]["hashtags"]]

        # Extract URLs
        urls = []
        quoted_username = None
        quoted_tweet_id = None

        if "entities" in tweet:
            for url_obj in tweet["entities"].get("urls", []):
                expanded = url_obj.get("expanded_url", url_obj.get("url", ""))
                if expanded:
                    urls.append(expanded)
                    # Check for quote tweet
                    quoted = extract_quoted_info(expanded)
                    if quoted:
                        quoted_username = quoted["quoted_username"]
                        quoted_tweet_id = quoted["quoted_tweet_id"]

            # Also check media URLs
            for media_obj in tweet["entities"].get("media", []):
                expanded = media_obj.get("expanded_url", "")
                if expanded:
                    urls.append(expanded)

        processed_tweet = {
            "id": tweet["id"],
            "full_text": tweet.get("full_text", tweet.get("text", "")),
            **time_info,
            "favorite_count": int(tweet.get("favorite_count", 0)),
            "retweet_count": int(tweet.get("retweet_count", 0)),
            "is_reply": tweet.get("in_reply_to_status_id") is not None,
            "in_reply_to_screen_name": tweet.get("in_reply_to_screen_name"),
            "mentions": mentions,
            "hashtags": hashtags,
            "urls": urls,
        }

        if quoted_username:
            processed_tweet["quoted_username"] = quoted_username
            processed_tweet["quoted_tweet_id"] = quoted_tweet_id

        processed.append(processed_tweet)

    return processed


def step1_parse_files():
    """Step 1: Parse all archive files."""
    print("\n=== Step 1: Parse Archive Files ===")

    files_to_parse = [
        ("tweets.js", "tweets.json", process_tweets),
        ("like.js", "likes.json", lambda x: [item.get("like", item) for item in x]),
        ("following.js", "following.json", lambda x: [item.get("following", item) for item in x]),
        ("follower.js", "followers.json", lambda x: [item.get("follower", item) for item in x]),
    ]

    for src_name, dst_name, processor in files_to_parse:
        src_path = DATA_DIR / src_name
        dst_path = PREP_DIR / dst_name

        if dst_path.exists():
            print(f"  {dst_name} already exists, skipping")
            continue

        if not src_path.exists():
            print(f"  {src_name} not found, skipping")
            continue

        print(f"  Parsing {src_name}...")
        raw_data = parse_js_file(src_path)
        processed = processor(raw_data)

        dst_path.write_text(json.dumps(processed, indent=2), encoding="utf-8")
        print(f"  Wrote {len(processed)} items to {dst_name}")

    return True


def step2_extract_urls():
    """Step 2: Extract unique external URLs from tweets."""
    print("\n=== Step 2: Extract URLs ===")

    tweets_path = PREP_DIR / "tweets.json"
    if not tweets_path.exists():
        print("  ERROR: tweets.json not found. Run step 1 first.")
        return []

    tweets = json.loads(tweets_path.read_text())

    # Collect all external URLs (not Twitter/X)
    external_urls = set()
    twitter_urls = 0

    for tweet in tweets:
        for url in tweet.get("urls", []):
            parsed = urlparse(url)
            if parsed.netloc in ("twitter.com", "x.com", "www.twitter.com", "www.x.com", "t.co"):
                twitter_urls += 1
            else:
                external_urls.add(url)

    print(f"  Found {len(external_urls)} unique external URLs")
    print(f"  Found {twitter_urls} Twitter/X URLs (handled in social analysis)")

    return list(external_urls)


def load_checkpoint(filepath: Path) -> dict:
    """Load JSONL checkpoint file into dict keyed by original_url."""
    results = {}
    if filepath.exists():
        for line in filepath.read_text().strip().split("\n"):
            if line:
                item = json.loads(line)
                results[item["original_url"]] = item
    return results


def step3_url_liveness(urls: list):
    """Step 3: Check URL liveness with HEAD requests."""
    print("\n=== Step 3: URL Liveness Check ===")

    checkpoint_path = PREP_DIR / "urls_liveness.jsonl"
    existing = load_checkpoint(checkpoint_path)

    # Filter out already-checked URLs
    urls_to_check = [u for u in urls if u not in existing]

    if not urls_to_check:
        print(f"  All {len(existing)} URLs already checked")
        return existing

    print(f"  {len(existing)} already checked, {len(urls_to_check)} remaining")

    with open(checkpoint_path, "a", encoding="utf-8") as f:
        with httpx.Client(timeout=10, follow_redirects=True) as client:
            for i, url in enumerate(urls_to_check):
                try:
                    resp = client.head(url)
                    result = {
                        "original_url": url,
                        "final_url": str(resp.url),
                        "final_domain": urlparse(str(resp.url)).netloc,
                        "status_code": resp.status_code,
                        "is_alive": resp.status_code < 400,
                    }
                except Exception as e:
                    result = {
                        "original_url": url,
                        "final_url": None,
                        "final_domain": None,
                        "status_code": None,
                        "is_alive": False,
                        "error": str(e)[:100],
                    }

                f.write(json.dumps(result) + "\n")
                f.flush()
                existing[url] = result

                if (i + 1) % 100 == 0:
                    alive = sum(1 for r in existing.values() if r.get("is_alive"))
                    print(f"  Checked {i + 1}/{len(urls_to_check)} ({alive} alive so far)")

                time.sleep(LIVENESS_DELAY)

    alive_count = sum(1 for r in existing.values() if r.get("is_alive"))
    print(f"  Complete: {alive_count}/{len(existing)} URLs alive")

    return existing


def step4_fetch_content(liveness_results: dict):
    """Step 4: Fetch content for alive URLs using Jina Reader."""
    print("\n=== Step 4: Fetch Content (Jina Reader) ===")

    if not JINA_API_KEY:
        print("  WARNING: No JINA_API_KEY found. Skipping content fetch.")
        print("  Add your key to .env and re-run to fetch content.")
        return {}

    checkpoint_path = PREP_DIR / "urls_content.jsonl"
    existing = load_checkpoint(checkpoint_path)

    # Get alive URLs that haven't been fetched
    alive_urls = [
        url for url, data in liveness_results.items()
        if data.get("is_alive") and url not in existing
    ]

    if not alive_urls:
        print(f"  All {len(existing)} alive URLs already fetched")
        return existing

    print(f"  {len(existing)} already fetched, {len(alive_urls)} remaining")

    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "X-Timeout": str(JINA_TIMEOUT),
        "X-Respond-With": "markdown",
    }

    with open(checkpoint_path, "a", encoding="utf-8") as f:
        with httpx.Client(timeout=JINA_TIMEOUT + 5) as client:
            for i, url in enumerate(alive_urls):
                jina_url = f"https://r.jina.ai/{url}"

                try:
                    resp = client.get(jina_url, headers=headers)

                    if resp.status_code == 200:
                        content = resp.text
                        # Extract title (first # heading or first line)
                        title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
                        title = title_match.group(1) if title_match else content.split("\n")[0][:100]

                        result = {
                            "original_url": url,
                            "title": title[:200],
                            "content_snippet": content[:500],
                            "fetch_success": True,
                        }
                    else:
                        result = {
                            "original_url": url,
                            "fetch_success": False,
                            "error": f"HTTP {resp.status_code}",
                        }
                except Exception as e:
                    result = {
                        "original_url": url,
                        "fetch_success": False,
                        "error": str(e)[:100],
                    }

                f.write(json.dumps(result) + "\n")
                f.flush()
                existing[url] = result

                if (i + 1) % 50 == 0:
                    success = sum(1 for r in existing.values() if r.get("fetch_success"))
                    print(f"  Fetched {i + 1}/{len(alive_urls)} ({success} successful)")

                time.sleep(JINA_DELAY)

    success_count = sum(1 for r in existing.values() if r.get("fetch_success"))
    print(f"  Complete: {success_count}/{len(existing)} fetches successful")

    return existing


def consolidate_urls(liveness_results: dict, content_results: dict):
    """Combine liveness and content results into final urls.json."""
    print("\n=== Consolidating URL Data ===")

    final_urls = []
    for url, liveness in liveness_results.items():
        combined = {**liveness}
        if url in content_results:
            content = content_results[url]
            combined["title"] = content.get("title")
            combined["content_snippet"] = content.get("content_snippet")
        final_urls.append(combined)

    output_path = PREP_DIR / "urls.json"
    output_path.write_text(json.dumps(final_urls, indent=2), encoding="utf-8")
    print(f"  Wrote {len(final_urls)} URLs to urls.json")


def main():
    print("=" * 50)
    print("Twitter Archive Data Preparation")
    print("=" * 50)

    # Step 1: Parse files
    step1_parse_files()

    # Step 2: Extract URLs
    urls = step2_extract_urls()

    # Step 3: URL liveness check
    liveness_results = step3_url_liveness(urls)

    # Step 4: Fetch content
    content_results = step4_fetch_content(liveness_results)

    # Consolidate URL data
    if liveness_results:
        consolidate_urls(liveness_results, content_results)

    print("\n=== Preparation Complete ===")
    print("Output files in output/prep/:")
    for f in sorted(PREP_DIR.iterdir()):
        size = f.stat().st_size
        if size > 1024 * 1024:
            size_str = f"{size / 1024 / 1024:.1f} MB"
        elif size > 1024:
            size_str = f"{size / 1024:.1f} KB"
        else:
            size_str = f"{size} B"
        print(f"  {f.name}: {size_str}")


if __name__ == "__main__":
    main()
