#!/usr/bin/env python3
"""
Social Patterns Analysis of Twitter Archive

Analyzes who you interact with and how patterns evolved over time.

Run: uv run python src/analyze_social.py
"""

import json
from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

# Setup
PREP_DIR = Path("output/prep")
OUTPUT_DIR = Path("output/social")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def load_tweets():
    """Load preprocessed tweets."""
    tweets_path = PREP_DIR / "tweets.json"
    tweets = json.loads(tweets_path.read_text())
    df = pd.DataFrame(tweets)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def load_likes():
    """Load likes data."""
    likes_path = PREP_DIR / "likes.json"
    if likes_path.exists():
        return json.loads(likes_path.read_text())
    return []


def mention_patterns(df):
    """Analyze mention patterns."""
    print("\n=== Mention Patterns ===")

    # Flatten mentions
    all_mentions = []
    for mentions in df["mentions"]:
        if isinstance(mentions, list):
            all_mentions.extend(mentions)

    mention_counts = Counter(all_mentions)
    top_20 = mention_counts.most_common(20)

    print(f"  Total mentions: {len(all_mentions):,}")
    print(f"  Unique accounts mentioned: {len(mention_counts):,}")
    print(f"  Top 5: {', '.join([f'@{m[0]} ({m[1]})' for m in top_20[:5]])}")

    # Concentration
    total = sum(mention_counts.values())
    top_10_total = sum(c for _, c in top_20[:10])
    concentration = top_10_total / total * 100
    print(f"  Top 10 concentration: {concentration:.1f}%")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Top 20 mentions bar chart
    ax = axes[0]
    names = [f"@{m[0]}" for m in top_20]
    counts = [m[1] for m in top_20]
    colors = sns.color_palette("husl", len(top_20))
    bars = ax.barh(names[::-1], counts[::-1], color=colors[::-1])
    ax.set_title("Top 20 Most Mentioned Accounts", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mentions")
    for bar, count in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                str(count), va="center", fontsize=9)

    # Mention distribution (log scale)
    ax = axes[1]
    sorted_counts = sorted(mention_counts.values(), reverse=True)
    ax.plot(range(1, len(sorted_counts) + 1), sorted_counts)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Mention Distribution (Log-Log)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Mentions")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mention_patterns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: mention_patterns.png")

    return {"top_20": top_20, "concentration_top_10": concentration}


def reply_patterns(df):
    """Analyze reply patterns."""
    print("\n=== Reply Patterns ===")

    replies = df[df["is_reply"] == True]
    print(f"  Total replies: {len(replies):,} ({len(replies) / len(df) * 100:.1f}%)")

    # Top reply recipients
    reply_counts = replies["in_reply_to_screen_name"].value_counts()
    top_10 = reply_counts.head(10)

    print(f"  Top 5 reply recipients: {', '.join([f'@{n} ({c})' for n, c in top_10.head(5).items()])}")

    # Self-replies (threads)
    # Note: We don't have the archive owner's username easily, but we can infer from most replied-to self
    self_reply_candidates = reply_counts.head(3).index.tolist()

    # Reply ratio over time
    yearly_reply_ratio = df.groupby("year")["is_reply"].mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Top reply recipients
    ax = axes[0]
    colors = sns.color_palette("husl", len(top_10))
    ax.barh([f"@{n}" for n in top_10.index[::-1]], top_10.values[::-1], color=colors[::-1])
    ax.set_title("Top 10 Reply Recipients", fontsize=12, fontweight="bold")
    ax.set_xlabel("Replies")

    # Reply ratio over time
    ax = axes[1]
    yearly_reply_ratio.plot(kind="line", ax=ax, marker="o", color="crimson")
    ax.set_title("Reply Percentage by Year", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("% Replies")
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "reply_patterns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: reply_patterns.png")

    return {"top_10_reply_recipients": top_10.to_dict()}


def quote_tweet_analysis(df):
    """Analyze quote tweet patterns."""
    print("\n=== Quote Tweet Analysis ===")

    quotes = df[df["quoted_username"].notna()]
    print(f"  Total quote tweets: {len(quotes):,}")

    if len(quotes) == 0:
        print("  No quote tweets found")
        return {}

    # Top quoted accounts
    quote_counts = quotes["quoted_username"].value_counts()
    top_10 = quote_counts.head(10)

    print(f"  Unique accounts quoted: {len(quote_counts):,}")
    print(f"  Top 5 quoted: {', '.join([f'@{n} ({c})' for n, c in top_10.head(5).items()])}")

    # Quotes over time
    yearly_quotes = quotes.groupby("year").size()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Top quoted accounts
    ax = axes[0]
    colors = sns.color_palette("husl", len(top_10))
    ax.barh([f"@{n}" for n in top_10.index[::-1]], top_10.values[::-1], color=colors[::-1])
    ax.set_title("Top 10 Quoted Accounts", fontsize=12, fontweight="bold")
    ax.set_xlabel("Quote Tweets")

    # Quotes over time
    ax = axes[1]
    yearly_quotes.plot(kind="bar", ax=ax, color="teal")
    ax.set_title("Quote Tweets by Year", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Quote Tweets")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "quote_patterns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: quote_patterns.png")

    return {"top_10_quoted": top_10.to_dict()}


def social_circle_evolution(df):
    """Analyze how social circle evolved over time."""
    print("\n=== Social Circle Evolution ===")

    # Get mentions by year
    mentions_by_year = defaultdict(Counter)
    for _, row in df.iterrows():
        year = row["year"]
        if isinstance(row["mentions"], list):
            for m in row["mentions"]:
                mentions_by_year[year][m] += 1

    years = sorted(mentions_by_year.keys())

    # Track top accounts per year
    top_per_year = {}
    for year in years:
        top_per_year[year] = mentions_by_year[year].most_common(10)

    # Find consistent vs transient connections
    all_years_mentions = defaultdict(set)
    for year, counter in mentions_by_year.items():
        for username in counter.keys():
            all_years_mentions[username].add(year)

    # Core: appeared in 50%+ of active years
    active_years = len(years)
    core_threshold = active_years * 0.5
    core_accounts = [u for u, yrs in all_years_mentions.items() if len(yrs) >= core_threshold]

    print(f"  Years tracked: {min(years)} - {max(years)}")
    print(f"  Core accounts (50%+ years): {len(core_accounts)}")

    # Create heatmap of top accounts over time
    # Get top 15 all-time
    all_time_mentions = Counter()
    for counter in mentions_by_year.values():
        all_time_mentions.update(counter)
    top_15 = [u for u, _ in all_time_mentions.most_common(15)]

    # Build matrix
    matrix = []
    for user in top_15:
        row = [mentions_by_year[year].get(user, 0) for year in years]
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(
        matrix,
        ax=ax,
        xticklabels=years,
        yticklabels=[f"@{u}" for u in top_15],
        cmap="YlOrRd",
        cbar_kws={"label": "Mentions"},
    )
    ax.set_title("Top 15 Accounts: Mentions Over Time", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "social_evolution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: social_evolution.png")

    # Find rising/fading accounts (compare first half vs second half)
    mid_year = years[len(years) // 2]
    first_half = Counter()
    second_half = Counter()
    for year, counter in mentions_by_year.items():
        if year < mid_year:
            first_half.update(counter)
        else:
            second_half.update(counter)

    # Rising: much more in second half
    rising = []
    for user in set(first_half.keys()) | set(second_half.keys()):
        f = first_half.get(user, 0)
        s = second_half.get(user, 0)
        if s > f * 2 and s >= 10:
            rising.append((user, f, s))
    rising.sort(key=lambda x: x[2], reverse=True)

    # Fading: much more in first half
    fading = []
    for user in set(first_half.keys()) | set(second_half.keys()):
        f = first_half.get(user, 0)
        s = second_half.get(user, 0)
        if f > s * 2 and f >= 10:
            fading.append((user, f, s))
    fading.sort(key=lambda x: x[1], reverse=True)

    print(f"  Rising accounts (2x+ in second half): {len(rising)}")
    print(f"  Fading accounts (2x+ in first half): {len(fading)}")

    return {
        "core_accounts": core_accounts[:20],
        "rising": [(u, f, s) for u, f, s in rising[:10]],
        "fading": [(u, f, s) for u, f, s in fading[:10]],
    }


def like_analysis(likes):
    """Analyze like patterns (limited - no author info)."""
    print("\n=== Like Analysis ===")

    if not likes:
        print("  No likes data found")
        return {}

    print(f"  Total likes: {len(likes):,}")

    # Parse like timestamps if available
    like_data = []
    for like in likes:
        if "tweetId" in like:
            like_data.append({"tweet_id": like["tweetId"], "text": like.get("fullText", "")})

    print(f"  Likes with text: {sum(1 for l in like_data if l['text']):,}")

    # Word frequency in liked tweets (simple analysis)
    from collections import Counter
    import re

    words = []
    for like in like_data:
        text = like.get("text", "")
        # Simple tokenization
        tokens = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
        words.extend(tokens)

    # Remove common words
    stopwords = {"this", "that", "with", "have", "will", "from", "they", "been",
                 "were", "would", "their", "what", "about", "which", "when",
                 "there", "could", "other", "into", "more", "some", "very",
                 "just", "like", "only", "your", "than", "them", "then"}
    words = [w for w in words if w not in stopwords]

    word_counts = Counter(words)
    top_words = word_counts.most_common(20)
    print(f"  Top liked topics: {', '.join([w for w, _ in top_words[:10]])}")

    return {"total_likes": len(likes), "top_words": top_words}


def mention_network(df, top_n=30):
    """Create co-mention network visualization."""
    print("\n=== Mention Network ===")

    # Count co-mentions
    co_mentions = Counter()
    mention_counts = Counter()

    for mentions in df["mentions"]:
        if isinstance(mentions, list) and len(mentions) >= 2:
            for i, m1 in enumerate(mentions):
                mention_counts[m1] += 1
                for m2 in mentions[i + 1:]:
                    pair = tuple(sorted([m1, m2]))
                    co_mentions[pair] += 1

    # Get top accounts
    top_accounts = set(m for m, _ in mention_counts.most_common(top_n))

    # Build graph
    G = nx.Graph()
    for (m1, m2), weight in co_mentions.items():
        if m1 in top_accounts and m2 in top_accounts and weight >= 3:
            G.add_edge(m1, m2, weight=weight)

    # Add isolated top accounts
    for acc in top_accounts:
        if acc not in G:
            G.add_node(acc)

    if len(G.nodes()) < 3:
        print("  Not enough co-mentions for network visualization")
        return {}

    # Layout and draw
    fig, ax = plt.subplots(figsize=(12, 12))

    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

    # Node sizes by mention count
    node_sizes = [mention_counts.get(n, 1) * 3 for n in G.nodes()]

    # Edge weights
    edges = G.edges()
    weights = [G[u][v]["weight"] for u, v in edges]
    max_weight = max(weights) if weights else 1

    nx.draw_networkx_edges(G, pos, alpha=0.3, width=[w / max_weight * 3 for w in weights])
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color="lightblue", alpha=0.8)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold")

    ax.set_title(f"Co-Mention Network (Top {top_n} Accounts)", fontsize=12, fontweight="bold")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mention_network.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: mention_network.png")
    print(f"  Network: {len(G.nodes())} nodes, {len(G.edges())} edges")

    return {"nodes": len(G.nodes()), "edges": len(G.edges())}


def main():
    print("=" * 50)
    print("Social Patterns Analysis")
    print("=" * 50)

    df = load_tweets()
    likes = load_likes()
    print(f"Loaded {len(df):,} tweets, {len(likes):,} likes")

    results = {}
    results["mentions"] = mention_patterns(df)
    results["replies"] = reply_patterns(df)
    results["quotes"] = quote_tweet_analysis(df)
    results["evolution"] = social_circle_evolution(df)
    results["likes"] = like_analysis(likes)
    results["network"] = mention_network(df)

    # Save summary
    summary_path = OUTPUT_DIR / "social_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  Saved summary: {summary_path}")

    print("\n=== Analysis Complete ===")
    print(f"Output files in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
