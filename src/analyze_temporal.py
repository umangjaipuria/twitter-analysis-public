#!/usr/bin/env python3
"""
Temporal Analysis of Twitter Archive

Analyzes tweeting patterns over time (2008 - 2025).

Run: uv run python src/analyze_temporal.py
"""

import json
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import urlparse

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Setup
PREP_DIR = Path("output/prep")
OUTPUT_DIR = Path("output/temporal")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Timezone
PACIFIC = ZoneInfo("America/Los_Angeles")

# Style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def load_tweets():
    """Load preprocessed tweets and convert to Pacific Time."""
    tweets_path = PREP_DIR / "tweets.json"
    tweets = json.loads(tweets_path.read_text())
    df = pd.DataFrame(tweets)

    # Parse timestamps and convert to Pacific Time
    df["created_at_utc"] = pd.to_datetime(df["created_at"])
    df["created_at"] = df["created_at_utc"].dt.tz_convert(PACIFIC)

    # Extract Pacific Time components
    df["date"] = df["created_at"].dt.date
    df["year"] = df["created_at"].dt.year
    df["month"] = df["created_at"].dt.month
    df["hour"] = df["created_at"].dt.hour
    df["day_of_week"] = df["created_at"].dt.day_name()
    df["quarter"] = df["created_at"].dt.to_period("Q")

    # Filter out 2026 (incomplete year)
    df = df[df["year"] < 2026]

    # Classify tweet types
    df["is_retweet"] = df["full_text"].str.startswith("RT @")
    df["is_quote"] = df["quoted_username"].notna()
    df["is_original"] = ~df["is_reply"] & ~df["is_retweet"] & ~df["is_quote"]

    # External URLs only (exclude twitter.com, x.com, t.co)
    def has_external_url(urls):
        if not isinstance(urls, list):
            return False
        for url in urls:
            domain = urlparse(url).netloc.replace("www.", "")
            if domain not in ("twitter.com", "x.com", "t.co"):
                return True
        return False

    df["has_external_url"] = df["urls"].apply(has_external_url)

    return df


def activity_over_time(df):
    """Analyze activity patterns over time."""
    print("\n=== Activity Over Time ===")

    # Tweets per year
    yearly = df.groupby("year").size()
    print(f"  Years active: {yearly.index.min()} - {yearly.index.max()}")
    print(f"  Most active year: {yearly.idxmax()} ({yearly.max()} tweets)")
    print(f"  Least active year: {yearly.idxmin()} ({yearly.min()} tweets)")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Tweets per year (bar chart)
    ax = axes[0, 0]
    yearly.plot(kind="bar", ax=ax, color=sns.color_palette("husl", len(yearly)))
    ax.set_title("Tweets Per Year", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Tweets")
    ax.tick_params(axis="x", rotation=45)

    # 2. Quarterly tweet rate (smoother than daily)
    ax = axes[0, 1]
    quarterly = df.groupby("quarter").size()
    # Convert to tweets per day for that quarter
    quarterly_rate = quarterly / 91  # ~91 days per quarter
    quarterly_rate.index = quarterly_rate.index.to_timestamp()
    quarterly_rate.plot(ax=ax, marker="o", markersize=4, linewidth=1.5)
    ax.set_title("Average Daily Tweets by Quarter", fontsize=12, fontweight="bold")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Tweets/day")
    ax.tick_params(axis="x", rotation=45)

    # 3. Activity breakdown by year (stacked bar: original, replies, quotes, RTs)
    ax = axes[1, 0]
    breakdown = df.groupby("year").agg({
        "is_original": "sum",
        "is_reply": "sum",
        "is_quote": "sum",
        "is_retweet": "sum",
    })
    breakdown.columns = ["Original", "Replies", "Quote Tweets", "Retweets"]
    breakdown.plot(kind="bar", stacked=True, ax=ax,
                   color=["steelblue", "coral", "seagreen", "mediumpurple"])
    ax.set_title("Tweet Type Breakdown by Year", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Tweets")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper left")

    # 4. Activity breakdown percentages by year
    ax = axes[1, 1]
    breakdown_pct = breakdown.div(breakdown.sum(axis=1), axis=0) * 100
    breakdown_pct.plot(kind="area", stacked=True, ax=ax, alpha=0.7,
                       color=["steelblue", "coral", "seagreen", "mediumpurple"])
    ax.set_title("Tweet Type Distribution by Year (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Percentage")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "activity_over_time.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: activity_over_time.png")

    # Find streaks and gaps
    dates = pd.to_datetime(df["date"].unique()).sort_values()
    gaps = dates.to_series().reset_index(drop=True).diff().dt.days
    max_gap = gaps.max()
    max_gap_idx = gaps.idxmax() if pd.notna(max_gap) else None
    max_gap_end = dates[max_gap_idx] if max_gap_idx is not None else None

    print(f"  Longest gap: {int(max_gap) if pd.notna(max_gap) else 0} days (ended {max_gap_end.strftime('%Y-%m-%d') if max_gap_end else 'N/A'})")

    return {
        "yearly": yearly.to_dict(),
        "max_gap_days": int(max_gap) if pd.notna(max_gap) else 0,
        "breakdown_pct": breakdown_pct.iloc[-1].to_dict(),  # Latest year
    }


def time_of_day_patterns(df):
    """Analyze time-of-day patterns (Pacific Time)."""
    print("\n=== Time of Day Patterns (Pacific Time) ===")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Hour distribution
    ax = axes[0, 0]
    hourly = df.groupby("hour").size()
    colors = sns.color_palette("coolwarm", 24)
    hourly.plot(kind="bar", ax=ax, color=colors)
    ax.set_title("Tweets by Hour (Pacific Time)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Tweets")
    ax.tick_params(axis="x", rotation=0)

    peak_hour = hourly.idxmax()
    quiet_hour = hourly.idxmin()
    print(f"  Peak hour: {peak_hour}:00 PT ({hourly.max()} tweets)")
    print(f"  Quietest hour: {quiet_hour}:00 PT ({hourly.min()} tweets)")

    # 2. Day of week distribution
    ax = axes[0, 1]
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily = df.groupby("day_of_week").size().reindex(day_order)
    daily.plot(kind="bar", ax=ax, color=sns.color_palette("husl", 7))
    ax.set_title("Tweets by Day of Week", fontsize=12, fontweight="bold")
    ax.set_xlabel("Day")
    ax.set_ylabel("Tweets")
    ax.tick_params(axis="x", rotation=45)

    # 3. Hour x Day heatmap
    ax = axes[1, 0]
    pivot = df.pivot_table(index="day_of_week", columns="hour", aggfunc="size", fill_value=0)
    pivot = pivot.reindex(day_order)
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", cbar_kws={"label": "Tweets"})
    ax.set_title("Tweets by Hour × Day (Pacific Time)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour (PT)")
    ax.set_ylabel("")

    # 4. Weekend vs weekday
    ax = axes[1, 1]
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"])
    weekend_hourly = df.groupby(["is_weekend", "hour"]).size().unstack(level=0)
    weekend_hourly.columns = ["Weekday", "Weekend"]
    weekend_hourly.plot(kind="line", ax=ax, marker="o", markersize=4)
    ax.set_title("Weekday vs Weekend by Hour (Pacific Time)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour (PT)")
    ax.set_ylabel("Tweets")
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "time_of_day.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: time_of_day.png")

    # Sleep schedule inference (quietest consecutive hours)
    hourly_norm = hourly / hourly.sum()
    quiet_hours = hourly_norm[hourly_norm < hourly_norm.mean() * 0.5].index.tolist()
    print(f"  Quiet hours (< 50% avg): {quiet_hours}")

    return {"peak_hour": int(peak_hour), "quiet_hours": quiet_hours}


def engagement_trends(df):
    """Analyze engagement received over time."""
    print("\n=== Engagement Received ===")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Average likes received per tweet by year
    ax = axes[0, 0]
    yearly_likes = df.groupby("year")["favorite_count"].mean()
    yearly_likes.plot(kind="bar", ax=ax, color="coral")
    ax.set_title("Avg Likes Received Per Tweet", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Avg Likes")
    ax.tick_params(axis="x", rotation=45)

    # 2. Average retweets received per tweet by year (note: excludes quote tweets of your content)
    ax = axes[0, 1]
    yearly_rts = df.groupby("year")["retweet_count"].mean()
    yearly_rts.plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("Avg Retweets Received Per Tweet", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Avg Retweets")
    ax.tick_params(axis="x", rotation=45)

    # 3. Total likes received by year (just likes, not combined)
    ax = axes[1, 0]
    yearly_total_likes = df.groupby("year")["favorite_count"].sum()
    yearly_total_likes.plot(kind="bar", ax=ax, color="coral", alpha=0.8)
    ax.set_title("Total Likes Received by Year", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Likes")
    ax.tick_params(axis="x", rotation=45)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x/1000:.0f}k" if x >= 1000 else str(int(x))))

    # 4. Engagement by hour (Pacific Time)
    ax = axes[1, 1]
    hourly_likes = df.groupby("hour")["favorite_count"].mean()
    hourly_likes.plot(kind="bar", ax=ax, color="coral", alpha=0.7)
    ax.set_title("Avg Likes by Hour (Pacific Time)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour (PT)")
    ax.set_ylabel("Avg Likes")
    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "engagement_trends.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: engagement_trends.png")

    # Stats
    total_likes = df["favorite_count"].sum()
    total_rts = df["retweet_count"].sum()
    print(f"  Total likes received: {total_likes:,}")
    print(f"  Total retweets received: {total_rts:,}")
    print(f"  Best year for likes: {yearly_total_likes.idxmax()} ({yearly_total_likes.max():,})")

    # Top tweets
    top_tweets = df.nlargest(5, "favorite_count")[["full_text", "year", "favorite_count"]]
    print(f"  Most liked tweet: {top_tweets['favorite_count'].iloc[0]:,} likes")

    return {
        "yearly_avg_likes": yearly_likes.to_dict(),
        "yearly_avg_retweets": yearly_rts.to_dict(),
        "total_likes": int(total_likes),
        "total_retweets": int(total_rts),
    }


def behavioral_shifts(df):
    """Analyze behavioral changes over time."""
    print("\n=== Behavioral Shifts ===")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Tweet length over time
    ax = axes[0, 0]
    df["text_length"] = df["full_text"].str.len()
    yearly_length = df.groupby("year")["text_length"].mean()
    yearly_length.plot(kind="line", ax=ax, marker="o", color="teal")
    ax.set_title("Avg Tweet Length by Year", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Characters")
    ax.axhline(y=140, color="red", linestyle="--", alpha=0.5, label="Old limit (140)")
    ax.axhline(y=280, color="orange", linestyle="--", alpha=0.5, label="New limit (280)")
    ax.legend()

    # 2. Reply percentage over time (% of your tweets that are replies)
    ax = axes[0, 1]
    yearly_replies = df.groupby("year")["is_reply"].mean() * 100
    yearly_replies.plot(kind="line", ax=ax, marker="o", color="crimson")
    ax.set_title("% of Tweets That Are Replies", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("% Replies")

    # 3. External URL sharing over time (excludes Twitter/X links)
    ax = axes[1, 0]
    yearly_urls = df.groupby("year")["has_external_url"].mean() * 100
    yearly_urls.plot(kind="line", ax=ax, marker="o", color="navy")
    ax.set_title("Tweets with External URLs (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("% with External URLs")

    # 4. Hashtag usage over time
    ax = axes[1, 1]
    df["has_hashtag"] = df["hashtags"].apply(lambda x: len(x) > 0 if isinstance(x, list) else False)
    yearly_hashtags = df.groupby("year")["has_hashtag"].mean() * 100
    yearly_hashtags.plot(kind="line", ax=ax, marker="o", color="darkgreen")
    ax.set_title("Tweets with Hashtags (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("% with Hashtags")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "behavioral_shifts.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: behavioral_shifts.png")

    print(f"  Avg tweet length: {df['text_length'].mean():.0f} chars")
    print(f"  Reply ratio: {df['is_reply'].mean() * 100:.1f}%")
    print(f"  Tweets with external URLs: {df['has_external_url'].mean() * 100:.1f}%")

    return {
        "avg_tweet_length": float(df["text_length"].mean()),
        "reply_ratio": float(df["is_reply"].mean()),
        "external_url_ratio": float(df["has_external_url"].mean()),
    }


def main():
    print("=" * 50)
    print("Temporal Analysis")
    print("=" * 50)

    df = load_tweets()
    print(f"Loaded {len(df):,} tweets ({df['year'].min()}-{df['year'].max()})")
    print(f"  Original: {df['is_original'].sum():,}")
    print(f"  Replies: {df['is_reply'].sum():,}")
    print(f"  Quote tweets: {df['is_quote'].sum():,}")
    print(f"  Retweets: {df['is_retweet'].sum():,}")

    results = {}
    results["activity"] = activity_over_time(df)
    results["time_of_day"] = time_of_day_patterns(df)
    results["engagement"] = engagement_trends(df)
    results["behavioral"] = behavioral_shifts(df)

    # Save summary
    summary_path = OUTPUT_DIR / "temporal_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  Saved summary: {summary_path}")

    print("\n=== Analysis Complete ===")
    print(f"Output files in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
