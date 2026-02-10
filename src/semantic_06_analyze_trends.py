#!/usr/bin/env python3
"""
Category Trends Analysis

Analyzes how tweet categories have evolved over the years.

Run: uv run python src/semantic_06_analyze_trends.py
"""

import json
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path("output/semantic")


def load_data():
    """Load tweets and category data."""
    tweets = json.loads(Path("output/prep/tweets.json").read_text())
    clusters = json.loads((OUTPUT_DIR / "topic_clusters_final.json").read_text())

    id_to_tweet = {t["id"]: t for t in tweets}
    tweet_categories = clusters["tweet_categories"]

    return id_to_tweet, tweet_categories


def analyze_overall(id_to_tweet, tweet_categories):
    """Overall category distribution."""
    category_counts = Counter()
    total_tweets = 0

    for tweet_id, cats in tweet_categories.items():
        tweet = id_to_tweet.get(tweet_id)
        if not tweet:
            continue
        total_tweets += 1
        for cat in cats:
            category_counts[cat] += 1

    return category_counts, total_tweets


def analyze_by_year(id_to_tweet, tweet_categories):
    """Category distribution by year."""
    year_category_counts = defaultdict(Counter)
    year_tweet_counts = Counter()

    for tweet_id, cats in tweet_categories.items():
        tweet = id_to_tweet.get(tweet_id)
        if not tweet:
            continue
        year = tweet.get("year", 0)
        if year < 2008 or year > 2026:
            continue

        year_tweet_counts[year] += 1
        for cat in cats:
            year_category_counts[year][cat] += 1

    return year_category_counts, year_tweet_counts


def get_top_categories(category_counts, n=15):
    """Get top N categories by count."""
    return [cat for cat, _ in category_counts.most_common(n)]


def get_heatmap_categories(year_category_counts, category_counts):
    """Get categories for heatmap: top 10 per year union + top 50 overall."""
    # Top 10 per year
    top10_per_year = set()
    for year in year_category_counts:
        top10 = [cat for cat, _ in year_category_counts[year].most_common(10)]
        top10_per_year.update(top10)

    # Top 50 overall
    top50_overall = set(cat for cat, _ in category_counts.most_common(50))

    # Combine and sort by overall count
    all_cats = top10_per_year | top50_overall
    sorted_cats = sorted(all_cats, key=lambda c: -category_counts[c])

    return sorted_cats


def print_overall_summary(category_counts, total_tweets):
    """Print overall category summary."""
    print("=" * 70)
    print("OVERALL CATEGORY DISTRIBUTION")
    print("=" * 70)
    print(f"\nTotal categorized tweets: {total_tweets:,}")
    print(f"Total categories: {len(category_counts)}")
    print(f"\nTop 100 categories:\n")

    for cat, count in category_counts.most_common(100):
        pct = count / total_tweets * 100
        bar = "█" * int(pct * 2)
        print(f"  {count:4d} ({pct:4.1f}%) {bar} {cat}")


def print_era_analysis(year_category_counts, year_tweet_counts):
    """Analyze categories by era."""
    print("\n" + "=" * 70)
    print("CATEGORY EVOLUTION BY ERA")
    print("=" * 70)

    eras = [
        ("2008-2012", range(2008, 2013), "Early Twitter"),
        ("2013-2017", range(2013, 2018), "Growth Phase"),
        ("2018-2021", range(2018, 2022), "Mature Platform"),
        ("2022-2026", range(2022, 2027), "AI Era"),
    ]

    for era_name, years, description in eras:
        era_counts = Counter()
        era_tweets = 0
        for year in years:
            era_counts.update(year_category_counts[year])
            era_tweets += year_tweet_counts[year]

        if era_tweets == 0:
            continue

        print(f"\n{era_name} ({description}) - {era_tweets:,} tweets")
        print("-" * 50)
        for cat, count in era_counts.most_common(10):
            pct = count / era_tweets * 100
            print(f"  {pct:5.1f}%  {cat}")


def print_trending_categories(year_category_counts, year_tweet_counts):
    """Find categories that have grown or declined."""
    print("\n" + "=" * 70)
    print("TRENDING CATEGORIES (comparing 2018-2021 vs 2022-2026)")
    print("=" * 70)

    # Early period: 2018-2021
    early_counts = Counter()
    early_tweets = 0
    for year in range(2018, 2022):
        early_counts.update(year_category_counts[year])
        early_tweets += year_tweet_counts[year]

    # Recent period: 2022-2026
    recent_counts = Counter()
    recent_tweets = 0
    for year in range(2022, 2027):
        recent_counts.update(year_category_counts[year])
        recent_tweets += year_tweet_counts[year]

    if early_tweets == 0 or recent_tweets == 0:
        print("  Not enough data for comparison")
        return

    # Calculate percentage point change
    changes = []
    all_cats = set(early_counts.keys()) | set(recent_counts.keys())

    for cat in all_cats:
        early_pct = (early_counts[cat] / early_tweets * 100) if early_tweets else 0
        recent_pct = (recent_counts[cat] / recent_tweets * 100) if recent_tweets else 0
        change = recent_pct - early_pct

        # Only include if significant presence in either period
        if early_counts[cat] >= 10 or recent_counts[cat] >= 10:
            changes.append((cat, early_pct, recent_pct, change))

    changes.sort(key=lambda x: x[3], reverse=True)

    print("\n📈 RISING (increased share):\n")
    for cat, early_pct, recent_pct, change in changes[:10]:
        if change > 0:
            print(f"  +{change:4.1f}pp  {cat}")
            print(f"          ({early_pct:.1f}% → {recent_pct:.1f}%)")

    print("\n📉 DECLINING (decreased share):\n")
    for cat, early_pct, recent_pct, change in changes[-10:]:
        if change < 0:
            print(f"  {change:5.1f}pp  {cat}")
            print(f"          ({early_pct:.1f}% → {recent_pct:.1f}%)")


def print_year_by_year(year_category_counts, year_tweet_counts, top_categories):
    """Show top category for each year."""
    print("\n" + "=" * 70)
    print("TOP CATEGORIES BY YEAR")
    print("=" * 70)

    years = sorted(year_tweet_counts.keys())

    for year in years:
        counts = year_category_counts[year]
        total = year_tweet_counts[year]
        if total == 0:
            continue

        top3 = counts.most_common(3)
        top_str = ", ".join([f"{cat} ({c/total*100:.0f}%)" for cat, c in top3])
        print(f"  {year}: {top_str}")


def create_visualizations(year_category_counts, year_tweet_counts, top_categories, category_counts, tweet_categories):
    """Create trend visualizations."""
    years = sorted(year_tweet_counts.keys())

    # 1. Horizontal bar chart - Top 50 categories
    fig, ax = plt.subplots(figsize=(10, 28))
    top50 = top_categories[:50]
    counts = [category_counts[cat] for cat in top50]
    y_pos = np.arange(len(top50))

    bars = ax.barh(y_pos, counts, color='steelblue', alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top50, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of tweets", fontsize=11)
    ax.set_title("Top 50 Categories by Tweet Count", fontsize=13, fontweight="bold")

    # Add count labels
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2,
                str(count), va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_bar_top50.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR}/category_bar_top50.png")

    # 2. Heatmap - Category % by year (top 10/year + top 50 overall)
    heatmap_cats = get_heatmap_categories(year_category_counts, category_counts)
    fig, ax = plt.subplots(figsize=(14, 24))
    top30 = heatmap_cats

    # Build heatmap data
    heatmap_data = []
    for cat in top30:
        row = []
        for year in years:
            total = year_tweet_counts[year]
            if total > 0:
                pct = year_category_counts[year][cat] / total * 100
            else:
                pct = 0
            row.append(pct)
        heatmap_data.append(row)

    heatmap_array = np.array(heatmap_data)

    im = ax.imshow(heatmap_array, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(np.arange(len(years)))
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(np.arange(len(top30)))
    ax.set_yticklabels(top30, fontsize=9)
    ax.set_xlabel("Year", fontsize=11)
    ax.set_title("Category Evolution Over Time (% of tweets per year)", fontsize=13, fontweight="bold")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("% of tweets", fontsize=10)

    # Add text annotations for values > 3%
    for i in range(len(top30)):
        for j in range(len(years)):
            val = heatmap_array[i, j]
            if val > 3:
                ax.text(j, i, f"{val:.0f}", ha='center', va='center',
                       fontsize=7, color='white' if val > 5 else 'black')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/category_heatmap.png")

    # 3. Individual trend lines for top 12 categories (small multiples)
    fig, axes = plt.subplots(4, 3, figsize=(14, 12))
    fig.suptitle("Category Trends Over Time (% of tweets per year)", fontsize=14, fontweight="bold")
    top12 = top_categories[:12]

    for i, cat in enumerate(top12):
        ax = axes[i // 3, i % 3]
        row = []
        for year in years:
            total = year_tweet_counts[year]
            if total > 0:
                pct = year_category_counts[year][cat] / total * 100
            else:
                pct = 0
            row.append(pct)

        ax.fill_between(years, row, alpha=0.3, color='steelblue')
        ax.plot(years, row, linewidth=2, color='steelblue')
        ax.set_title(cat, fontsize=10, fontweight='bold')
        ax.set_xlim(min(years), max(years))
        ax.set_ylim(0, max(row) * 1.3 if max(row) > 0 else 5)
        ax.set_xticks([2008, 2012, 2016, 2020, 2024])
        ax.tick_params(axis='both', labelsize=8)
        ax.set_ylabel("%", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_trends.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/category_trends.png")

    # 4. Stacked column chart - Top 10 categories per year with per-column legends
    TOP_N = 10

    # Collect all unique categories from top 10 per year
    all_top_cats = set()
    year_top10 = {}
    for year in years:
        top_n = year_category_counts[year].most_common(TOP_N)
        year_top10[year] = top_n
        for cat, _ in top_n:
            all_top_cats.add(cat)

    # Assign consistent colors to all categories
    all_top_cats = sorted(all_top_cats, key=lambda c: -category_counts[c])
    n_cats = len(all_top_cats)
    cmap = plt.colormaps['tab20']
    cmap2 = plt.colormaps['tab20b']
    cmap3 = plt.colormaps['tab20c']
    cat_colors = {}
    for i, cat in enumerate(all_top_cats):
        if i < 20:
            cat_colors[cat] = cmap(i % 20)
        elif i < 40:
            cat_colors[cat] = cmap2(i % 20)
        else:
            cat_colors[cat] = cmap3(i % 20)

    print(f"  Stacked columns: {n_cats} unique categories from top {TOP_N}/year")

    # Create figure with extra space below for legends
    fig, ax = plt.subplots(figsize=(24, 16))

    # Build stacked bars
    x = np.arange(len(years))
    width = 0.7

    # For each year, stack its top 10 categories
    for i, year in enumerate(years):
        total = year_tweet_counts[year]
        if total == 0:
            continue

        bottom = 0
        for cat, count in year_top10[year]:
            pct = count / total * 100
            ax.bar(i, pct, width, bottom=bottom, color=cat_colors[cat], edgecolor='white', linewidth=0.5)
            bottom += pct

    ax.set_xticks(x)
    ax.set_xticklabels(years, fontsize=10)
    ax.set_ylabel("% of tweets", fontsize=12)
    ax.set_xlabel("Year", fontsize=12)
    ax.set_title(f"Top {TOP_N} Categories per Year", fontsize=14, fontweight='bold')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.02)

    # Add per-column legends below each bar
    # Calculate space needed
    legend_y_start = -0.08  # Start below x-axis
    line_height = 0.025

    for i, year in enumerate(years):
        total = year_tweet_counts[year]
        if total == 0:
            continue

        for j, (cat, count) in enumerate(year_top10[year]):
            pct = count / total * 100
            # Truncate category name
            label = cat[:14] + ".." if len(cat) > 16 else cat
            y_pos = legend_y_start - (j * line_height)

            # Color square
            ax.add_patch(plt.Rectangle(
                (i - 0.32, y_pos - 0.006),
                0.06, 0.015,
                transform=ax.get_xaxis_transform(),
                color=cat_colors[cat],
                clip_on=False
            ))
            # Text label
            ax.text(i - 0.24, y_pos, f"{label}", fontsize=6,
                   transform=ax.get_xaxis_transform(),
                   va='center', ha='left', clip_on=False)

    # Adjust bottom margin for legends
    plt.subplots_adjust(bottom=0.35)

    plt.savefig(OUTPUT_DIR / "category_by_year.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/category_by_year.png")

    # 6. Category distribution analysis
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 5a. Cumulative coverage - how many categories to cover X%
    ax = axes[0, 0]
    sorted_counts = sorted(category_counts.values(), reverse=True)
    total_assignments = sum(sorted_counts)
    cumulative = np.cumsum(sorted_counts) / total_assignments * 100
    ax.plot(range(1, len(cumulative) + 1), cumulative, linewidth=2, color='steelblue')
    ax.axhline(50, color='red', linestyle='--', alpha=0.7, label='50% coverage')
    ax.axhline(80, color='orange', linestyle='--', alpha=0.7, label='80% coverage')
    # Find where we hit 50% and 80%
    cats_for_50 = np.searchsorted(cumulative, 50) + 1
    cats_for_80 = np.searchsorted(cumulative, 80) + 1
    ax.axvline(cats_for_50, color='red', linestyle=':', alpha=0.5)
    ax.axvline(cats_for_80, color='orange', linestyle=':', alpha=0.5)
    ax.set_xlabel("Number of categories", fontsize=10)
    ax.set_ylabel("Cumulative % of assignments", fontsize=10)
    ax.set_title(f"Category Coverage\n({cats_for_50} cats for 50%, {cats_for_80} cats for 80%)", fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xlim(0, min(500, len(cumulative)))
    ax.set_ylim(0, 100)

    # 5b. Category size distribution (log scale)
    ax = axes[0, 1]
    size_counts = Counter(category_counts.values())
    sizes = sorted(size_counts.keys())
    counts = [size_counts[s] for s in sizes]
    ax.bar(sizes[:50], counts[:50], color='steelblue', alpha=0.8)
    ax.set_xlabel("Category size (# of tweets)", fontsize=10)
    ax.set_ylabel("Number of categories", fontsize=10)
    ax.set_title(f"Category Size Distribution\n(showing sizes 1-50)", fontsize=11, fontweight='bold')
    # Annotate singleton count
    ax.annotate(f'{size_counts[1]:,} singletons', xy=(1, size_counts[1]),
                xytext=(10, size_counts[1]*0.8), fontsize=9,
                arrowprops=dict(arrowstyle='->', color='red'), color='red')

    # 5c. Key stats as text
    ax = axes[1, 0]
    ax.axis('off')

    total_cats = len(category_counts)
    singleton_cats = sum(1 for cnt in category_counts.values() if cnt == 1)
    top10_coverage = sum(sorted_counts[:10]) / total_assignments * 100
    top50_coverage = sum(sorted_counts[:50]) / total_assignments * 100
    top100_coverage = sum(sorted_counts[:100]) / total_assignments * 100
    heatmap_coverage = sum(category_counts[c] for c in heatmap_cats) / total_assignments * 100

    stats_text = f"""
    CATEGORY DISTRIBUTION STATS

    Total categories: {total_cats:,}
    Total category assignments: {total_assignments:,}
    Avg categories per tweet: {total_assignments / len(tweet_categories):.1f}

    COVERAGE:
    Top 10 categories: {top10_coverage:.1f}%
    Top 50 categories: {top50_coverage:.1f}%
    Top 100 categories: {top100_coverage:.1f}%
    Heatmap categories (top10/yr + top50): {heatmap_coverage:.1f}%
    Categories for 50% coverage: {cats_for_50}
    Categories for 80% coverage: {cats_for_80}

    LONG TAIL:
    Singleton categories (1 tweet): {singleton_cats:,} ({singleton_cats/total_cats*100:.1f}%)
    Categories with ≤5 tweets: {sum(1 for cnt in category_counts.values() if cnt <= 5):,}
    """
    ax.text(0.1, 0.9, stats_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

    # 5d. Tweets by category count
    ax = axes[1, 1]
    tweet_cat_counts = Counter(len(cats) for cats in tweet_categories.values())
    x = sorted(tweet_cat_counts.keys())
    y = [tweet_cat_counts[i] for i in x]
    ax.bar(x, y, color='steelblue', alpha=0.8)
    ax.set_xlabel("Number of categories per tweet", fontsize=10)
    ax.set_ylabel("Number of tweets", fontsize=10)
    ax.set_title("Categories per Tweet Distribution", fontsize=11, fontweight='bold')

    # Calculate tweets with only singleton categories
    tweets_only_singletons = sum(1 for cats in tweet_categories.values()
                                  if all(category_counts[cat] == 1 for cat in cats))
    ax.annotate(f'{tweets_only_singletons} tweets have\nONLY singleton categories',
                xy=(0.95, 0.95), xycoords='axes fraction', fontsize=9,
                ha='right', va='top', color='red',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/category_distribution.png")


def print_insights(year_category_counts, year_tweet_counts, category_counts):
    """Print key insights."""
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)

    # Most consistent category (appears every year)
    years = sorted(year_tweet_counts.keys())
    consistent = []
    for cat in category_counts:
        years_present = sum(1 for y in years if year_category_counts[y][cat] > 0)
        if years_present == len(years):
            avg_pct = sum(year_category_counts[y][cat] / year_tweet_counts[y] * 100
                        for y in years if year_tweet_counts[y] > 0) / len(years)
            consistent.append((cat, avg_pct))

    consistent.sort(key=lambda x: -x[1])
    print("\n🎯 Most consistent interests (present every year):")
    for cat, avg_pct in consistent[:5]:
        print(f"  - {cat} (avg {avg_pct:.1f}%)")

    # Biggest single-year spikes
    print("\n⚡ Biggest year-over-year increases:")
    spikes = []
    for cat in category_counts:
        for i, year in enumerate(years[1:], 1):
            prev_year = years[i-1]
            if year_tweet_counts[year] < 10 or year_tweet_counts[prev_year] < 10:
                continue
            curr_pct = year_category_counts[year][cat] / year_tweet_counts[year] * 100
            prev_pct = year_category_counts[prev_year][cat] / year_tweet_counts[prev_year] * 100
            if prev_pct > 1:  # Only if it existed before
                increase = curr_pct - prev_pct
                if increase > 2:
                    spikes.append((cat, prev_year, year, prev_pct, curr_pct, increase))

    spikes.sort(key=lambda x: -x[5])
    for cat, y1, y2, p1, p2, inc in spikes[:5]:
        print(f"  - {cat}: {p1:.1f}% → {p2:.1f}% ({y1}→{y2})")


def main():
    print("Loading data...")
    id_to_tweet, tweet_categories = load_data()

    # Overall analysis
    category_counts, total_tweets = analyze_overall(id_to_tweet, tweet_categories)
    print_overall_summary(category_counts, total_tweets)

    # Year-by-year analysis
    year_category_counts, year_tweet_counts = analyze_by_year(id_to_tweet, tweet_categories)

    # Get top categories for various analyses
    top_categories = get_top_categories(category_counts, n=250)

    # Print analyses
    print_era_analysis(year_category_counts, year_tweet_counts)
    print_trending_categories(year_category_counts, year_tweet_counts)
    print_year_by_year(year_category_counts, year_tweet_counts, top_categories)
    print_insights(year_category_counts, year_tweet_counts, category_counts)

    # Create visualizations
    print("\nGenerating visualizations...")
    create_visualizations(year_category_counts, year_tweet_counts, top_categories, category_counts, tweet_categories)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
