#!/usr/bin/env python3
"""
Analyze Clustering Thresholds (Clique-Based)

Shows what happens at different similarity thresholds using clique-based clustering.
Stage 1: Collapse duplicates at 0.9 threshold
Stage 2: Build cliques at various thresholds (0.6, 0.65, 0.7, 0.75)

Run: uv run python src/semantic_04_analyze_thresholds.py
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import random

OUTPUT_DIR = Path("output/semantic")


def load_data():
    """Load embeddings and topics."""
    embeddings = np.load(OUTPUT_DIR / "topics_normalized_embeddings.npy")
    topics = json.loads((OUTPUT_DIR / "topics_normalized_list.json").read_text())
    normalized = json.loads((OUTPUT_DIR / "topics_normalized.json").read_text())
    topic_counts = normalized["topic_counts"]
    return embeddings, topics, topic_counts


def collapse_at_threshold(embeddings, topics, topic_counts, threshold=0.9):
    """Collapse topics at a given threshold using connected components."""
    n = len(embeddings)
    G = nx.Graph()
    G.add_nodes_from(range(n))

    for i in range(0, n, 500):
        end_i = min(i + 500, n)
        sims = cosine_similarity(embeddings[i:end_i], embeddings)
        for bi in range(end_i - i):
            for j in range(i + bi + 1, n):
                if sims[bi, j] >= threshold:
                    G.add_edge(i + bi, j)

    components = list(nx.connected_components(G))

    group_reps = []
    for comp in components:
        member_topics = [(topics[i], topic_counts.get(topics[i], 0), i) for i in comp]
        member_topics.sort(key=lambda x: -x[1])
        rep_name = member_topics[0][0]
        rep_idx = member_topics[0][2]
        total_count = sum(c for _, c, _ in member_topics)
        member_names = [topics[i] for i in comp]
        group_reps.append((rep_name, rep_idx, total_count, member_names))

    return group_reps


def build_clique_clusters(group_reps, embeddings, threshold):
    """Build clique-based clusters at a given threshold."""
    rep_embeddings = np.array([embeddings[idx] for _, idx, _, _ in group_reps])
    rep_names = [name for name, _, _, _ in group_reps]
    rep_counts = [cnt for _, _, cnt, _ in group_reps]

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(range(len(rep_names)))

    for i in range(0, len(rep_embeddings), 500):
        end_i = min(i + 500, len(rep_embeddings))
        sims = cosine_similarity(rep_embeddings[i:end_i], rep_embeddings)
        for bi in range(end_i - i):
            for j in range(i + bi + 1, len(rep_embeddings)):
                if sims[bi, j] >= threshold:
                    G.add_edge(i + bi, j)

    # Find all maximal cliques
    all_cliques = list(nx.find_cliques(G))

    # Sort cliques by size then by tweet count
    cliques_with_stats = []
    for clique in all_cliques:
        total_tweets = sum(rep_counts[node] for node in clique)
        cliques_with_stats.append((len(clique), total_tweets, clique))

    cliques_with_stats.sort(key=lambda x: (-x[0], -x[1]))

    # Greedy assignment
    assigned = set()
    final_clusters = []

    for size, tweets, clique in cliques_with_stats:
        unassigned = [node for node in clique if node not in assigned]
        if unassigned:
            cluster_tweets = sum(rep_counts[node] for node in unassigned)
            cluster_names = [rep_names[node] for node in unassigned]
            final_clusters.append((cluster_tweets, cluster_names))
            assigned.update(unassigned)

    # Add remaining singletons
    for i in range(len(rep_names)):
        if i not in assigned:
            final_clusters.append((rep_counts[i], [rep_names[i]]))

    # Sort by tweet count
    final_clusters.sort(key=lambda x: -x[0])

    return final_clusters


def analyze_threshold(group_reps, embeddings, threshold):
    """Analyze clustering at a specific threshold."""
    clusters = build_clique_clusters(group_reps, embeddings, threshold)

    total_clusters = len(clusters)
    multi_topic = [c for c in clusters if len(c[1]) > 1]
    singletons = [c for c in clusters if len(c[1]) == 1]

    total_tweets = sum(c[0] for c in clusters)

    # Coverage stats
    top10_tweets = sum(c[0] for c in clusters[:10])
    top25_tweets = sum(c[0] for c in clusters[:25])
    top50_tweets = sum(c[0] for c in clusters[:50])
    top100_tweets = sum(c[0] for c in clusters[:100])

    return {
        "threshold": threshold,
        "clusters": clusters,
        "total_clusters": total_clusters,
        "multi_topic": len(multi_topic),
        "singletons": len(singletons),
        "total_tweets": total_tweets,
        "top10_pct": top10_tweets / total_tweets * 100 if total_tweets else 0,
        "top25_pct": top25_tweets / total_tweets * 100 if total_tweets else 0,
        "top50_pct": top50_tweets / total_tweets * 100 if total_tweets else 0,
        "top100_pct": top100_tweets / total_tweets * 100 if total_tweets else 0,
    }


def print_threshold_analysis(result):
    """Print detailed analysis for a threshold."""
    threshold = result["threshold"]
    clusters = result["clusters"]

    print("\n" + "=" * 80)
    print(f"THRESHOLD: {threshold}")
    print("=" * 80)

    # Stats
    print(f"\n--- STATS ---")
    print(f"Total clusters: {result['total_clusters']}")
    print(f"Multi-topic clusters: {result['multi_topic']}")
    print(f"Singletons: {result['singletons']}")
    print(f"\nTweet coverage:")
    print(f"  Top 10 clusters: {result['top10_pct']:.1f}%")
    print(f"  Top 25 clusters: {result['top25_pct']:.1f}%")
    print(f"  Top 50 clusters: {result['top50_pct']:.1f}%")
    print(f"  Top 100 clusters: {result['top100_pct']:.1f}%")

    # Top 5 clusters with all topics
    print(f"\n--- TOP 5 CLUSTERS (all topics shown) ---")
    for i, (tweets, topics) in enumerate(clusters[:5]):
        print(f"\n#{i+1}: {tweets} tweets, {len(topics)} topics")
        print(f"Topics: {topics}")

    # Random 15 from remaining non-singleton clusters
    remaining_multi = [(t, topics) for t, topics in clusters[5:] if len(topics) > 1]

    print(f"\n--- RANDOM 15 FROM REMAINING MULTI-TOPIC CLUSTERS ---")
    print(f"(Total remaining multi-topic: {len(remaining_multi)})")

    random.seed(42)
    if len(remaining_multi) > 15:
        sampled = random.sample(remaining_multi, 15)
    else:
        sampled = remaining_multi

    for tweets, topics in sampled:
        print(f"\n[{tweets} tweets, {len(topics)} topics]: {topics}")


def main():
    print("=" * 80)
    print("CLIQUE-BASED CLUSTERING THRESHOLD ANALYSIS")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    embeddings, topics, topic_counts = load_data()
    print(f"Loaded {len(topics)} topics")

    # Stage 1: Collapse at 0.9
    print("\n--- STAGE 1: Collapsing duplicates at 0.9 threshold ---")
    group_reps = collapse_at_threshold(embeddings, topics, topic_counts, threshold=0.9)
    print(f"Collapsed {len(topics)} -> {len(group_reps)} topics")

    # Show some collapses
    multi_groups = [g for g in group_reps if len(g[3]) > 1]
    print(f"Multi-topic groups from 0.9 collapse: {len(multi_groups)}")
    print("Sample collapses:")
    for name, _, _, members in multi_groups[:5]:
        print(f"  {name}: {members}")

    # Stage 2: Analyze different thresholds
    print("\n--- STAGE 2: Clique-based clustering at various thresholds ---")

    thresholds = [0.35, 0.4, 0.45, 0.5]

    # Summary table first
    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON")
    print("=" * 80)
    print(f"\n{'Thresh':<8} {'Clusters':<10} {'Multi':<8} {'Single':<8} {'Top10%':<8} {'Top25%':<8} {'Top50%':<8} {'Top100%':<8}")
    print("-" * 80)

    results = []
    for thresh in thresholds:
        result = analyze_threshold(group_reps, embeddings, thresh)
        results.append(result)
        print(f"{thresh:<8} {result['total_clusters']:<10} {result['multi_topic']:<8} {result['singletons']:<8} {result['top10_pct']:<8.1f} {result['top25_pct']:<8.1f} {result['top50_pct']:<8.1f} {result['top100_pct']:<8.1f}")

    # Detailed analysis for each threshold
    for result in results:
        print_threshold_analysis(result)

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
