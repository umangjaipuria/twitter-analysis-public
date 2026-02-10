#!/usr/bin/env python3
"""
Clique-Based Topic Clustering with Post-Merge

Three-stage approach:
1. Collapse near-duplicates at 0.9 threshold (connected components)
2. Build clique-based clusters at 0.45 threshold (all pairs must be similar)
3. Post-merge clusters whose representatives are highly similar (0.6 threshold)

Run: uv run python src/semantic_05_cluster_topics.py
"""

import json
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = Path("output/semantic")

# Stage 1: Collapse near-duplicates
COLLAPSE_THRESHOLD = 0.9

# Stage 2: Clique-based clustering threshold
CLUSTER_THRESHOLD = 0.45

# Stage 3: Post-merge threshold for cluster representatives
# This catches cases where clique fragmentation separated similar clusters
# e.g., Tech Industry (0.748 sim with Software Industry) in different clusters
POST_MERGE_THRESHOLD = 0.65


def load_data():
    """Load embeddings and topics."""
    embeddings = np.load(OUTPUT_DIR / "topics_normalized_embeddings.npy")
    topics = json.loads((OUTPUT_DIR / "topics_normalized_list.json").read_text())
    normalized = json.loads((OUTPUT_DIR / "topics_normalized.json").read_text())
    topic_counts = normalized["topic_counts"]
    tweet_topics = normalized["tweet_topics"]
    return embeddings, topics, topic_counts, tweet_topics


def collapse_at_threshold(embeddings, topics, topic_counts, threshold=0.9):
    """Stage 1: Collapse near-duplicate topics using connected components."""
    print(f"\n--- STAGE 1: Collapsing near-duplicates at {threshold} threshold ---")

    n = len(embeddings)
    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Build similarity graph
    for i in range(0, n, 500):
        end_i = min(i + 500, n)
        sims = cosine_similarity(embeddings[i:end_i], embeddings)
        for bi in range(end_i - i):
            for j in range(i + bi + 1, n):
                if sims[bi, j] >= threshold:
                    G.add_edge(i + bi, j)
        if (i // 500) % 4 == 0:
            print(f"  Processed {end_i}/{n} topics...")

    components = list(nx.connected_components(G))

    # Build group representatives
    group_reps = []
    topic_to_group = {}  # Maps each topic to its group representative

    for comp in components:
        member_topics = [(topics[i], topic_counts.get(topics[i], 0), i) for i in comp]
        member_topics.sort(key=lambda x: -x[1])  # Sort by count
        rep_name = member_topics[0][0]
        rep_idx = member_topics[0][2]
        total_count = sum(c for _, c, _ in member_topics)
        member_names = [topics[i] for i in comp]
        group_reps.append((rep_name, rep_idx, total_count, member_names))

        # Map all members to the representative
        for topic_name in member_names:
            topic_to_group[topic_name] = rep_name

    print(f"  Collapsed {len(topics)} -> {len(group_reps)} topic groups")

    # Show sample collapses
    multi_groups = [g for g in group_reps if len(g[3]) > 1]
    print(f"  Multi-topic groups: {len(multi_groups)}")
    if multi_groups:
        print("  Sample collapses:")
        for name, _, _, members in multi_groups[:5]:
            print(f"    {name}: {members}")

    return group_reps, topic_to_group


def build_clique_clusters(group_reps, embeddings, threshold):
    """Stage 2: Build clique-based clusters where ALL pairs must be similar."""
    print(f"\n--- STAGE 2: Clique-based clustering at {threshold} threshold ---")

    rep_embeddings = np.array([embeddings[idx] for _, idx, _, _ in group_reps])
    rep_names = [name for name, _, _, _ in group_reps]
    rep_counts = [cnt for _, _, cnt, _ in group_reps]
    rep_members = [members for _, _, _, members in group_reps]
    rep_indices = [idx for _, idx, _, _ in group_reps]

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(range(len(rep_names)))

    edge_count = 0
    for i in range(0, len(rep_embeddings), 500):
        end_i = min(i + 500, len(rep_embeddings))
        sims = cosine_similarity(rep_embeddings[i:end_i], rep_embeddings)
        for bi in range(end_i - i):
            for j in range(i + bi + 1, len(rep_embeddings)):
                if sims[bi, j] >= threshold:
                    G.add_edge(i + bi, j)
                    edge_count += 1
        if (i // 500) % 2 == 0:
            print(f"  Processed {end_i}/{len(rep_embeddings)} groups, {edge_count:,} edges...")

    print(f"  Total edges: {edge_count:,}")

    # Find all maximal cliques
    print("  Finding maximal cliques...")
    all_cliques = list(nx.find_cliques(G))
    print(f"  Found {len(all_cliques):,} maximal cliques")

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
            # Sort by count so first element is highest-count representative
            sorted_nodes = sorted(unassigned, key=lambda n: -rep_counts[n])
            cluster_rep_names = [rep_names[node] for node in sorted_nodes]
            cluster_rep_indices = [rep_indices[node] for node in sorted_nodes]
            # Collect all original topics from each group
            cluster_all_topics = []
            for node in sorted_nodes:
                cluster_all_topics.extend(rep_members[node])
            final_clusters.append({
                "rep_names": cluster_rep_names,
                "rep_indices": cluster_rep_indices,
                "all_topics": cluster_all_topics,
                "total_tweets": cluster_tweets,
            })
            assigned.update(unassigned)

    # Add remaining singletons
    for i in range(len(rep_names)):
        if i not in assigned:
            final_clusters.append({
                "rep_names": [rep_names[i]],
                "rep_indices": [rep_indices[i]],
                "all_topics": rep_members[i],
                "total_tweets": rep_counts[i],
            })

    # Sort by tweet count
    final_clusters.sort(key=lambda x: -x["total_tweets"])

    # Stats
    multi_topic = [c for c in final_clusters if len(c["rep_names"]) > 1]
    singletons = [c for c in final_clusters if len(c["rep_names"]) == 1]

    print(f"\n  Total clusters: {len(final_clusters)}")
    print(f"  Multi-topic clusters: {len(multi_topic)}")
    print(f"  Singletons: {len(singletons)}")

    return final_clusters


def post_merge_clusters(clusters, embeddings, threshold):
    """Stage 3: Merge clusters whose top representatives are highly similar.

    Uses clique-based merging to avoid chaining problem:
    Only merge clusters if ALL pairs in the merge group are above threshold.
    """
    print(f"\n--- STAGE 3: Post-merge clusters at {threshold} threshold (clique-based) ---")

    # Get the primary representative (highest count topic) embedding for each cluster
    cluster_rep_indices = [c["rep_indices"][0] for c in clusters]
    cluster_rep_embeddings = np.array([embeddings[idx] for idx in cluster_rep_indices])

    # Build similarity graph between cluster representatives
    G = nx.Graph()
    G.add_nodes_from(range(len(clusters)))

    edge_count = 0
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            sim = cosine_similarity(
                [cluster_rep_embeddings[i]],
                [cluster_rep_embeddings[j]]
            )[0][0]
            if sim >= threshold:
                G.add_edge(i, j, weight=sim)
                edge_count += 1

    print(f"  Found {edge_count} cluster pairs with similarity >= {threshold}")

    # Find maximal cliques (not connected components) to avoid chaining
    all_cliques = list(nx.find_cliques(G))

    # Sort cliques by size, then by total tweets
    cliques_with_stats = []
    for clique in all_cliques:
        total_tweets = sum(clusters[idx]["total_tweets"] for idx in clique)
        cliques_with_stats.append((len(clique), total_tweets, clique))

    cliques_with_stats.sort(key=lambda x: (-x[0], -x[1]))

    # Greedy assignment - same as Stage 2
    assigned = set()
    merged_clusters = []

    for size, tweets, clique in cliques_with_stats:
        unassigned = [idx for idx in clique if idx not in assigned]
        if unassigned:
            # Combine all data from unassigned clusters in this clique
            combined_rep_names = []
            combined_rep_indices = []
            combined_all_topics = []
            combined_tweets = 0

            # Sort by tweet count so highest-count is first
            unassigned_sorted = sorted(unassigned, key=lambda idx: -clusters[idx]["total_tweets"])

            for cluster_idx in unassigned_sorted:
                c = clusters[cluster_idx]
                combined_rep_names.extend(c["rep_names"])
                combined_rep_indices.extend(c["rep_indices"])
                combined_all_topics.extend(c["all_topics"])
                combined_tweets += c["total_tweets"]

            merged_clusters.append({
                "rep_names": combined_rep_names,
                "rep_indices": combined_rep_indices,
                "all_topics": combined_all_topics,
                "total_tweets": combined_tweets,
            })
            assigned.update(unassigned)

    # Add remaining unassigned clusters as-is
    for i in range(len(clusters)):
        if i not in assigned:
            merged_clusters.append(clusters[i].copy())

    # Sort by tweet count
    merged_clusters.sort(key=lambda x: -x["total_tweets"])

    # Stats
    before_multi = sum(1 for c in clusters if len(c["rep_names"]) > 1)
    after_multi = sum(1 for c in merged_clusters if len(c["rep_names"]) > 1)

    print(f"\n  Before: {len(clusters)} clusters ({before_multi} multi-topic)")
    print(f"  After:  {len(merged_clusters)} clusters ({after_multi} multi-topic)")
    print(f"  Merged: {len(clusters) - len(merged_clusters)} clusters")

    # Show sample merges (cliques with size > 1)
    merge_groups = [c for c in cliques_with_stats if c[0] > 1][:10]
    if merge_groups:
        print(f"\n  Sample merge groups:")
        for size, tweets, clique in merge_groups:
            names = [clusters[idx]["rep_names"][0] for idx in clique]
            print(f"    {names} ({tweets} tweets)")

    return merged_clusters


def name_clusters(clusters, batch_size=100):
    """Have LLM name clusters with 2+ topic groups."""
    client = OpenAI()

    # Only name clusters with multiple topic groups
    to_name = [c for c in clusters if len(c["rep_names"]) >= 2]
    print(f"\nNaming {len(to_name)} multi-topic clusters...")

    # Process in batches
    for batch_start in range(0, len(to_name), batch_size):
        batch_end = min(batch_start + batch_size, len(to_name))
        batch = to_name[batch_start:batch_end]
        print(f"  Naming clusters {batch_start+1}-{batch_end}...")

        # Build prompt
        cluster_texts = []
        for i, cluster in enumerate(batch):
            top_topics = cluster["rep_names"][:15]
            cluster_texts.append(f"{i}. {', '.join(top_topics)}")

        prompt = "\n".join(cluster_texts)

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You name topic clusters. For each cluster, provide a short name (2-4 words) that captures the common theme. Output only JSON."
                },
                {
                    "role": "user",
                    "content": f"""Name each cluster based on its topics:

{prompt}

Respond in JSON:
{{
  "names": [
    {{"id": 0, "name": "Category Name"}},
    ...
  ]
}}"""
                }
            ],
            response_format={"type": "json_object"},
        )

        result = json.loads(response.choices[0].message.content)

        # Apply names
        name_map = {n["id"]: n["name"] for n in result.get("names", [])}
        for i, cluster in enumerate(batch):
            cluster["name"] = name_map.get(i, cluster["rep_names"][0])

    # Singletons get their topic as the name
    for cluster in clusters:
        if "name" not in cluster:
            cluster["name"] = cluster["rep_names"][0]

    return clusters


def build_output_format(clusters, topic_to_group, tweet_topics, topic_counts):
    """Build output in format expected by semantic_06_analyze_trends.py."""

    # Build topic -> category mapping
    # First, map group rep -> category name
    group_to_category = {}
    for cluster in clusters:
        cat_name = cluster["name"]
        for topic in cluster["all_topics"]:
            group_to_category[topic] = cat_name

    # topic_to_category maps original topic -> category
    topic_to_category = {}
    for topic in topic_to_group:
        group_rep = topic_to_group[topic]
        topic_to_category[topic] = group_to_category.get(group_rep, group_rep)

    # Build cluster list in expected format
    formatted_clusters = []
    for cluster in clusters:
        topics_with_counts = [(t, topic_counts.get(t, 0)) for t in cluster["all_topics"]]
        topics_with_counts.sort(key=lambda x: -x[1])
        formatted_clusters.append({
            "name": cluster["name"],
            "topics": topics_with_counts,
            "size": len(cluster["all_topics"]),
            "total_tweets": cluster["total_tweets"],
        })

    # Map tweets to categories
    tweet_categories = {}
    for tweet_id, topics in tweet_topics.items():
        cats = set()
        for topic in topics:
            cat = topic_to_category.get(topic)
            if cat:
                cats.add(cat)
        tweet_categories[tweet_id] = list(cats)

    return formatted_clusters, tweet_categories, topic_to_category


def print_summary(clusters):
    """Print cluster summary."""
    print("\n" + "=" * 70)
    print("CLUSTER SUMMARY")
    print("=" * 70)

    multi_topic = [c for c in clusters if c["size"] > 1]
    singletons = [c for c in clusters if c["size"] == 1]

    print(f"\nTotal clusters: {len(clusters):,}")
    print(f"  Multi-topic clusters: {len(multi_topic):,}")
    print(f"  Singletons: {len(singletons):,}")

    # Coverage stats
    total_tweets = sum(c["total_tweets"] for c in clusters)
    top10 = sum(c["total_tweets"] for c in clusters[:10]) / total_tweets * 100
    top25 = sum(c["total_tweets"] for c in clusters[:25]) / total_tweets * 100
    top50 = sum(c["total_tweets"] for c in clusters[:50]) / total_tweets * 100
    top100 = sum(c["total_tweets"] for c in clusters[:100]) / total_tweets * 100

    print(f"\nTweet coverage:")
    print(f"  Top 10 clusters: {top10:.1f}%")
    print(f"  Top 25 clusters: {top25:.1f}%")
    print(f"  Top 50 clusters: {top50:.1f}%")
    print(f"  Top 100 clusters: {top100:.1f}%")

    # Top clusters
    print("\n" + "-" * 70)
    print("TOP 30 CLUSTERS BY TWEET COUNT")
    print("-" * 70)

    for cluster in clusters[:30]:
        name = cluster["name"]
        size = cluster["size"]
        tweets = cluster["total_tweets"]
        top3 = [t for t, _ in cluster["topics"][:3]]

        if size == 1:
            print(f"  {tweets:4d} tweets  {name}")
        else:
            print(f"  {tweets:4d} tweets  {name} ({size} topics)")
            print(f"           e.g.: {', '.join(top3)}")


def main():
    print("=" * 70)
    print("Clique-Based Topic Clustering with Post-Merge")
    print("=" * 70)

    # Load data
    embeddings, topics, topic_counts, tweet_topics = load_data()
    print(f"\nLoaded {len(topics)} topics")

    # Stage 1: Collapse near-duplicates
    group_reps, topic_to_group = collapse_at_threshold(
        embeddings, topics, topic_counts, COLLAPSE_THRESHOLD
    )

    # Stage 2: Clique-based clustering
    clusters = build_clique_clusters(group_reps, embeddings, CLUSTER_THRESHOLD)

    # Stage 3: Post-merge similar clusters
    clusters = post_merge_clusters(clusters, embeddings, POST_MERGE_THRESHOLD)

    # Name clusters
    clusters = name_clusters(clusters)

    # Build output format
    print("\nBuilding output format...")
    formatted_clusters, tweet_categories, topic_to_category = build_output_format(
        clusters, topic_to_group, tweet_topics, topic_counts
    )
    print(f"  Mapped {len(tweet_categories)} tweets to categories")

    # Print summary
    print_summary(formatted_clusters)

    # Save results
    output = {
        "collapse_threshold": COLLAPSE_THRESHOLD,
        "cluster_threshold": CLUSTER_THRESHOLD,
        "post_merge_threshold": POST_MERGE_THRESHOLD,
        "clusters": formatted_clusters,
        "tweet_categories": tweet_categories,
        "topic_to_category": topic_to_category,
    }

    output_path = OUTPUT_DIR / "topic_clusters_final.json"
    output_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
