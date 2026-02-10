# Semantic Analysis Plan

## Prerequisites
Run [PLAN_PREP.md](PLAN_PREP.md) first to generate:
- `output/prep/tweets.json` - Parsed tweets

## Overview
Understand *what* you tweet about and how topics shifted over time.

This plan uses a multi-step approach:
1. **LLM labeling** - Have an LLM assign free-form topics to each tweet
2. **Normalize** - Clean up case, plurals, abbreviations
3. **Embed** - Generate embeddings for topic strings
4. **Cluster** - Three-stage clique-based clustering
5. **Analyze** - Trends and evolution over time

---

## Step 1: Label Tweets with Topics

**Script:** `src/semantic_01_label_tweets.py`

Uses OpenAI Batch API to assign 1-5 free-form topics per tweet.

**What it does:**
- Loads original tweets (excludes replies, quotes, RTs)
- Groups tweets into batches of 10
- Sends to LLM: "Label each tweet with 1-5 topic tags"
- Saves results to `output/semantic/topic_labeling_results.json`

**Cost:** ~$0.15-0.20 (using gpt-5-mini via Batch API)

**Output:**
```json
{
  "tweet_topics": {
    "tweet_id_1": ["AI", "Product Management", "Startups"],
    "tweet_id_2": ["San Francisco", "Food"],
    ...
  }
}
```

⚠️ **This is the expensive step!** The output file should be preserved.

---

## Step 2: Normalize Topics

**Script:** `src/semantic_02_normalize_topics.py`

Cleans up topic labels to reduce duplicates.

**What it does:**
- Case normalization: "Social Media" = "Social media"
- Plural handling: "Startup" → "Startups"
- Abbreviations: "UX" = "User Experience"
- Brand names: preserves "iPhone", "ChatGPT", etc.

**Output:** `output/semantic/topics_normalized.json`

---

## Step 3: Embed Topics

**Script:** `src/semantic_03_embed_topics.py`

Generates embeddings for all unique topic strings.

**What it does:**
- Loads normalized topics
- Embeds using OpenAI `text-embedding-3-large` (3072 dimensions)
- Saves embeddings and topic list

**Output:**
- `output/semantic/topics_normalized_embeddings.npy`
- `output/semantic/topics_normalized_list.json`

---

## Step 4: Analyze Thresholds (Optional)

**Script:** `src/semantic_04_analyze_thresholds.py`

Helps explore similarity thresholds if you want to tune clustering.

**What it does:**
- Computes pairwise similarities between topic embeddings
- Tests various thresholds
- Shows sample clusters at each threshold

The default thresholds in Step 5 were chosen based on this analysis.

---

## Step 5: Cluster Topics

**Script:** `src/semantic_05_cluster_topics.py`

Three-stage clique-based clustering approach:

| Stage | Threshold | Method | Purpose |
|-------|-----------|--------|---------|
| 1 | 0.9 | Connected components | Collapse near-duplicates |
| 2 | 0.45 | Clique-based | Main clustering |
| 3 | 0.65 | Clique-based post-merge | Merge related clusters |

**Why clique-based?**
Connected components cause "chaining" where A→B→C merges even if A and C aren't similar. Clique-based clustering requires ALL pairs in a group to be above threshold, avoiding bad merges.

**What it does:**
- Stage 1: Collapses "Machine Learning" and "machine learning"
- Stage 2: Groups related topics into clusters
- Stage 3: Merges clusters whose top representatives are similar
- Has LLM name multi-topic clusters
- Maps tweets to final categories

**Output:** `output/semantic/topic_clusters_final.json`

---

## Step 6: Analyze Trends

**Script:** `src/semantic_06_analyze_trends.py`

Analyzes how your interests evolved over time.

**What it does:**
- Category distribution by year
- Rising vs declining topics
- Era comparisons (Early Twitter, Growth, AI Era, etc.)
- Generates visualization charts

**Output:**
- Console summary with top categories, trends, insights
- `output/semantic/category_bar_top50.png` - Top 50 categories
- `output/semantic/category_heatmap.png` - Category % by year heatmap
- `output/semantic/category_trends.png` - Top 12 category trend lines
- `output/semantic/category_by_year.png` - Top 10 per year stacked columns
- `output/semantic/category_distribution.png` - Coverage and distribution stats

---

## Quick Start

```bash
# Step 1: Label tweets (expensive, only run once)
uv run python src/semantic_01_label_tweets.py

# Step 2: Normalize topics
uv run python src/semantic_02_normalize_topics.py

# Step 3: Embed topics
uv run python src/semantic_03_embed_topics.py

# Step 4: (Optional) Explore thresholds
uv run python src/semantic_04_analyze_thresholds.py

# Step 5: Cluster topics
uv run python src/semantic_05_cluster_topics.py

# Step 6: Analyze trends
uv run python src/semantic_06_analyze_trends.py
```

---

## Why This Approach?

### What We Tried (and Failed)

1. **K-means on tweet embeddings** - Silhouette score ~0.01 (no structure)
2. **HDBSCAN** - 95%+ noise, 0-2 clusters
3. **TF-IDF keywords** - Extracted garbage: "what", "not", "all"
4. **LLM bulk categorization** - Model refused or hallucinated
5. **Connected components clustering** - Chaining problem merged unrelated topics

### Why This Works

- **LLM labeling** captures semantic meaning humans understand
- **Embedding topics** (not tweets) clusters explicit labels like "AI", "Machine Learning"
- **Clique-based clustering** requires all pairs to be similar, avoiding chaining
- **Three-stage approach** balances duplicate collapse, clustering, and post-merge

### Key Files to Preserve

| File | Why |
|------|-----|
| `topic_labeling_results.json` | Expensive LLM step - never regenerate |
| `topics_normalized.json` | Derived from above |
| `topics_normalized_embeddings.npy` | Cheap to regenerate but saves time |
| `topic_clusters_final.json` | Final output with named clusters |

---

## Dependencies

```bash
uv add numpy scikit-learn networkx openai python-dotenv matplotlib
```
