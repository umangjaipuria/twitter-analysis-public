# Tweet Clustering Analysis: What We Tried and Learned

## Goal

Discover what topics/themes appear across years of tweets and how they changed over time.

## Approach 1: K-Means on Embeddings

### Method
1. Generated 3072-dimensional embeddings for each tweet using OpenAI's `text-embedding-3-large`
2. Applied K-means clustering with k=15 (arbitrarily chosen)
3. Used TF-IDF to extract keywords for each cluster

### Results
- Clusters were created, but keyword extraction failed badly
- Top keywords were generic words: "what", "not", "all", "how", "there", "people"
- Even with extensive stopword filtering, no meaningful topic labels emerged

### Why It Failed
- **TF-IDF doesn't work well on short, conversational text**: Tweets lack the formal vocabulary that TF-IDF relies on
- **Topics are implicit**: A tweet about AI might not contain the word "AI"
- **Writing style dominates**: The way tweets are written is more consistent than their topics

---

## Approach 2: Optimal K Analysis (Elbow + Silhouette)

### Method
Tested K-means with k = 5, 8, 10, 12, 15, 18, 20, 25, 30 and measured:
- **Inertia** (within-cluster sum of squares) - lower is tighter clusters
- **Silhouette score** - measures cluster separation (-1 to 1, higher is better)

### Results
```
k= 5: silhouette=0.014
k= 8: silhouette=0.011
k=10: silhouette=0.012
k=15: silhouette=0.011
k=20: silhouette=0.008
k=30: silhouette=0.009
```

### Interpretation
- Silhouette scores are essentially zero (good structure would be 0.5+)
- No clear elbow in the inertia plot
- **Conclusion**: The data does not have natural cluster structure

---

## Approach 3: HDBSCAN (Density-Based Clustering)

### Method
HDBSCAN finds clusters based on density, automatically determines the number of clusters, and can mark points as "noise" (not belonging to any cluster).

Tried multiple configurations:
- PCA reduction to 50, 100, 200 dimensions
- min_cluster_size: 50, 100, 200
- min_samples: 10, 20, 50

### Results
| Config | Clusters | Noise |
|--------|----------|-------|
| PCA(50), min=200 | 0 | 100% |
| PCA(100), min=100 | 0 | 100% |
| PCA(100), min=50 | 2 | 94.8% |
| PCA(200), min=100 | 0 | 100% |
| Full 3072-dim | 2 | 97.4% |

### Interpretation
- Best case: 2 clusters containing only 5% of tweets
- HDBSCAN is telling us there are no dense regions in the embedding space
- **Conclusion**: Tweets form a continuous distribution, not distinct topic clusters

---

## Why Traditional Topic Modeling Fails on This Data

### 1. Conversational Language
Tweets are informal, using slang, abbreviations, and context-dependent references. Traditional topic modeling expects more formal vocabulary.

### 2. Short Text
With ~280 characters max, there's not enough signal per document. Topic models work better on longer documents.

### 3. Topic Blending
Real conversations blend topics: "Just saw an amazing AI demo at the startup meetup in SF - reminds me of that Black Mirror episode" touches tech, startups, location, and entertainment simultaneously.

### 4. Style Consistency
A person's writing style may be more consistent than their topics, causing the embedding space to cluster by style rather than content.

### 5. Temporal Drift
Language and topics shift over many years. Tweets from different eras may cluster by time period rather than topic.

---

## Alternative Approaches (Not Yet Implemented)

### 1. LLM-Based Theme Discovery
- Sample 200-300 tweets spread across years
- Send to GPT-4: "What are the major recurring themes in these tweets?"
- Get natural language descriptions of interests
- Optionally use those themes to classify all tweets via embedding similarity

**Pros**: Leverages LLM's ability to understand context and nuance
**Cons**: Requires API calls, may miss rare topics

### 2. Supervised Classification
- Define expected topics manually: "tech", "movies", "travel", "personal", "work"
- Create a few example tweets per topic
- Classify all tweets by embedding similarity to examples

**Pros**: Guarantees interpretable categories
**Cons**: May miss unexpected topics, requires manual setup

### 3. Semantic Search Interface
- Instead of pre-clustering, let user query: "Find tweets about startups"
- Use embedding similarity to find relevant tweets
- Analyze those tweets specifically

**Pros**: Flexible, user-driven
**Cons**: Doesn't provide overview of all topics

### 4. Temporal Centroid Analysis
- Compute average embedding per year
- Track how the centroid moves through embedding space
- Identify which dimensions change most

**Pros**: Shows drift over time without requiring clusters
**Cons**: Hard to interpret what dimensions mean

---

## Conclusion

The tweet embeddings do not exhibit natural cluster structure. This is not a failure of the algorithms - it's a genuine characteristic of the data. Tweets are topically continuous rather than discrete.

**Recommended next step**: LLM-based theme discovery, which bypasses clustering entirely and lets GPT-4 read and summarize the content directly.
