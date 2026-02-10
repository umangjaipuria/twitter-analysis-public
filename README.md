# Twitter Archive Analysis

Analyze your Twitter/X archive to understand your activity patterns, social connections, and how your interests evolved over time.

## What This Does

Three analysis pipelines that process your Twitter archive:

| Analysis | Script | What You Learn |
|----------|--------|----------------|
| **Temporal** | `src/analyze_temporal.py` | Activity patterns, time-of-day habits, client usage, engagement trends |
| **Social** | `src/analyze_social.py` | Who you mention/reply to, quote tweet patterns, social circle evolution |
| **Semantic** | `src/semantic_*.py` | What topics you tweet about, how interests shifted over years |

## Project Structure

```
├── twitter-archive-data/           # Raw Twitter archive (gitignored, see below)
│   ├── data/                       # JS data files + media folders
│   ├── assets/                     # Viewer UI resources
│   └── Your archive.html           # Interactive browser viewer
├── src/
│   ├── prep_data.py                # Parse archive, check URLs, fetch content
│   ├── analyze_temporal.py         # Activity and engagement analysis
│   ├── analyze_social.py           # Mentions, replies, social graph
│   ├── semantic_01_label_tweets.py # LLM topic labeling (expensive)
│   ├── semantic_02_normalize_topics.py # Clean up topic labels
│   ├── semantic_03_embed_topics.py # Generate topic embeddings
│   ├── semantic_04_analyze_thresholds.py # Explore clustering thresholds
│   ├── semantic_05_cluster_topics.py # Three-stage topic clustering
│   └── semantic_06_analyze_trends.py # Category trends and visualizations
├── output/                         # All generated data (gitignored)
│   ├── prep/                       # Parsed archive data
│   ├── temporal/                   # Activity analysis results
│   ├── social/                     # Social analysis results
│   └── semantic/                   # Topic analysis results
└── PLAN_*.md                       # Detailed documentation for each pipeline
```

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- OpenAI API key (for semantic analysis)

### Install uv

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with Homebrew
brew install uv
```

### Install Dependencies

```bash
# Clone/download this repo, then:
cd twitter-archive-analysis

# Install all dependencies
uv sync
```

### Add Your Twitter Archive

Download your archive from Twitter/X and extract it into `twitter-archive-data/`:

```bash
mkdir twitter-archive-data
# Extract your archive so that data/, assets/, and "Your archive.html" are inside it
```

### Configure API Keys

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=sk-...
JINA_API_KEY=jina_...  # Optional, for URL content fetching
```

## Running the Analysis

### Step 1: Prepare Data

First, parse your Twitter archive:

```bash
uv run python src/prep_data.py
```

This creates `output/prep/tweets.json` and checks URL liveness.

### Step 2: Run Analyses

**Temporal Analysis** (activity patterns):
```bash
uv run python src/analyze_temporal.py
```

**Social Analysis** (mentions, replies):
```bash
uv run python src/analyze_social.py
```

**Semantic Analysis** (topics and interests):
```bash
# Step 1: Label tweets with topics (uses OpenAI, ~$0.20)
uv run python src/semantic_01_label_tweets.py

# Step 2: Normalize topic labels
uv run python src/semantic_02_normalize_topics.py

# Step 3: Generate embeddings
uv run python src/semantic_03_embed_topics.py

# Step 4: Explore clustering thresholds (see below)
uv run python src/semantic_04_analyze_thresholds.py

# Step 5: Cluster topics (edit thresholds in script if needed)
uv run python src/semantic_05_cluster_topics.py

# Step 6: Analyze trends
uv run python src/semantic_06_analyze_trends.py
```

**Tuning clustering thresholds (Step 4):**
The clustering in step 5 uses three stages, each with a similarity threshold:

| Stage | Default | What it does |
|-------|---------|-------------|
| 1. Collapse | 0.9 | Merges near-duplicates (e.g., "AI" and "ai"). Rarely needs changing. |
| 2. Cluster | 0.45 | Groups related topics into clusters using clique-based matching. **This is the main one to tune.** |
| 3. Post-merge | 0.65 | Merges clusters whose top topics are similar. |

Step 4 prints a comparison table across several stage 2 thresholds showing cluster count, how many are multi-topic vs singletons, and what % of tweets the top N clusters cover. Look at the numbers first:
- **Too many singletons** → threshold is too high, lower it to merge more
- **Top 25 clusters covering 50-70% of tweets** is a reasonable target

Then read the sample clusters that step 4 prints (top 5 + random 15 multi-topic clusters). This is the most important check:
- **Do the topics in each cluster actually belong together?** If you see unrelated topics merged (e.g., "cooking" and "cryptocurrency"), the threshold is too low.
- **Are obviously related topics stuck in separate clusters?** If "machine learning" and "deep learning" aren't together, the threshold is too high.

The defaults were tuned for one specific archive and may not work well for yours. Review the step 4 output and edit the constants at the top of `src/semantic_05_cluster_topics.py` before running step 5.

## Output

Results are saved to `output/` with PNG visualizations and JSON data files.

### Semantic Analysis Output

- `category_bar_top50.png` - Top 50 categories by tweet count
- `category_heatmap.png` - Category prevalence by year
- `category_trends.png` - Top 12 category trend lines
- `category_by_year.png` - Top 10 categories per year (stacked)
- `category_distribution.png` - Coverage and distribution stats

## Documentation

See the `PLAN_*.md` files for detailed documentation:

- [PLAN_PREP.md](PLAN_PREP.md) - Data preparation pipeline
- [PLAN_TEMPORAL.md](PLAN_TEMPORAL.md) - Temporal analysis details
- [PLAN_SOCIAL.md](PLAN_SOCIAL.md) - Social analysis details
- [PLAN_SEMANTIC.md](PLAN_SEMANTIC.md) - Semantic analysis details

## Notes

- The semantic labeling step (`semantic_01`) calls OpenAI and costs ~$0.15-0.20. The output is cached in `output/semantic/topic_labeling_results.json` - don't delete this file.
- The clustering thresholds in `semantic_05` were tuned for a specific archive and may not work well for yours. Run `semantic_04` to explore thresholds and adjust accordingly. See [PLAN_SEMANTIC.md](PLAN_SEMANTIC.md) for details on the three-stage clustering approach.
- All scripts are idempotent and can be re-run safely.
- Visualizations are saved as PNG files at 150 DPI.
