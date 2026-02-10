# Temporal Analysis Plan

## Prerequisites
Run [PLAN_PREP.md](PLAN_PREP.md) first to generate `output/prep/tweets.json`.

## Overview
Analyze tweeting patterns over time.

## Input
- `output/prep/tweets.json` - Parsed tweets with cleaned timestamps

---

## Analyses

### 1. Activity Over Time
- Tweets per year (line chart)
- Tweets per month (heatmap or area chart)
- Cumulative tweets (running total)
- Longest streaks and gaps

### 2. Time-of-Day Patterns
- Hour distribution (0-23 histogram)
- Day of week distribution
- Hour × Day heatmap
- Weekend vs weekday comparison
- Sleep schedule inference (quiet hours)

### 3. Engagement Trends
- Average likes per tweet by year
- Average retweets per tweet by year
- Best performing periods
- Correlation with time of day

### 4. Behavioral Shifts
- Tweet length over time
- Reply ratio over time (conversational vs broadcast)
- Media usage over time

---

## Output
- `src/analyze_temporal.py`
- Charts (PNG)
- Summary statistics (JSON)

## Dependencies
```bash
uv add pandas matplotlib seaborn
```
