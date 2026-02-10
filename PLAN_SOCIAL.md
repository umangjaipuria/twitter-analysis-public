# Social Patterns Analysis Plan

## Prerequisites
Run [PLAN_PREP.md](PLAN_PREP.md) first to generate:
- `output/prep/tweets.json` - With mentions, replies, and quote tweet info
- `output/prep/likes.json` - Liked tweets

## Overview
Analyze who you interact with and how patterns evolved over time.

## Input
- `output/prep/tweets.json` - Parsed tweets with `mentions`, `in_reply_to_screen_name`, `quoted_username`
- `output/prep/likes.json` - Liked tweets (text only, no author info)

---

## Analyses

### 1. Mention Patterns
- Top 20 all-time mentions (bar chart)
- Mention concentration (% going to top 10)
- Co-mention network (who appears together)

### 2. Reply Patterns
- Top reply recipients
- Reply vs original tweet ratio
- Conversation depth

### 3. Social Circle Evolution
- Top mentions by year/period
- New connections (when did someone enter your mentions?)
- Fading connections (who disappeared?)
- Core vs peripheral (consistent across years)

### 4. Interaction Types
- Reply frequency
- Thread behavior (replying to self)

### 5. Quote Tweet Analysis
URLs pointing to x.com/twitter.com are quote tweets.

- Track who you quote most (from `quoted_username`)
- Quote patterns over time
- Compare: who you mention vs quote vs reply to

### 6. Like Analysis (Limited)
Without author info, we can still analyze:
- Like volume over time
- Liked content themes (NLP on text)
- Like-to-tweet ratio

### 7. Network Visualization (Optional)
- Mention graph (nodes = accounts, edges = frequency)
- Cluster related accounts

---

## Output
- `src/analyze_social.py`
- Mention bar charts
- Timeline plots
- Network graph (optional)
- Top accounts by period (JSON)

## Dependencies
```bash
uv add pandas matplotlib networkx
```
