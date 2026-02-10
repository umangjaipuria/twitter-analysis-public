# Data Preparation Plan

## Overview
One-time preprocessing to prepare archive data for all analyses. Run this before temporal, social, or semantic analysis.

## Input
- `twitter-archive-data/data/tweets.js` - All tweets
- `twitter-archive-data/data/like.js` - All likes
- `twitter-archive-data/data/following.js`, `twitter-archive-data/data/follower.js` - social graph

## Output
Cleaned, enriched data files ready for analysis:
- `output/prep/tweets.json` - Parsed tweets with cleaned timestamps
- `output/prep/urls.json` - All URLs with liveness status and fetched content

---

## Step 1: Parse Archive Files

Convert JavaScript wrapper format to clean JSON.

**Input format:**
```javascript
window.YTD.tweets.part0 = [ { "tweet": { ... } }, ... ]
```

**Tasks:**
- Strip `window.YTD.*.part0 = ` prefix
- Parse JSON
- Extract inner objects (e.g., `tweet.tweet` → `tweet`)

**Files to parse:**
- `tweets.js` → `output/prep/tweets.json`
- `like.js` → `output/prep/likes.json`
- `following.js` → `output/prep/following.json`
- `follower.js` → `output/prep/followers.json`

---

## Step 2: Clean Timestamps

Twitter uses non-standard date format: `"Thu Mar 21 20:50:14 +0000 2006"`

**Tasks:**
- Parse to ISO 8601 format
- Add extracted fields: `year`, `month`, `day`, `hour`, `day_of_week`
- All timestamps are UTC

---

## Step 3: Extract and Classify URLs

**From tweets:**
- Extract `entities.urls[].expanded_url`
- Also extract from `entities.media[].expanded_url` if present

**Classification:**
| Type | Pattern | Action |
|------|---------|--------|
| Twitter/X | `x.com/*` or `twitter.com/*` | Extract quoted username for social analysis |
| External | Everything else | Check liveness, fetch content |

**Quote tweet extraction:**
- Parse URL path: `x.com/{username}/status/{id}`
- Store `quoted_username` and `quoted_tweet_id`

---

## Step 4: URL Liveness Check

For external URLs only (~2,500).

**Method:**
- HTTP HEAD request (no body)
- Follow redirects (resolves shorteners)
- Timeout: 10s

**Output per URL:**
- `original_url` - From archive
- `final_url` - After redirects
- `final_domain` - Extracted domain
- `status_code` - 200, 404, etc.
- `is_alive` - Boolean

**Rate limiting:**
- 200ms delay between requests
- ~10 minutes total for 2,500 URLs

---

## Step 5: Fetch Content (Alive URLs Only)

Only for URLs that passed liveness check.

**Method:**
- Jina Reader: `https://r.jina.ai/{url}`
- Headers: `x-timeout: 20`, `x-respond-with: markdown`
- Use free API key (100 RPM vs 20 RPM without) - add `JINA_API_KEY` to `.env`

**Output per URL:**
- `title` - Extracted from markdown
- `description` - First paragraph or meta description
- `content_snippet` - First ~500 chars

**Rate limiting:**
- Jina free tier with API key: 100 RPM max
- Use 50 RPM (2s delay) for safety buffer
- Exponential backoff on failures

**Expected:**
- If 20% of URLs alive → ~500 fetches
- At 2s each → ~17 minutes

---

## Output Schema

### `output/prep/tweets.json`
```json
{
  "id": "123...",
  "full_text": "...",
  "created_at": "2024-01-15T01:42:48Z",
  "year": 2024,
  "month": 1,
  "day_of_week": "Monday",
  "hour": 1,
  "favorite_count": 5,
  "retweet_count": 2,
  "is_reply": true,
  "in_reply_to_screen_name": "someone",
  "mentions": ["user1", "user2"],
  "hashtags": ["tech"],
  "urls": ["https://example.com"],
  "quoted_username": "elonmusk",  // if quote tweet
  "quoted_tweet_id": "456..."     // if quote tweet
}
```

### `output/prep/urls.json`
```json
{
  "original_url": "http://bit.ly/abc123",
  "final_url": "https://example.com/article",
  "final_domain": "example.com",
  "status_code": 200,
  "is_alive": true,
  "title": "Article Title",
  "content_snippet": "First 500 chars..."
}
```

---

## Dependencies
```bash
uv add httpx python-dotenv
```

## Estimated Time
| Step | Time |
|------|------|
| Parse files | <1 min |
| URL liveness check | ~10 min |
| Content fetch (Jina) | ~17 min |
| **Total** | ~30 min |

---

## Recovery & Checkpointing

Broken runs should be recoverable without starting from scratch.

### Strategy: Incremental saves

**URL liveness check:**
- Save results to `output/prep/urls_liveness.jsonl` (append-only, one JSON per line)
- On restart: load existing file, build set of already-checked URLs, skip those
- Final step: convert JSONL → `output/prep/urls.json`

**Jina content fetch:**
- Save results to `output/prep/urls_content.jsonl` (append-only)
- On restart: load existing, skip already-fetched URLs
- Only fetch URLs that passed liveness AND aren't already fetched

### File structure during run
```
output/prep/
├── urls_liveness.jsonl    # Append-only during liveness check
├── urls_content.jsonl     # Append-only during Jina fetch
├── tweets.json            # Written once (fast, no recovery needed)
├── likes.json             # Written once
└── ... (final outputs after consolidation)
```

### Recovery flow
1. Check what checkpoint files exist
2. Load already-processed items into memory
3. Filter out completed items from work queue
4. Resume from where we left off

## Notes
- All prep outputs go in `output/prep/` directory
- JSONL format for incremental writes (no need to rewrite whole file)
- Safe to Ctrl+C and restart anytime
