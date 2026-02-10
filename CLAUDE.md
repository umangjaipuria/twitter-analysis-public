# Twitter Archive Overview

## Folder Structure

```
twitter-archive-data/              # Raw archive (gitignored)
├── Your archive.html              # Interactive browser viewer (desktop only)
├── assets/                        # UI resources for HTML viewer
│   ├── images/                    # Icons, twemoji library
│   ├── js/                        # JavaScript bundles
│   └── fonts/                     # Font files
└── data/                          # JS data files + media folders
    ├── *.js                       # Data files (see below)
    ├── README.txt                 # Official data dictionary
    └── *_media/                   # Media folders
```

## Data Format

All `.js` files use this pattern:
```javascript
window.YTD.{dataType}.part0 = [
  { "{dataType}": { /* fields */ } }
]
```

## Key Data Files

### Content (Tweets & Messages)
| File | Description |
|------|-------------|
| `tweets.js` | All tweets with full metadata |
| `direct-messages.js` | 1-to-1 DM conversations |
| `direct-messages-group.js` | Group DM conversations |
| `like.js` | Liked tweets |
| `grok-chat-item.js` | Grok AI conversations |
| `moment.js` | Created moments/collections |

### Social Graph
| File | Description |
|------|-------------|
| `follower.js` | Accounts following you |
| `following.js` | Accounts you follow |
| `block.js` | Blocked accounts |
| `mute.js` | Muted accounts |

### Account & Profile
| File | Description |
|------|-------------|
| `account.js` | Email, username, account ID, creation date |
| `ip-audit.js` | Login history with IP addresses |
| `contact.js` | Imported contacts |
| `personalization.js` | Inferred interests, demographics |

### Advertising Data
| File | Description |
|------|-------------|
| `ad-engagements.js` | Ads you interacted with |
| `ad-impressions.js` | Ads shown to you |
| `ad-online-conversions-*.js` | Conversion tracking |

## Media Folders

| Folder | Description |
|--------|-------------|
| `tweets_media/` | Images/videos from tweets |
| `direct_messages_group_media/` | Group DM media |
| `direct_messages_media/` | DM media |
| `grok_chat_media/` | Grok conversation media |
| `profile_media/` | Profile/banner images |

Media filenames: `{tweet-id}-{filename}.{ext}`

## Working with This Archive

### Reading Data in JavaScript/Node.js
```javascript
const fs = require('fs');
const content = fs.readFileSync('twitter-archive-data/data/tweets.js', 'utf8');
// Remove the window.YTD assignment wrapper
const jsonStr = content.replace(/^window\.YTD\.\w+\.part0 = /, '');
const tweets = JSON.parse(jsonStr);
```

### Reading Data in Python
```python
import json
import re

with open('twitter-archive-data/data/tweets.js', 'r') as f:
    content = f.read()
# Remove JavaScript wrapper
json_str = re.sub(r'^window\.YTD\.\w+\.part0 = ', '', content)
tweets = json.loads(json_str)
```

## Analysis Plans

| Plan | Description |
|------|-------------|
| [PLAN_PREP.md](PLAN_PREP.md) | **Run first.** Parse files, check URL liveness, fetch content |
| [PLAN_TEMPORAL.md](PLAN_TEMPORAL.md) | Activity patterns, time-of-day, client usage, engagement trends |
| [PLAN_SOCIAL.md](PLAN_SOCIAL.md) | Mention networks, reply patterns, quote tweets, social circle evolution |
| [PLAN_SEMANTIC.md](PLAN_SEMANTIC.md) | Topic clustering, domain analysis, named entity recognition |

## Notes

- HTML viewer only works on desktop browsers and for archives < 50GB
- Deleted tweets retained ~14 days only
- Media files not shown in HTML viewer (access via filesystem)
- All data is plaintext JSON (no encryption)
- **Likes don't include author info** - only tweet text and ID
- **Following/follower lists have IDs only** - no usernames
- See `twitter-archive-data/data/README.txt` for complete field documentation
