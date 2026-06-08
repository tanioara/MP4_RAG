import feedparser
import hashlib
from datetime import datetime
import httpx
from .config import NEWSAPI_KEY
 
FEEDS = [
    # English
    {"url": "http://feeds.bbci.co.uk/news/rss.xml",        "lang": "en"},
    {"url": "https://feeds.reuters.com/reuters/topNews",    "lang": "en"},
    {"url": "https://hnrss.org/frontpage",                  "lang": "en"},
    # Romanian
    # {"url": "https://www.digi24.ro/rss",                    "lang": "ro"},
    # {"url": "https://www.g4media.ro/feed",                  "lang": "ro"},
    # {"url": "https://www.hotnews.ro/rss",                   "lang": "ro"},
    # {"url": "https://stirileprotv.ro/rss.xml",              "lang": "ro"},
]

def make_article_id(url: str) -> str:
    # same article always gets the same ID
    return hashlib.md5(url.encode()).hexdigest()

def fetch_articles() -> list[dict]:
    articles = []
 
    for feed_meta in FEEDS:
        try:
            feed = feedparser.parse(feed_meta["url"])
            source_name = feed.feed.get("title", feed_meta["url"])
 
            for entry in feed.entries:
                url = entry.get("link", "")
                if not url:
                    continue
 
                # Combine title + summary for richer content
                content = f"{entry.get('title', '')}\n\n{entry.get('summary', '')}"
                content = content.strip()
 
                if len(content) < 50:  # skip near-empty entries
                    continue
 
                articles.append({
                    "id":        make_article_id(url),
                    "title":     entry.get("title", ""),
                    "content":   content,
                    "url":       url,
                    "source":    source_name,
                    "lang":      feed_meta["lang"],
                    "published": entry.get("published", datetime.now().isoformat()),
                })
 
        except Exception as e:
            print(f"Failed to fetch {feed_meta['url']}: {e}")
 
    print(f"Fetched {len(articles)} articles from {len(FEEDS)} feeds")
    articles += fetch_newsapi_articles(query="world news", days_back=7)
    return articles


def fetch_newsapi_articles(query: str = "news", days_back: int = 7) -> list[dict]:
    from datetime import datetime, timedelta
    from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": from_date,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "apiKey": NEWSAPI_KEY,
    }

    response = httpx.get(url, params=params)
    data = response.json()

    articles = []
    for item in data.get("articles", []):
        url = item.get("url", "")
        content = f"{item.get('title', '')}\n\n{item.get('description', '')}"
        if not url or len(content) < 50:
            continue
        articles.append({
            "id":        make_article_id(url),
            "title":     item.get("title", ""),
            "content":   content,
            "url":       url,
            "source":    item.get("source", {}).get("name", "NewsAPI"),
            "lang":      "en",
            "published": item.get("publishedAt", datetime.now().isoformat()),
        })

    print(f"[ingestor] NewsAPI fetched {len(articles)} articles")
    return articles