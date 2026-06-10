import feedparser
import hashlib
from datetime import datetime
import httpx
from .config import NEWSAPI_KEY
import trafilatura
 
FEEDS = [
    # General EN
    {"url": "http://feeds.bbci.co.uk/news/rss.xml",                          "lang": "en"},
    {"url": "https://feeds.reuters.com/reuters/topNews",                      "lang": "en"},
    {"url": "https://feeds.npr.org/1001/rss.xml",                            "lang": "en"},
    {"url": "https://www.theguardian.com/world/rss",                         "lang": "en"},
    {"url": "https://www.aljazeera.com/xml/rss/all.xml",                     "lang": "en"},
    {"url": "http://rss.cnn.com/rss/edition.rss",                            "lang": "en"},
    {"url": "https://feeds.nbcnews.com/nbcnews/public/news",                 "lang": "en"},
    # Tech
    {"url": "https://hnrss.org/frontpage",                                   "lang": "en"},
    {"url": "https://techcrunch.com/feed/",                                  "lang": "en"},
    {"url": "https://www.theverge.com/rss/index.xml",                        "lang": "en"},
    {"url": "http://feeds.arstechnica.com/arstechnica/index",                "lang": "en"},
    {"url": "https://www.wired.com/feed/rss",                                "lang": "en"},
    # Finance
    {"url": "https://www.cnbc.com/id/100003114/device/rss/rss.html",        "lang": "en"},
    {"url": "http://feeds.marketwatch.com/marketwatch/topstories/",          "lang": "en"},
    # Science
    {"url": "https://www.sciencedaily.com/rss/all.xml",                      "lang": "en"},
    {"url": "https://www.nasa.gov/rss/dyn/breaking_news.rss",                "lang": "en"},
    # Romanian
    {"url": "https://www.digi24.ro/rss",                                     "lang": "ro"},
    {"url": "https://www.g4media.ro/feed",                                   "lang": "ro"},
    {"url": "https://www.hotnews.ro/rss",                                    "lang": "ro"},
    {"url": "https://stirileprotv.ro/rss.xml",                               "lang": "ro"},
    {"url": "https://www.libertatea.ro/rss",                                 "lang": "ro"},
    {"url": "https://adevarul.ro/rss/",                                      "lang": "ro"},
]

def make_article_id(url: str) -> str:
    # same article always gets the same ID
    return hashlib.md5(url.encode()).hexdigest()

def fetch_full_content(url: str) -> str | None:
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    return text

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
 

                full_text = fetch_full_content(url)
                content = full_text if full_text and len(full_text) > 200 else f"{entry.get('title', '')}\n\n{entry.get('summary', '')}"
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