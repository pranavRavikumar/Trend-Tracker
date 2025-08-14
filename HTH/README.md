TrendTracker 2.0

Production-ready Flask backend with a modern frontend for brand sentiment analysis.

Quick start

1. Create virtual environment (recommended)
   - Windows PowerShell:
     - `python -m venv .venv`
     - `.\\.venv\\Scripts\\Activate.ps1`
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run the server:
   - `python backend/app.py`
4. Open the app:
   - Visit `http://localhost:5000/` in your browser.

Environment variables (create a .env)

Copy `.env.example` to `.env` at the project root and fill in your keys to enable live data (NewsAPI, Twitter, Reddit, YouTube). The backend will load it automatically:

```
cp .env.example .env   # on Windows PowerShell: Copy-Item .env.example .env
```

Environment variables (optional)

Set these in a `.env` file at the project root to enable real API integrations:

```
NEWS_API_KEY=your_newsapi_key
TWITTER_BEARER_TOKEN=your_twitter_v2_bearer
# or legacy fallback
# TWITTER_API_KEY=your_bearer_token

REDDIT_API_CLIENT=your_reddit_app_client_id
REDDIT_API_SECRET=your_reddit_app_secret
REDDIT_USERNAME=your_reddit_username
REDDIT_PASSWORD=your_reddit_password

YOUTUBE_API_KEY=your_youtube_api_key
```

Project structure

- `backend/app.py` - Flask app with endpoints: `/api/sentiment`, `/api/health`, `/api/trending`, `/api/compare`
- `frontend/` - Static frontend (`index.html`, `styles.css`, `script.js`)
- `logs/` - Log files (created on first run)

Notes

- For demo, social data is simulated; NewsAPI can be real if `NEWS_API_KEY` is provided.
- Caching is in-memory for simplicity.
 - Realtime: Trending topics and News support server-sent events streams at `/api/stream/trending` and `/api/stream/news?brand=...`.

