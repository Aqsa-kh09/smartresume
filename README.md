
# SmartResume AI

Paste a resume and a job description, get a fit score, a keyword-match score, key gaps, and
rewritten resume bullets — powered by a lightweight TF-IDF match + Claude.

## Project structure
```
smartresume/
├── main.py            # FastAPI backend (API + serves the frontend)
├── static/index.html  # Frontend (single page, no build step)
├── requirements.txt
├── Dockerfile
├── .env.example
```

## 1. Run it locally

```bash
cd smartresume
python3 -m venv venv && source venv/bin/activate      # optional but recommended
pip install -r requirements.txt

export ANTHROPIC_API_KEY=sk-ant-...                    # get one at console.anthropic.com
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** — paste a resume and job description and click "Analyze Fit".

## 2. Deploy it for free (Render.com — recommended, ~5 minutes)

Your capstone needs a public URL, not just local code. Render's free tier is the fastest way there.

1. **Push this folder to a GitHub repo** (public or private both work).
   ```bash
   git init
   git add .
   git commit -m "SmartResume AI"
   git branch -M main
   git remote add origin https://github.com/<you>/smartresume.git
   git push -u origin main
   ```
2. Go to **[render.com](https://render.com)** → sign up/log in with GitHub.
3. Click **New +** → **Web Service** → select your `smartresume` repo.
4. Render auto-detects the `Dockerfile` — leave the build settings as-is (or, if it asks manually):
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Under **Environment Variables**, add:
   - `ANTHROPIC_API_KEY` = your key
6. Click **Create Web Service**. Render builds and deploys automatically.
7. When it's live, Render gives you a public URL like `https://smartresume-ai.onrender.com` — that's what you submit.

> Free tier note: the service spins down after inactivity and takes ~30s to wake on the first
> request. That's expected and fine for grading — just mention it if a reviewer hits a cold start.

### Alternative: Hugging Face Spaces (also free, Docker-based)
1. Create a new Space → SDK: **Docker**.
2. Upload all files in this folder (or push via `git`, HF Spaces are git repos).
3. In **Settings → Repository secrets**, add `ANTHROPIC_API_KEY`.
4. The Space builds your `Dockerfile` automatically and gives you a public URL.

## 3. Swapping the LLM provider
All model-calling logic lives in `call_llm()` in `main.py`. To use OpenAI instead of Claude,
replace the `anthropic.Anthropic(...)` client and the `client.messages.create(...)` call with the
equivalent OpenAI SDK call — the rest of the app (scoring, JSON shape, frontend) doesn't change.

## 4. What to say in your proposal write-up
- **Matching:** TF-IDF cosine similarity (scikit-learn) gives a fast, explainable keyword-overlap score.
- **Generation:** Claude (claude-sonnet-4-5) takes both texts + the match score and returns a
  structured fit score, strengths, gaps, and rewritten bullets as JSON.
- **Serving:** FastAPI serves both the API and the static frontend from one process — one
  deployable service, no separate frontend host needed.

