# Oracle AI: back end

An assistant that answers questions from a company's own documents. Staff upload files in the dashboard; visitors ask questions in a chat box on the company website; the team sees what people ask.

- **Search:** Cohere `embed-v4.0` turns documents and questions into vectors, stored in Postgres with pgvector. Cohere `rerank-v3.5` picks the best matches.
- **Answers:** Google Gemini (`gemini-3.1-flash-lite`) through the official Gemini API writes the reply from the matching passages, in the language the visitor used. An OpenRouter model can be configured as an optional backup.
- **Chat widget:** the front end serves a one-line `embed.js` that puts this assistant on any website.
- **API:** FastAPI, SQLAlchemy, JWT sign-in with roles.

Live demo: https://oracle-ai-demo.vercel.app (the dashboard demo is read-only). See the widget on a sample website at https://oracle-ai-demo.vercel.app/website-demo. Front-end code: https://github.com/Jaefer-Kemal/oracle-ai-frontend.

The demo is for a made-up company, Example Trading PLC, with 17 sample documents. It runs on free hosting that sleeps when idle, so the first answer can take up to a minute.

## How a question is answered

1. If the visitor's message depends on earlier messages or isn't in English, the model rewrites it as a short standalone English search query.
2. Cohere embeds the query; Postgres returns the 12 closest passages; Cohere reranks them and keeps up to 4.
3. Gemini writes the answer using only those passages, plus up to three follow-up questions.
4. The question, answer and passages used are saved to the conversation.

## Roles

| Role | Can do |
|---|---|
| `admin` | Everything: upload, delete, settings, all conversations |
| `viewer` | Read-only demo: sees documents, settings and sample conversations only. `POST /auth/demo` returns a one-hour viewer token. |

## Protection

- CORS allows only the origins in `ALLOWED_ORIGINS`.
- Refresh token in an `HttpOnly`, `Secure`, `SameSite=None` cookie limited to `/auth`.
- Startup refuses to run in production without strong JWT secrets, an admin password (10+ characters) and the API keys.
- Public chat limits per visitor (per minute and per day) and a global daily cap, so the demo can't run up AI costs. Sign-in attempts are limited per address and per account.
- Uploads: PDF, DOCX, TXT or MD only, 10 MB maximum, read in pieces.
- Visitors can't mark chats as internal, can't write into sample conversations, and can't inject fake chat history: history is always read from the database.
- Errors return a plain message without internal details.

## Run locally

Requires Python 3.11+ and Postgres with the `vector` extension.

```bash
cp .env.example .env        # fill in the values
pip install -r requirements-dev.txt
uvicorn main:app --reload
python seed_demo.py         # optional: sample company documents and conversations
```

API docs: http://localhost:8000/docs

## Tests

```bash
TEST_DATABASE_URL=postgresql://postgres@localhost:5432/oracle_test pytest -q
```

The tests use a real Postgres database and fake Cohere and model responses, so they need no API keys.

## Deploy on Render (free)

1. Create a free Postgres database on [Neon](https://neon.tech) and copy its connection string.
2. In Render, choose **New > Blueprint** and select this repository. `render.yaml` creates the service.
3. Fill in the secret values Render asks for (`DATABASE_URL`, `ALLOWED_ORIGINS`, admin account, `COHERE_API_KEY`, `GOOGLE_API_KEY`).
4. Set `SEED_DEMO_ON_START=true` to load the sample documents and conversations on start (files already loaded are skipped), or run `python seed_demo.py` yourself.

All AI calls go through the providers' official APIs with your own keys.

Free Render services sleep after 15 minutes without traffic and take about a minute to wake.

## License

MIT
