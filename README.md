# RouteProof

RouteProof is a local FastAPI gateway for text chat. It accepts a prompt, calls one configured OpenAI-compatible model, and records request metadata in SQLite.

## Run the local demo

From this folder in PowerShell, using Python 3.11 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app
```

Open [the interactive API docs](http://127.0.0.1:8000/docs), expand `POST /v1/chat`, click **Try it out**, and send `{"prompt":"Hello"}`. You can also use PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat `
  -ContentType application/json -Body '{"prompt":"Hello"}'
```

The default demo returns a fixed reply from `demo` and makes no external calls. A successful chat includes an answer, request ID, model, input and output token counts, and estimated USD cost. `GET /health` checks that the server is running.

## Connect a model provider

Copy `.env.example` to `.env`. Set `ROUTEPROOF_MODE=live` and fill in `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY`. The sample URL is for Groq. Choose a model from the [provider's model list](https://console.groq.com/docs/models). Use your provider's API base URL, excluding `/chat/completions`.

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --env-file .env
```

Set both USD prices per million tokens to estimate cost, or leave both blank. The estimate multiplies each reported token count by the configured rate for that token type and divides the sum by one million. The API returns the estimate as a decimal string. Missing usage or pricing leaves cost `null`. Live requests can incur provider charges. Keep the gateway bound to localhost during development. It has no client authentication.

## Inspect the request log

The `chat_requests` table in `routeproof.sqlite3` records request IDs, timestamps, models, token counts, estimated cost, latency before the SQLite write, and gateway and provider status codes. It includes rejected chat requests and provider failures. Prompts, answers, and API keys are excluded. Use `ROUTEPROOF_DB_PATH` to choose a different database file.

```powershell
.\.venv\Scripts\python.exe -c "import sqlite3; print(sqlite3.connect('routeproof.sqlite3').execute('SELECT * FROM chat_requests ORDER BY created_at DESC LIMIT 5').fetchall())"
```

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use a temporary SQLite database and a mocked provider, so they run without an API key.
