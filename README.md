# RouteProof

RouteProof is a local FastAPI gateway for text chat and a small tool-calling agent. It routes prompts to a cheap or strong OpenAI-compatible model, retries temporary failures, and records routing decisions and provider attempts in SQLite.

```mermaid
flowchart LR
    Client[App or benchmark] --> Gateway[FastAPI gateway]
    Gateway --> Router[Routing policy]
    Router --> Models[Cheap or strong model]
    Gateway --> Tools[Agent tools: calculator and lookup]
    Gateway --> Logs[(SQLite request and attempt logs)]
```

## Design decisions

- **Hybrid routing.** Rules handle clear cases immediately. A low-cost classifier evaluates prompts that fall through to the default route, limiting when routing adds a model call.
- **Retries and fallback.** Brief delays give a provider time to recover from temporary failures. Bounded retries limit the wait, and a configured backup can serve the request if the selected model remains unavailable.
- **SQLite logging.** A local database keeps the gateway easy to run. A shared request ID links each routing decision to individual provider attempts, making retries and estimated costs traceable.
- **Benchmark design.** All three policies use the same prompts and scoring criteria. The benchmark bypasses the reply cache and disables cross-model fallback so pass rates and costs can be attributed to each routing policy.

## Benchmark comparison

Hybrid auto-routing matched always-strong at **36/36 tasks passed**, with **44.30% lower estimated cost**. The cheap tier uses Groq GPT-OSS 20B, and the strong tier uses Meta Muse Spark 1.3.

| Policy | Overall | Core | Challenge | Estimated total USD |
| --- | ---: | ---: | ---: | ---: |
| Always cheap | 33/36 | 24/24 | 9/12 | $0.008378 |
| Always strong | 36/36 | 24/24 | 12/12 | $0.235428 |
| Auto-routing | 36/36 | 24/24 | 12/12 | $0.131131 |

![Routing benchmark cost and pass rate](docs/phase5-combined.svg)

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

The demo uses `demo` for the cheap tier and `demo-strong` for the strong tier. It makes no external calls. A successful chat includes an answer, request ID, model, input and output token counts, and estimated USD cost. `GET /health` checks that the server is running.

- Send `{"prompt":"What is photosynthesis?"}` to see `X-Route-Tier: cheap` and `X-Route-Reason: simple_prompt`.
- Send `{"prompt":"Debug this function for me"}` to see `X-Route-Tier: strong` and `X-Route-Reason: complex_keyword`.
- Send the same prompt twice within 60 seconds. The first request shows `X-Cache: MISS` and the second shows `X-Cache: HIT`.
- Send `{"prompt":"demo:fail-primary"}`. The demo cheap model returns `503`, the gateway retries it twice, and the response comes from `demo-fallback`. The route headers still show the original cheap selection.

## Connect a model provider

Copy `.env.example` to `.env`. The example sets up Groq GPT-OSS 20B and Meta Muse Spark 1.3. To use both in live mode, set `ROUTEPROOF_MODE=live`, enter your Groq key in `LLM_API_KEY`, and enter your Meta Model API key in `LLM_STRONG_API_KEY`. Set `ROUTEPROOF_ROUTER=hybrid` to use the featured benchmark's routing mode.

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --env-file .env
```

Set both USD prices per million tokens to estimate cost, or leave both blank. The estimate multiplies each reported token count by the configured rate for that token type and divides the sum by one million. The API returns the estimate as a decimal string. Missing usage or pricing leaves cost `null`. Live requests can incur provider charges. Keep the gateway bound to localhost during development. It has no client authentication.

To use other models, set the model IDs, API base URLs, keys, and token prices for your providers. Use base URLs without `/chat/completions`. When `LLM_STRONG_BASE_URL` and `LLM_STRONG_API_KEY` are both blank, the strong model shares the cheap provider's connection.

Set `LLM_FALLBACK_MODEL` to enable a backup for either tier. To use another provider for fallback, also set `LLM_FALLBACK_BASE_URL` and `LLM_FALLBACK_API_KEY`. If both are blank, the backup uses the cheap model's connection settings. Set the backup model's own prices to track its cost. When the routed model and the backup have the same model ID and provider URL, the gateway skips the duplicate fallback call.

## Routing rules

The router uses the first matching rule:

| Signal | Tier | Reason |
| --- | --- | --- |
| A code fence or a Python or JavaScript function declaration at the start of a line | strong | `code_present` |
| Keywords like `debug`, `refactor`, or `multi-step`, or requests like `implement a chatbot` | strong | `complex_keyword` |
| More than 600 characters after trimming surrounding whitespace | strong | `long_prompt` |
| Everything else | cheap | `simple_prompt` |

Existing live configurations work with just the cheap tier. If a prompt matches a strong-tier rule while `LLM_STRONG_MODEL` is unset, the gateway uses the cheap tier and prefixes the rule's reason with `strong_unconfigured:`. The rules are heuristics. Their cost and accuracy tradeoffs can be measured in the evaluation phase.

### Adaptive routing

Set `ROUTEPROOF_ROUTER=hybrid` to let the cheap model classify requests that would otherwise get `simple_prompt`. In live mode, classification runs only when `LLM_STRONG_MODEL` is configured. Known strong signals skip classification. For the remaining requests, the classifier chooses `cheap` or `strong`, and the response reports `X-Route-Reason: model_classification`. Classification makes one call with a three-second deadline. The default limit is 32 completion tokens. The featured setup uses GPT-OSS 20B on Groq for classification with low reasoning effort and a 256-token limit. If classification fails or gives an invalid label, the gateway applies the regular cheap route and skips caching that reply so the next request can try classification again.

To try the simulated classifier, start a demo server from a separate PowerShell terminal:

```powershell
$env:ROUTEPROOF_MODE = 'demo'
$env:ROUTEPROOF_ROUTER = 'hybrid'
.\.venv\Scripts\python.exe -m uvicorn main:app
```

Send `{"prompt":"Put together a customer support assistant using LangGraph"}`. The demo uses a fixed classifier reply for this example. In live mode the cheap model makes the classification, and the prompt can be sent to both the cheap model's provider and the strong model's provider when they differ.

## Retries and caching

The gateway retries timeouts, network failures, and provider responses with status `408`, `429`, or `5xx`. It waits 250 ms before the first retry and 500 ms before the second. If `Retry-After` requests a longer wait, the gateway honors it up to two seconds. Beyond that it skips the remaining primary retries. It makes one fallback attempt when the primary remains unavailable and a fallback is configured. Each completion attempt has a 30-second deadline. Other errors such as invalid credentials return immediately. A timed-out call can still be billed by the provider, so the gateway estimates cost from the usage in the successful reply and can't account for unreported charges.

The cache stores up to 128 prompts, route decisions, and successful replies in memory per process. An exact repeat can reuse its decision and reply within 60 seconds and incurs no provider calls. Cache hits have a fresh request ID and report zero upstream tokens and cost. Fallback replies and errors are excluded from the cache. Send `Cache-Control: no-store` to bypass both cache reads and writes for a request, such as when comparing model policies.

## Inspect the request log

The `chat_requests` table in `routeproof.sqlite3` records request IDs, timestamps, token counts, estimated cost, gateway status, final provider status, and cache hits. `route_tier`, `route_reason`, and `routed_model` describe the initial selection. `model` records the resulting model, which can differ after fallback. The `provider_attempts` table stores one row per upstream call with `purpose` set to `routing` or `completion` and records any reported usage and estimated cost. Use those attempt rows to measure classifier overhead. A chat row's usage fields describe the final completion. An agent row totals every attempt when each one has the required usage or pricing fields. Startup upgrades existing databases and preserves their rows. Prompts, answers, and API keys are excluded from SQLite. Use `ROUTEPROOF_DB_PATH` to choose a different database file.

```powershell
.\.venv\Scripts\python.exe -c "import sqlite3; print(sqlite3.connect('routeproof.sqlite3').execute('SELECT * FROM chat_requests ORDER BY created_at DESC LIMIT 5').fetchall())"
.\.venv\Scripts\python.exe -c "import sqlite3; print(sqlite3.connect('routeproof.sqlite3').execute('SELECT * FROM provider_attempts ORDER BY rowid DESC LIMIT 10').fetchall())"
```

## Run the agent

In the [interactive API docs](http://127.0.0.1:8000/docs), open `POST /v1/agent` and send:

```json
{"prompt":"Multi-step task. Use lookup to find the price of SKU ATLAS, then use the calculator to compute that value * 4. Return only the number."}
```

The demo returns `50` after three model steps. The trace shows the `lookup` result of `12.5`, then a `calculator` call that multiplies it by `4`. The calculator supports addition, subtraction, multiplication, and division with bounded numeric operands. The lookup tool reads `price`, `stock`, or `category` from a fixed local catalog.

The gateway selects a route once per task. The agent runs up to five model turns and four tool calls, with a 60-second deadline. Each turn uses the gateway's retry and fallback behavior. Agent requests bypass the reply cache. The response includes `status`, `answer`, `steps`, and the tool calls the gateway executed. The attempt records share the request ID. The estimated total includes classification and model turns when every attempt has a reported cost.

Demo mode simulates model turns for the sample prompt formats and executes the actual tools. In live mode, use models that support local function calling. [Groq local tool calling](https://console.groq.com/docs/tool-use/local-tool-calling)

## Run the agent evaluation

Start or restart Uvicorn from the project folder in one terminal. Check that `POST /v1/agent` appears in the [interactive API docs](http://127.0.0.1:8000/docs). Run this from the project folder in another terminal:

```powershell
.\.venv\Scripts\python.exe -m evals
```

The runner sends the 24 fixed cases in `eval_cases.json` to `/v1/agent`. It scores the final answer, the required successful tool calls and their arguments in order, and whether the agent finishes within the case's step budget. A case passes when all three checks pass. A demo run checks that the gateway, tools, and scorer are wired together. Use a live gateway to measure model behavior.

Use `--delay 8` to space out a live run, `--limit 5` to try a subset, or `--output phase4-results.json` to save the summary and individual results. Use `--base-url` if Uvicorn is listening on a different port. The runner exits with code `1` if any case fails and code `2` if it cannot reach a gateway that exposes the agent endpoint.

## Compare routing policies

Start the gateway and run this from a second terminal:

```powershell
.\.venv\Scripts\python.exe -m benchmark --output-dir reports/benchmark
```

Each of the 24 cases runs against `cheap`, `strong`, and `auto`. The runner rotates the policy order and uses the same scoring and step limits throughout. The forced policies skip classification. All three skip the reply cache and cross-model fallback, while retries stay on the selected model. Requests to `/v1/agent` that omit `policy` use the regular gateway behavior, including configured fallback.

Each benchmark writes `benchmark.json` and `cost-vs-pass-rate.svg` in its output directory. The JSON report records the configuration, scores, costs, gateway errors, and per-case results. Demo mode uses simulated replies and zero provider cost. Live mode needs a configured strong model and waits six seconds between requests by default. Use `--limit 3` for a quick smoke run or `--delay 8` to give the provider more time between requests.

The example configuration uses these published USD rates per million tokens for Groq GPT-OSS 20B and Meta Muse Spark 1.3 in Standard mode. The benchmark estimates usage at these rates. Your provider bill may reflect credits, free-tier usage, or cached-input pricing. [Groq model pricing](https://console.groq.com/docs/model/openai/gpt-oss-20b#pricing) · [Meta model pricing](https://dev.meta.ai/models/muse-spark)

```dotenv
LLM_INPUT_USD_PER_MILLION=0.075
LLM_OUTPUT_USD_PER_MILLION=0.30
LLM_STRONG_INPUT_USD_PER_MILLION=1.25
LLM_STRONG_OUTPUT_USD_PER_MILLION=4.25
```

A policy's total cost is unavailable if any of its cases lacks a complete estimate. The report shows the subtotal for cases with complete data. The comparison reports the auto-routing savings versus always-strong only when both totals are known and the always-strong total is positive. It reports the pass-rate gap in percentage points regardless of pricing. Inspect the API error count before interpreting a quality gap as model behavior.

### Challenge suite

The core suite remains the default. The [challenge suite](eval_cases_challenge.json) adds six reasoning cases that request no tools and six workflows that require four tool calls with the correct arguments in order. The cases and expected results were fixed before the live comparison. Use live mode to measure it. The demo provider only simulates the core task formats.

```powershell
.\.venv\Scripts\python.exe -m evals --suite challenge --delay 8
.\.venv\Scripts\python.exe -m benchmark --suite challenge --delay 8
```

The challenge benchmark writes its results to `reports/benchmark-challenge/` by default.

### Combined suite

```powershell
.\.venv\Scripts\python.exe -m benchmark --suite all --delay 8
```

This runs the 24 core cases followed by the 12 challenge cases against each policy, for 108 gateway requests. With `--limit`, the runner takes the first N cases from that combined list per policy. The terminal and `reports/benchmark-all/benchmark.json` show overall, core, and challenge results.

## Run with Docker

```powershell
docker build -t routeproof:local .
docker run --rm --name routeproof -p 127.0.0.1:8000:8000 --mount type=volume,src=routeproof-data,dst=/data routeproof:local
```

The image runs as a non-root user. The named volume keeps SQLite data across container replacements. The build context includes only the source files needed at runtime and excludes `.env` and local logs. [Docker volumes](https://docs.docker.com/engine/storage/volumes/)

For live mode, pass your `.env` at runtime and set the SQLite path inside the mounted volume:

```powershell
docker run --rm --name routeproof -p 127.0.0.1:8000:8000 --env-file .env -e ROUTEPROOF_DB_PATH=/data/routeproof.sqlite3 --mount type=volume,src=routeproof-data,dst=/data routeproof:local
```

For a private deployment on an existing EC2 instance with Docker, build and run the same container on the host. Use EBS-backed storage for the Docker volume and retain it if the instance will be replaced. Keep port `8000` bound to host loopback because the API has no client authentication. Connect from your machine with `ssh -N -L 8000:127.0.0.1:8000 USER@EC2_HOST`, then use the local docs and benchmark commands. [AWS EBS volumes](https://docs.aws.amazon.com/ebs/latest/userguide/ebs-volumes.html)

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use a temporary SQLite database and a mocked provider, so they run without an API key.

### Continuous integration

On pushes to `main` and pull requests, GitHub Actions runs the test suite, builds the Docker image, and benchmarks all three routing policies in demo mode without provider credentials. [Workflow configuration](.github/workflows/ci.yml)

Each successful run publishes the JSON report and SVG chart as the downloadable `demo-benchmark` artifact.
