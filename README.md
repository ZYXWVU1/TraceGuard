# TraceGuard 2.0

TraceGuard compiles browser-agent demonstrations into locally executable plans. The runtime checks item relevance, price, and application state before reporting success. When a locator or guard fails, it calls the VLM for bounded recovery, verifies the repair, and resumes the plan on the same browser page.

```mermaid
flowchart LR
    A["Tier 0 Â· VLM exploration"] --> B["Multi-trace compiler"]
    B --> C["Plan store Â· locators, guards, dependencies"]
    C --> D["Tier 2 Â· Guarded replay"]
    D -->|"Locator, action, or guard failure"| E["Deopt Â· Localized recovery"]
    E --> F["Verified hot patch and on-stack replacement"]
    F -->|"Resume at the next verified step"| D
    F -->|"Persist locator or blocker rule"| C
```

## Quickstart

Install Python 3.11 or newer and Chromium.

```sh
pip install -e ".[dev]"
playwright install chromium
```

Start ByteMart in one terminal and launch the demo in a second. Open the dashboard at [localhost:8080](http://127.0.0.1:8080).

```sh
traceguard serve-shop
traceguard serve-demo --shop-url http://127.0.0.1:8000
```

Choose a query and chaos condition, then run a baseline. The dashboard streams steps, guard checks, recovery actions, hot patches, and the backend verdict.

### Reproduce the benchmark

```sh
traceguard benchmark --url http://127.0.0.1:8000 --vlm-mode mock --quick
```

Use `--full` to include all four queries in each condition and `--headed` to watch the browser. The output contains two PNGs, `benchmark_report.json`, and `BENCHMARK_SUMMARY.md`. For a vision model including Qwen2.5-VL served through an OpenAI-compatible endpoint, configure `TRACEGUARD_VLM_BASE_URL`, `TRACEGUARD_VLM_MODEL`, and `TRACEGUARD_VLM_API_KEY` if required, then use `--vlm-mode openai`.

### Run with Docker

```sh
docker compose up --build
docker compose --profile benchmark run --rm benchmark
```

ByteMart listens on port 8000 and the demo on port 8080. The benchmark profile writes its output to `.traceguard_data/benchmarks/docker/`.

## Command reference

| Command | Purpose |
| --- | --- |
| `traceguard serve-shop` | Run ByteMart on port 8000 |
| `traceguard serve-office` | Run DeskDepot on port 8001 |
| `traceguard serve-demo` | Serve the dashboard and WebSocket on port 8080 |
| `traceguard benchmark` | Measure reliability and amortized cost and generate reports |
| `traceguard collect-family` and `traceguard compile-family` | Collect ByteMart traces and compile a versioned plan |
| `traceguard run` | Execute a plan with guarded replay and localized recovery |

The optional BrowserGym bridge is available via `pip install -e ".[external]"`. Configure the external task environment and use a compatible vision model or a task-specific compiled plan. MiniWoB++ uses `MINIWOB_URL` for its task server. [BrowserGym setup](https://github.com/ServiceNow/BrowserGym#readme)

## Verification

```sh
ruff check traceguard target_apps
```
