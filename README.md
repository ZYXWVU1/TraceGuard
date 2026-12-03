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

## What a silent failure looks like

A low-to-high keyboard search in ByteMart normally puts the **$49.99** Budget Compact Mechanical Keyboard first. Order drift moves the **$189.99** Aluminum Pro Keyboard into that position without changing the selector. Both products can be added successfully. The selector-only runner reports success even when the backend cart contains the expensive keyboard. TraceGuard checks query relevance and minimum price before selecting an item. It also checks that the cart count increased, which catches a fake success toast after a dropped write.

## ByteMart benchmark

The quick profile ran **48 reliability trials** across four baselines, five chaos classes, and a clean control. Each condition used audio and keyboard queries. The CLI reset the shop before every trial and audited the backend cart through `GET /api/state`. A true success requires a success report and exactly one unit of the expected item at the expected price. A silent failure is a success report with incorrect backend state. A safe halt is a reported failure with zero incorrect writes.

Pure VLM explores every run. Static Playwright replays CSS selectors. Naive Cache reuses those selectors and calls the VLM on Playwright timeouts. TraceGuard checks semantic guards and learns verified repairs.

These results use the deterministic **scripted mock VLM**. Chromium executions, latency, and backend verdicts were measured live. The mock uses DOM observations and assigns a fixed token count per simulated call. Vision-model runs capture marked screenshots. Reported latency includes page setup, navigation, execution, and teardown. Browser startup, training, shop resets, and backend audits are outside that interval.

| Baseline | Trials | True success | Silent failure | Safe halt | p50 ms | p95 ms | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure VLM | 12 | 100.0% | 0.0% | 0.0% | 807 | 1064 | 6,131 |
| Static Playwright | 12 | 16.7% | 50.0% | 33.3% | 487 | 799 | 0 |
| Naive Cache | 12 | 50.0% | 50.0% | 0.0% | 504 | 976 | 274 |
| TraceGuard 2.0 | 12 | 100.0% | 0.0% | 0.0% | 1145 | 1758 | 411 |

Order drift, the adversarial decoy, and the fake toast each produced a **100% silent failure rate** for both selector-only baselines. TraceGuard completed all 6 of those trials. Its dropped-write recovery verified a cart count increase before reporting success.

![Grouped bars showing true task success and silent failures for four baselines across five chaos classes.](docs/assets/chaos_reliability_comparison.png)

The amortized benchmark ran ten executions per baseline. Run 5 introduced a persistent search-button mutation and recurring modal. TraceGuard repaired the locator, learned the modal dismissal, and resumed the plan. Runs 6â€“10 used the learned rules at **zero LLM tokens per run**. The ten-run sequence used **97.4% fewer scripted tokens** than Pure VLM.

| Baseline | True successes | Run 5 tokens | Total tokens | Total latency (s) |
| --- | ---: | ---: | ---: | ---: |
| Pure VLM | 10/10 | 6,776 | 63,888 | 8.66 |
| Naive Cache | 10/10 | 1,644 | 5,754 | 9.25 |
| TraceGuard 2.0 | 10/10 | 1,644 | 1,644 | 11.74 |

![Cumulative end-to-end latency and LLM tokens over ten runs, with the drift introduced at run five.](docs/assets/amortized_latency_tokens.png)

## DeskDepot generalization

DeskDepot is an independent office-supply storefront with no TraceGuard-specific HTML attributes. TraceGuard learned minimum-price, query-relevance, and cart-delta guards from **pens** and **chairs** traces. On the unseen **desks** query, it selected the **$149.00** Cedar Writing Desks from a reversed result list with **zero LLM tokens**. A separate dropped-write trial verified localized recovery on the same markup.

## Phase 6 Capabilities: CFG Branching, Async SPA Support & MCP Integration

- **Conditional branches.** A sold-out product can trigger bounded recovery that learns a branch while preserving the mainline. The branch selects the cheapest available product matching the current query and verifies the cart update. Subsequent matching runs take the branch with zero LLM tokens. Both mainline and branch actions require approval for irreversible commits.
- **Async SPA support.** TraceGuard waits for loading indicators to disappear and the DOM to settle after browser actions. Run `traceguard serve-spa` to try PulseTech on port 8002. It uses delayed fetches, skeleton loaders, and client-side navigation. Set a separate `TRACEGUARD_DATA_DIR` for each storefront when collecting traces and compiling plans for the same task family.
- **VLM cassettes and costs.** Add `--vcr-mode record --vcr-dir ./cassettes` to a VLM command to record responses, then use `--vcr-mode replay --vcr-dir ./cassettes` to run the same trajectory offline. Replay preserves the recorded token counts and VLM latency and costs $0. Auto mode replays hits and records misses. Benchmark reports include estimated USD costs.
- **Python SDK.** Import `TraceGuard` from `traceguard.sdk` to compile stored traces with `compile_family(...)`, discover plans with `list_plans()`, and execute a plan with `await run(...)`.

### MCP client configuration

`traceguard serve-mcp` exposes `traceguard_list_plans`, `traceguard_inspect_plan`, and `traceguard_run_plan` over JSON-RPC 2.0 stdio. A run returns its execution status, token count, estimated cost, branch count, and any pending approval. Irreversible actions require the caller to pass `"approve_irreversible": true`.

Add this entry to the Claude Desktop or Cursor MCP configuration. Set `TRACEGUARD_DATA_DIR` to the absolute directory containing the compiled plans. If the client cannot find `traceguard` on its PATH, use the absolute path to the installed executable.

```json
{
  "mcpServers": {
    "traceguard": {
      "command": "traceguard",
      "args": ["serve-mcp", "--vlm-mode", "mock"],
      "env": {
        "TRACEGUARD_DATA_DIR": "/absolute/path/to/TraceGuard/.traceguard_data"
      }
    }
  }
}
```

Register the same server in Codex with the CLI.

```sh
codex mcp add traceguard --env "TRACEGUARD_DATA_DIR=/absolute/path/to/TraceGuard/.traceguard_data" -- traceguard serve-mcp --vlm-mode mock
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
traceguard benchmark --url http://127.0.0.1:8000 --output-dir docs/assets/benchmark_latest --vlm-mode mock --quick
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
| `traceguard serve-spa` | Run PulseTech on port 8002 |
| `traceguard serve-mcp` | Expose compiled plans to MCP clients over stdio |
| `traceguard serve-demo` | Serve the dashboard and WebSocket on port 8080 |
| `traceguard benchmark` | Measure reliability and amortized cost and generate reports |
| `traceguard collect-family` and `traceguard compile-family` | Collect ByteMart traces and compile a versioned plan |
| `traceguard run` | Execute a plan with guarded replay and localized recovery |

The optional BrowserGym bridge is available via `pip install -e ".[external]"`. Configure the external task environment and use a compatible vision model or a task-specific compiled plan. MiniWoB++ uses `MINIWOB_URL` for its task server. [BrowserGym setup](https://github.com/ServiceNow/BrowserGym#readme)

## Verification

```sh
ruff check traceguard target_apps tests
pytest -v
```
