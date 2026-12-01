# TraceGuard 2.0 Phase 1

TraceGuard records exploratory browser runs against ByteMart, a deterministic local shop.
Each trace captures actions, selected products, DOM changes, token counts, and side-effect labels.
The scripted mock supports offline runs for adding the cheapest product to the cart and checking out.

## Setup

```sh
pip install -e ".[dev]"
playwright install chromium
```

## Run ByteMart

Start the server in one terminal.

```sh
traceguard serve-shop --host 127.0.0.1 --port 8000
```

In another terminal, collect and inspect traces.

```sh
traceguard run-tier0 --url http://127.0.0.1:8000 --instruction "Add the cheapest keyboard to the cart" --task-family add_cheapest_to_cart --param query=keyboard --vlm-mode mock --headless
traceguard collect-family --url http://127.0.0.1:8000 --task-family add_cheapest_to_cart --vlm-mode mock
traceguard list-traces --task-family add_cheapest_to_cart
traceguard inspect-trace <trace_id>
```

`collect-family` resets ByteMart's cart and orders before each of three runs
using the keyboard, mouse, and monitor queries. Use `checkout_cheapest_item`
as the task family to exercise the full checkout flow. The checkout run
places an order in ByteMart, and the trace labels that step `irreversible_commit`.

## Configuration and storage

Copy `.env.example` to `.env` to configure local defaults. The CLI defaults
to `--vlm-mode mock`. For `--vlm-mode openai`, set `TRACEGUARD_VLM_API_KEY`,
`TRACEGUARD_VLM_BASE_URL`, and `TRACEGUARD_VLM_MODEL` for a vision-capable
OpenAI-compatible endpoint. The adapter sends the instruction, current page
context, and marked screenshot to that endpoint.

`TRACEGUARD_DATA_DIR` defaults to `.traceguard_data/` and contains the SQLite
index, JSON traces under `traces/`, and raw and marked PNGs under
`artifacts/<trace_id>/`. Python callers can fetch successful runs for a task
family with `TraceStore.load_traces_by_family(task_family)`.

## Verification

```sh
ruff check traceguard target_apps tests
pytest -v
```
