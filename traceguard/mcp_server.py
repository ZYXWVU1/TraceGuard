"""Model Context Protocol over newline-delimited JSON-RPC 2.0 on stdio."""

import asyncio
import json
import logging
import sys
from math import isfinite

from traceguard.sdk import TraceGuard

_LOG = logging.getLogger(__name__)
_STRING = {"type": "string", "minLength": 1}
_BOOLEAN = {"type": "boolean", "default": False}
_PARAMS = {"type": "object", "additionalProperties": {"type": "string"}}


def _tool(name: str, description: str, properties: dict, **constraints: object) -> dict:
    return {
        "name": f"traceguard_{name}", "description": description,
        "inputSchema": {
            "type": "object", "properties": properties, "additionalProperties": False, **constraints,
        },
    }


_TOOLS = {
    tool["name"]: tool for tool in (
        _tool("list_plans", "List locally compiled plans and their parameters and guard counts.",
              {"task_family": _STRING}),
        _tool("inspect_plan", "Inspect a plan's steps, guards, branches and dependencies.",
              {"plan_id": _STRING, "task_family": _STRING},
              oneOf=[{"required": ["plan_id"]}, {"required": ["task_family"]}]),
        _tool("run_plan", "Execute a compiled browser plan with its guards and approval interlocks.",
              {"start_url": _STRING, "task_family": _STRING, "instruction": _STRING,
               "params": _PARAMS, "approve_irreversible": _BOOLEAN},
              required=["start_url"], anyOf=[{"required": ["task_family"]}, {"required": ["instruction"]}]),
    )
}
_SUMMARY_FIELDS = {
    "status", "execution_mode", "total_latency_ms", "total_llm_tokens", "estimated_cost_usd",
    "branches_taken", "hot_patches_applied", "pending_approval", "error_message",
}


def _error(request_id: object, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tool_result(value: object, *, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(value)}], "isError": is_error}


def _valid_id(value: object) -> bool:
    return value is None or type(value) in {str, int} or (
        type(value) is float and isfinite(value)
    )


def _validate_tool_arguments(name: str, arguments: dict) -> None:
    schema = _TOOLS[name]["inputSchema"]
    if any(key not in schema["properties"] for key in arguments):
        raise ValueError("Unknown tool argument")
    if any(key not in arguments for key in schema.get("required", [])):
        raise ValueError("Missing required tool argument")
    for key, value in arguments.items():
        expected = schema["properties"][key]["type"]
        valid = {
            "string": isinstance(value, str) and bool(value.strip()),
            "boolean": type(value) is bool,
            "object": isinstance(value, dict) and all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()
            ),
        }[expected]
        if not valid:
            raise ValueError(f"Invalid {key!r} argument, expected {expected}")


class TraceGuardMCPServer:
    def __init__(self, sdk: TraceGuard) -> None:
        self.sdk = sdk

    async def handle_request(self, request: dict) -> dict | None:
        if not isinstance(request, dict):
            return _error(None, -32600, "Invalid Request")
        request_id, method = request.get("id"), request.get("method")
        if not _valid_id(request_id):
            return _error(None, -32600, "Invalid Request")
        if request.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return _error(request_id, -32600, "Invalid Request")
        if "id" not in request:
            return None
        params = request.get("params", {})
        if not isinstance(params, dict):
            return _error(request_id, -32602, "Invalid params")
        match method:
            case "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "traceguard", "version": "2.0.0"},
                    "capabilities": {"tools": {}},
                }
            case "ping":
                result = {}
            case "tools/list":
                result = {"tools": list(_TOOLS.values())}
            case "tools/call":
                name, arguments = params.get("name"), params.get("arguments", {})
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    return _error(request_id, -32602, "Invalid params")
                result = await self._call_tool(name, arguments)
            case _:
                return _error(request_id, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def _call_tool(self, name: str, arguments: dict) -> dict:
        if name not in _TOOLS:
            return _tool_result({"error": f"Unknown tool: {name}"}, is_error=True)
        try:
            _validate_tool_arguments(name, arguments)
            if name == "traceguard_list_plans":
                result = self.sdk.list_plans(**arguments)
            elif name == "traceguard_inspect_plan":
                result = self.sdk.inspect_plan(**arguments).model_dump(mode="json")
            else:
                options = dict(arguments)
                approved = options.pop("approve_irreversible", False)
                if "task_family" not in options and "instruction" not in options:
                    raise ValueError("Supply task_family or instruction")
                run = await self.sdk.run(**options, approval_callback=lambda _: approved is True)
                result = run.model_dump(mode="json", include=_SUMMARY_FIELDS)
        except (KeyError, ValueError) as exc:
            return _tool_result({"error": str(exc)}, is_error=True)
        except Exception:
            _LOG.exception("MCP tool failed")
            return _tool_result({"error": "TraceGuard tool execution failed"}, is_error=True)
        return _tool_result(result)

    async def serve_stdio(self) -> None:
        while line := await asyncio.to_thread(sys.stdin.readline):
            try:
                request = json.loads(line)
            except (ValueError, RecursionError):
                response = _error(None, -32700, "Parse error")
            else:
                response = await self.handle_request(request)
            if response is not None:
                print(json.dumps(response, separators=(",", ":")), flush=True)
