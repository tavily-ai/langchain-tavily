import json
from typing import Any
from unittest.mock import patch

import pytest

from langchain_tavily import (
    TavilyCrawl,
    TavilyExtract,
    TavilyGetResearch,
    TavilyMap,
    TavilyResearch,
    TavilySearch,
)


@pytest.mark.parametrize(
    "tool_class,params,method,path",
    [
        (TavilySearch, {"query": "maps"}, "post", "search"),
        (TavilyExtract, {"urls": ["https://example.org"]}, "post", "extract"),
        (TavilyCrawl, {"url": "https://example.org"}, "post", "crawl"),
        (TavilyMap, {"url": "https://example.org"}, "post", "map"),
        (TavilyResearch, {"input": "maps"}, "post", "research"),
        (TavilyGetResearch, {"request_id": "abc"}, "get", "research/abc"),
    ],
)
@pytest.mark.parametrize("suffix", ["", "/", "///"])
async def test_custom_base_url(
    tool_class: type, params: dict[str, Any], method: str, path: str, suffix: str
) -> None:
    base = "https://example.org/tools/v1"
    tool = tool_class(tavily_api_key="test", api_base_url=base + suffix)
    payload = {"results": [{"url": "https://example.org"}], "request_id": "abc"}

    with patch(f"requests.{method}") as send:
        send.return_value.status_code = 200
        send.return_value.json.return_value = payload
        assert tool.invoke(params) == payload
        assert send.call_args.args[0] == f"{base}/{path}"

    with patch(f"aiohttp.ClientSession.{method}") as send_async:
        response = send_async.return_value.__aenter__.return_value
        response.status = 200
        response.text.return_value = json.dumps(payload)
        assert await tool.ainvoke(params) == payload
        assert send_async.call_args.args[0] == f"{base}/{path}"
