"""Small concurrency and quality benchmark for an existing llama.cpp server."""

import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

_TIMEOUT = 45
_PROMPTS = (
    "Describe rain briefly in plain language.\n",
    "Describe snow briefly in plain language.\n",
)
_PROBES = (
    (
        "Answer with only the result.\nQ: 2 + 3 = ?\nA: 5\nQ: 9 - 4 = ?\nA: 5\nQ: 6 * 7 = ?\nA:",
        "42",
    ),
    (
        "Answer with only the next number.\nQ: 2, 4, 6, 8 -> ?\nA: 10\nQ: 5, 10, 15, 20 -> ?\nA: 25\nQ: 3, 6, 9, 12 -> ?\nA:",
        "15",
    ),
    (
        "Answer with only the capital city.\nQ: Capital of France?\nA: Paris\nQ: Capital of Japan?\nA: Tokyo\nQ: Capital of Italy?\nA:",
        "Rome",
    ),
)
_PROBE_TOKENS = 16


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _post(port, prompt, n_predict, ignore_eos=True):
    payload = {
        "prompt": prompt,
        "temperature": 0,
        "seed": 42,
        "n_predict": n_predict,
        "ignore_eos": ignore_eos,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _OPENER.open(req, timeout=_TIMEOUT) as resp:
        if resp.status != 200:
            raise RuntimeError(f"completion HTTP {resp.status}")
        data = json.load(resp)
    if not isinstance(data, dict):
        raise RuntimeError("completion response is not an object")
    return data


def _generated(data):
    predicted, tokens = data.get("tokens_predicted"), data.get("tokens")
    if predicted is None and tokens is None:
        raise RuntimeError("response lacks generated token count")
    if predicted is not None and tokens:
        if not isinstance(tokens, list) or len(tokens) != predicted:
            raise RuntimeError("inconsistent generated token count")
    count = len(tokens) if predicted is None else predicted
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise RuntimeError("invalid generated token count")
    return count


def _batch(pool, port, prompts, n_predict):
    start = time.perf_counter()
    futures = [pool.submit(_post, port, p, n_predict) for p in prompts]
    results = [future.result() for future in futures]
    elapsed = time.perf_counter() - start
    counts = [_generated(data) for data in results]
    if any(count != n_predict for count in counts):
        raise RuntimeError(f"generated token count mismatch: {counts} != {n_predict}")
    if elapsed <= 0:
        raise RuntimeError("non-positive elapsed time")
    return sum(counts) / elapsed


def _first_line(text):
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def evaluate(port, tokens=64, rounds=3):
    """Measure warmed single/pair batches and run three deterministic probes."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("invalid loopback port")
    if tokens < 1 or rounds < 1:
        raise ValueError("tokens and rounds must be positive")
    if _generated(_post(port, _PROMPTS[0], tokens)) != tokens:
        raise RuntimeError("warmup generated token count mismatch")
    single, pair = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for r in range(rounds):
            single.append(_batch(pool, port, (_PROMPTS[r % 2],), tokens))
            pair.append(_batch(pool, port, _PROMPTS, tokens))
    checks = []
    for prompt, expected in _PROBES:
        data = _post(port, prompt, _PROBE_TOKENS, False)
        _generated(data)
        content = data.get("content")
        if not isinstance(content, str):
            raise RuntimeError("response lacks completion content")
        checks.append(_first_line(content) == expected)
    median_single, median_pair = statistics.median(single), statistics.median(pair)
    return {
        "single": single,
        "pair": pair,
        "median_single": median_single,
        "median_pair": median_pair,
        "passed": sum(checks),
        "total": len(checks),
        "checks": checks,
    }
