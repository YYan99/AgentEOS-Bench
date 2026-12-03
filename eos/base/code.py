"""Extract complete candidate programs from model replies."""

import ast
import re


ALLOWED_IMPORTS = (
    "math", "random", "time", "heapq", "bisect", "collections",
    "itertools", "functools", "operator", "statistics", "copy",
)


_CODE_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def code_fence_candidates(text: str) -> list[str]:
    """Return fenced candidates followed by the original reply."""
    return _CODE_FENCE.findall(text) + [text]


def extract_algorithm_source(text: str) -> str:
    """Extract a complete solve program from a model reply."""
    if not isinstance(text, str):
        raise ValueError("LLM output is not text")
    for block in code_fence_candidates(text):
        stripped = block.strip()
        try:
            tree = ast.parse(stripped)
        except (SyntaxError, RecursionError):
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body):
            return stripped
    raise ValueError("def solve(problem, seed=0) not found in LLM output")
