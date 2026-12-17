"""Check the C function limits in CODING_STANDARDS.md with Clang's C11 AST."""

import json
import math
import subprocess
import sys


def metrics(node):
    """Return decisions and a conservative upper bound on acyclic paths."""
    kind = node.get("kind")
    if kind in {"SwitchStmt", "GotoStmt", "IndirectGotoStmt", "BinaryConditionalOperator"}:
        raise ValueError(f"unsupported control flow: {kind}")
    children = [metrics(child) for child in node.get("inner", [])]
    decisions = sum(d for d, _ in children)
    paths = [p for _, p in children]
    if kind == "IfStmt" or kind == "ConditionalOperator":
        if kind == "IfStmt" and not node.get("hasElse"):
            paths.append(1)
        condition, yes, no = paths
        return decisions + 1, condition * (yes + no)
    if kind in {"ForStmt", "WhileStmt", "DoStmt"}:
        body = paths.pop(0 if kind == "DoStmt" else -1)
        return decisions + 1, math.prod(paths) * (1 + body)
    if node.get("opcode") in {"&&", "||"}:
        left, right = paths
        return decisions + 1, left * (1 + right)
    return decisions, math.prod(paths)


def functions(path):
    cmd = ["clang", "-x", "c", "-std=c11", "-pedantic-errors", "-fsyntax-only",
           "-Xclang", "-ast-dump=json", "--", path]
    for decl in json.loads(subprocess.check_output(cmd))["inner"]:
        if decl["kind"] != "FunctionDecl":
            continue
        loc = decl["loc"].get("expansionLoc", decl["loc"])
        if "includedFrom" in loc:
            continue  # Project headers are checked separately.
        for node in decl.get("inner", []):
            if node["kind"] == "CompoundStmt":
                try:
                    decisions, paths = metrics(node)
                except ValueError as error:
                    raise ValueError(f"{path} {decl['name']}: {error}") from error
                yield decl["name"], decisions + 1, paths


def check(paths):
    failed = False
    count = 0
    for path in paths:
        for name, cyclomatic, npath in functions(path):
            count += 1
            over = cyclomatic >= 10 or npath >= 200
            failed |= over
            print(f"{path} {name}: cyclomatic={cyclomatic} NPath<={npath}",
                  "FAIL" if over else "OK")
    if not count:
        raise ValueError("no C function definitions found")
    return int(failed)


if __name__ == "__main__":
    files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard",
                                     "-z", "--", "*.c", "*.h"])
    try:
        sys.exit(check(files.decode().split("\0")[:-1]))
    except ValueError as error:
        sys.exit(str(error))
