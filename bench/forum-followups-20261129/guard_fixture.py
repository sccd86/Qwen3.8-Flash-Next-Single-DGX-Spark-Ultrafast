"""Replay token rounds against the actual guard implementation."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace


def replay(path, tokenizer_path=None):
    guard = runpy.run_path(str(path))
    apply_guard = guard["apply_think_guard"]
    tool_open, tool_close, stop = (guard[key] for key in ("_TOOL_OPEN_ID", "_TOOL_CLOSE_ID", "_EOS_ID"))

    def stream(ids, initial=(), chunk=8):
        params = SimpleNamespace(max_new_tokens=4096, stop_token_ids=(stop,), ignore_eos=False)
        req = SimpleNamespace(prompt_ids=[], output_ids=list(initial), params=params)
        first_change = None
        for start in range(0, len(ids), chunk):
            emitted = ids[start:start + chunk]
            revised = apply_guard(req, emitted, enabled_override=True)
            req.output_ids.extend(revised)
            if revised != emitted:
                first_change = {"out_tokens": len(req.output_ids), "token": revised[-1]}
                break
        return req, first_change

    cases = {}
    for period in (3, 30):
        _, change = stream(list(range(1000, 1000 + period)) * 80)
        if change is None or change["token"] != stop or change["out_tokens"] >= 512:
            raise AssertionError(f"period-{period} loop was not stopped early")
        cases[f"period_{period}"] = change

    repeated_arguments = list(range(1000, 1030)) * 80
    for label, initial, rest in (
        ("open_from_prefill", (tool_open,), [*repeated_arguments, tool_close]),
        ("open_in_speculative_round", (), [760, tool_open, *repeated_arguments, tool_close]),
    ):
        request, change = stream(rest, initial)
        if change is not None or request.output_ids != [*initial, *rest]:
            raise AssertionError(f"guard changed a tool call: {label}")
        cases[label] = {"tokens_preserved": len(request.output_ids)}

    if tokenizer_path is not None:
        from tokenizers import Tokenizer

        from copy_guard_trial import copy_cases

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        copies = copy_cases()
        path_lines = "\n".join(copies["path"][1]) + "\n"
        copied = (
            ("same_document_slide_links", "\n".join(copies["slides"][1]) + "\n"),
            ("same_document_numbered_slide_links", "Here are the slides:\n" +
             "\n".join(f"{i}. {link}" for i, link in enumerate(copies["slides"][1], 1)) + "\n"),
            ("six_path_lines", path_lines),
            ("six_path_lines_with_preface", "Here are the paths:\n" + path_lines),
            ("six_path_lines_with_leading_newline", "\n" + path_lines),
        )
        cases["tokenizer_sha256"] = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        cases["copy_chunk_sizes"] = [1, 2, 4, 8]
        for label, text in copied:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            for chunk in cases["copy_chunk_sizes"]:
                request, change = stream(ids[1:], initial=ids[:1], chunk=chunk)
                if change is not None or request.output_ids != ids:
                    raise AssertionError(f"guard cut {label} at {change} with chunk size {chunk}")
            cases[label] = {"tokens_preserved": len(ids)}

        identical = (copies["slides"][1][0] + "\n") * 12
        ids = tokenizer.encode(identical, add_special_tokens=False).ids
        _, change = stream(ids[1:], initial=ids[:1])
        if change is None or change["token"] != stop or change["out_tokens"] == len(ids):
            raise AssertionError("guard missed a loop that repeats an identical link")
        cases["repeated_identical_link"] = change
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("think_guard_path", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.think_guard_path, args.tokenizer), indent=2))
