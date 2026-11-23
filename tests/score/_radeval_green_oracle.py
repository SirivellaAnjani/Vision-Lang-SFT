"""Test-only oracle: RadEval's GREEN parser, copied as plain functions (M5 spec §3.3, §6).

Source: ``radeval/metrics/green_score/green.py`` (``GREEN.parse_error_counts``,
``GREEN.compute_green``, ``GREEN.compute_error_count``) at RadEval commit
d412dc2da7df92f72d0b7128aee57b0237ec1b9a,
https://github.com/jbdel/RadEval/blob/d412dc2da7df92f72d0b7128aee57b0237ec1b9a/radeval/metrics/green_score/green.py

The logic is unchanged; only ``self`` was removed. It lets the laptop check the equality guarantee
("whenever our parser returns a value, it equals RadEval's") without the RadEval environment.
T-RE-8 repeats the check against the installed class on the server.

MIT License. Copyright (c) 2025 Jean-Benoit Delbrouck, Justin Xu and Xi Zhang. Permission is
hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions: The above copyright notice and this permission notice
shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED
"AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
"""

from __future__ import annotations

import re

CATEGORIES = [
    "Clinically Significant Errors",
    "Clinically Insignificant Errors",
    "Matched Findings",
]
SUB_CATEGORIES = [
    "(a) False report of a finding in the candidate",
    "(b) Missing a finding present in the reference",
    "(c) Misidentification of a finding's anatomic location/position",
    "(d) Misassessment of the severity of a finding",
    "(e) Mentioning a comparison that isn't in the reference",
    "(f) Omitting a comparison detailing a change from a prior study",
]


def parse_error_counts(text, category, for_reward=False):
    if category not in CATEGORIES:
        raise ValueError(f"Category {category} is not a valid category.")

    pattern = rf"\[{category}\]:\s*(.*?)(?:\n\s*\n|\Z)"
    category_text = re.search(pattern, text, re.DOTALL)

    sum_counts = 0
    sub_counts = [0 for _ in range(len(SUB_CATEGORIES))]

    if not category_text:
        if for_reward:
            return None, None
        return sum_counts, sub_counts

    body = category_text.group(1)
    if body.startswith("No"):
        return sum_counts, sub_counts

    if category == "Matched Findings":
        counts = re.findall(r"^\b\d+\b(?=\.)", body, re.MULTILINE)
        if counts:
            sum_counts = int(counts[0])
        return sum_counts, sub_counts

    sub_cats = [s.split(" ", 1)[0] + " " for s in SUB_CATEGORIES]
    matches = sorted(re.findall(r"\([a-f]\) .*", body))
    if not matches:
        matches = sorted(re.findall(r"\([1-6]\) .*", body))
        sub_cats = [f"({i}) " for i in range(1, len(SUB_CATEGORIES) + 1)]

    for idx, sub_cat in enumerate(sub_cats):
        for m in matches:
            if m.startswith(sub_cat):
                num = re.search(r"(?<=: )\b\d+\b(?=\.)", m)
                if num:
                    sub_counts[idx] = int(num.group(0))
    return sum(sub_counts), sub_counts


def compute_green(response):
    sig_present, sig_errors = parse_error_counts(response, CATEGORIES[0])
    matched_findings, _ = parse_error_counts(response, CATEGORIES[2])

    if matched_findings == 0:
        return 0
    if sig_present is None or matched_findings is None:
        return None

    return matched_findings / (matched_findings + sum(sig_errors))
