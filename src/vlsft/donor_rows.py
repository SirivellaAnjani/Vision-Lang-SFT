"""Rows for the D-039 donor conditions (plan sections 3, 7.4, 7.7; D-255 items 1-2).

A donor row is the recipient's own image+text row (its findings, prompt and target, D-116) with
the X-ray swapped for the donor's frontal image, decoded exactly as ``vlsft.model.make_rows`` does
for the donor's own real row (same processor path, D-083). Nothing else changes, so the donor
condition differs from the real condition only in the image.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

PASSES = ("opposite_label", "same_label")


class DonorRowError(RuntimeError):
    """A recipient has no donor, or a donor is not among the loaded cases."""


def donor_row(recipient: Any, donor: Any, arm: str) -> dict[str, Any]:
    from vlsft import model as M

    if not M.arm_has_image(arm):
        raise DonorRowError(f"arm {arm} has no image input; donor conditions require an image arm")
    if recipient.uid == donor.uid:
        raise DonorRowError(f"case {recipient.uid} is its own donor (D-039 hard rule)")
    cond = M.arm_own_condition(arm)
    row = M.make_rows([recipient], arm, cond)[0]
    row["images"] = M.make_rows([donor], arm, cond)[0]["images"]
    row["donor_case_id"] = str(donor.uid)
    return row


def iter_donor_rows(
    cases: Sequence[Any], arm: str, donor_of: Mapping[str, str], pool: Mapping[str, Any]
) -> Iterator[dict[str, Any]]:
    """One row per recipient case, in ``cases`` order; ``donor_of`` = recipient uid -> donor uid
    (``vlsft.donor_maps.read_map``), ``pool`` = uid -> case for every possible donor."""
    for c in cases:
        d = donor_of.get(str(c.uid))
        if d is None:
            raise DonorRowError(f"case {c.uid} has no donor in the map")
        if d not in pool:
            raise DonorRowError(f"donor {d} of case {c.uid} is not among the loaded cases")
        yield donor_row(c, pool[d], arm)
