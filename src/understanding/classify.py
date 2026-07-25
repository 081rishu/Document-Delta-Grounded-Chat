"""Typing objects: what is this piece of text?

Entirely deterministic, and that is a decision rather than an omission.

The assignment asks where the LLM sits in the delta path and why there and not elsewhere.
Here is the answer for this stage: the things worth typing on these documents -- instrument
tags, line numbers, setpoints, note references -- are defined by notation, not by meaning.
`26-PIT-9087` is an instrument tag because that is the shape of an ISA tag, and a regular
expression decides it exactly, for free, identically on every run. A model asked the same
question would cost money and a little non-determinism to be slightly less sure.

So the LLM is not in this stage at all. It earns its place later, in the delta engine, where
the question stops being "what notation is this" and becomes "does this change matter" --
a judgement no pattern can make.

Where classification is genuinely uncertain -- an unrecognised token -- the honest answer is
TEXT with a low confidence, not a guess. A wrong type is worse than a vague one: it
misleads the reader of the report and, if type is ever used as matching signal, actively
degrades alignment.

One caveat, recorded because it affects how the scorecard must be read: the sample generator
picks its edit targets using the same domain notation this module classifies. Type agreement
between ground truth and prediction is therefore *not* an independent measurement, and the
eval reports it as a sanity check rather than as evidence.
"""

from __future__ import annotations

import re

from canonical.model import ObjectType, RegionType

# -- notation ---------------------------------------------------------------

#: 26-PIT-9087, 27-PY-0001BB -- area, function letters, loop number, optional suffix.
_INSTRUMENT_TAG = re.compile(r"^\d{2}-[A-Z]{2,5}-\d{3,5}[A-Z]{0,2}$")

#: 3"-DO-56-9002-AC21-00 -- size, service, sequence, piping class.
_LINE_NUMBER = re.compile(r'^\d+(?:/\d+)?(?:"|mm)-[A-Z]{1,3}-\d+-\d+-[A-Z0-9]+-\d+$')

#: 26-000001-001 -- a reference to another drawing.
_DOC_REF = re.compile(r"^\d{2}-\d{6}-\d{3}$")

#: A measurement: a bare decimal, a pipe size, or a value with units.
_DECIMAL = re.compile(r"^\d{1,5}(?:\.\d{1,3})?$")
_PIPE_SIZE = re.compile(r'^\d+(?:/\d+)?(?:"|mm)$')
_VALUE_WITH_UNIT = re.compile(
    r'^\d+(?:\.\d+)?\s*(?:mm|cm|m|in|"|ft|kg|lb|bar|psi|kpa|mpa|°c|°f|c|f|v|a|ma|hz|khz|mhz|w|kw|%)$',
    re.IGNORECASE,
)

#: A setpoint written as a labelled limit: "HH : 1.2", "SP 108.5", "LL : 50".
_LABELLED_LIMIT = re.compile(r"^(?:SP|HH|HL|LL|LH|H|L|PV|SV)\s*[:\-]?\s*\d+(?:\.\d+)?$", re.I)

#: A note, either a reference to one or the start of one.
_NOTE = re.compile(r"^NOTES?\b[\s:.\-]*\d*$", re.IGNORECASE)
_NOTE_NUMBERED = re.compile(r"^\d{1,3}[.)]\s+\S")

#: Titleblock keys. Matched on the whole run, so "REV" alone qualifies but prose does not.
_TITLEBLOCK_KEYS = {
    "rev", "revision", "drawing no", "drawing number", "dwg no", "dwg", "sheet",
    "scale", "date", "drawn", "checked", "approved", "title", "project", "client",
    "document no", "doc no", "job no", "contract",
}


def classify(
    text: str,
    *,
    region_type: RegionType,
    in_table_cell: bool,
    is_heading: bool,
) -> tuple[ObjectType, float]:
    """The object type for a piece of text, with confidence in that call.

    Region context is passed in because the same token means different things in different
    places: "1" in a titleblock is a sheet number, "1" beside a pipe run is a grid label,
    and neither is a dimension. Notation alone cannot separate those.
    """
    cleaned = text.strip()
    if not cleaned:
        return ObjectType.TEXT, 0.0

    # Structural context first -- it is more reliable than notation, because it comes from
    # the document's own layout rather than from a pattern that might coincide.
    if in_table_cell:
        return ObjectType.TABLE_CELL, 0.9

    if region_type is RegionType.TITLEBLOCK:
        if cleaned.lower().rstrip(":").strip() in _TITLEBLOCK_KEYS:
            return ObjectType.TITLEBLOCK_FIELD, 0.95
        return ObjectType.TITLEBLOCK_FIELD, 0.7

    # Notation, most specific first.
    if _INSTRUMENT_TAG.fullmatch(cleaned):
        return ObjectType.SYMBOL, 0.95
    if _LINE_NUMBER.fullmatch(cleaned):
        return ObjectType.TEXT, 0.9
    if _DOC_REF.fullmatch(cleaned):
        return ObjectType.TEXT, 0.9
    if _LABELLED_LIMIT.fullmatch(cleaned):
        return ObjectType.DIMENSION, 0.9
    if _PIPE_SIZE.fullmatch(cleaned) or _VALUE_WITH_UNIT.fullmatch(cleaned):
        return ObjectType.DIMENSION, 0.9

    if _NOTE.fullmatch(cleaned) or _NOTE_NUMBERED.match(cleaned):
        return ObjectType.NOTE, 0.85
    if region_type is RegionType.NOTES:
        return ObjectType.NOTE, 0.8

    if _DECIMAL.fullmatch(cleaned):
        # A bare number is a dimension in prose and a grid label on a drawing. Without a
        # unit or a limit label there is no way to be sure, so the confidence says so.
        if region_type is RegionType.DRAWING_AREA:
            return ObjectType.TEXT, 0.5
        return ObjectType.DIMENSION, 0.6

    if is_heading:
        return ObjectType.TEXT, 0.8

    return ObjectType.TEXT, 0.7
