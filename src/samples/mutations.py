"""How each kind of domain object plausibly changes between revisions.

Every mutation is a change an engineer might actually make: a setpoint retuned, a line
resized, an instrument re-tagged, a note renumbered. Nothing here corrupts text randomly --
a random corruption is trivially detectable and would flatter the delta engine.

Two properties matter and are enforced by tests:
  * Deterministic given the RNG, so regenerating the sample set is reproducible.
  * The result differs from the input, so an "edit" can never silently be a no-op that we
    then record as ground truth for a change that is not there.
"""

from __future__ import annotations

import random
import re

from samples.targets import TargetKind

#: Pipe sizes engineers actually specify, in order, so a resize steps to a real neighbour.
_PIPE_SIZES = ['1/2"', '3/4"', '1"', '1.5"', '2"', '3"', '4"', '6"', '8"', '10"', '12"', '16"']


class MutationError(ValueError):
    """The value could not be plausibly mutated. The caller should pick another target."""


def mutate(text: str, kind: TargetKind, rng: random.Random) -> str:
    """Produce a plausible revised value. Raises MutationError if there is no sensible one."""
    handler = {
        TargetKind.SETPOINT: _mutate_decimal,
        TargetKind.QUANTITY: _mutate_decimal,
        TargetKind.INSTRUMENT_TAG: _mutate_instrument_tag,
        TargetKind.LINE_NUMBER: _mutate_line_number,
        TargetKind.PIPE_SIZE: _mutate_pipe_size,
        TargetKind.NOTE_REF: _mutate_note_ref,
        TargetKind.DOC_REF: _mutate_doc_ref,
        TargetKind.SPEC_CODE: _mutate_spec_code,
    }[kind]

    result = handler(text, rng)
    if result == text:
        raise MutationError(f"mutation of {text!r} ({kind.value}) produced no change")
    return result


def describe(kind: TargetKind, before: str, after: str) -> str:
    """One-line human description, used in ground truth and in the sample provenance notes."""
    return {
        TargetKind.SETPOINT: f"setpoint retuned from {before} to {after}",
        TargetKind.QUANTITY: f"quantity changed from {before} to {after}",
        TargetKind.INSTRUMENT_TAG: f"instrument re-tagged from {before} to {after}",
        TargetKind.LINE_NUMBER: f"line number revised from {before} to {after}",
        TargetKind.PIPE_SIZE: f"line resized from {before} to {after}",
        TargetKind.NOTE_REF: f"note reference renumbered from {before} to {after}",
        TargetKind.DOC_REF: f"document reference updated from {before} to {after}",
        TargetKind.SPEC_CODE: f"piping spec changed from {before} to {after}",
    }[kind]


# -- per-kind rules ---------------------------------------------------------


def _mutate_decimal(text: str, rng: random.Random) -> str:
    """Retune a value by a plausible percentage, preserving decimal places.

    Preserving the number of decimals matters: a setpoint written 108.5 stays one-decimal in
    a real revision, and changing the format would hand the delta engine a spurious extra
    signal to match on.
    """
    try:
        value = float(text)
    except ValueError as exc:
        raise MutationError(f"{text!r} is not numeric") from exc

    decimals = len(text.split(".")[1]) if "." in text else 0
    for _ in range(8):
        factor = rng.choice([0.85, 0.9, 1.1, 1.15, 1.25])
        candidate = f"{value * factor:.{decimals}f}"
        # Reject anything that changes the character width a lot -- the replacement has to
        # fit roughly where the original sat, or the page looks obviously tampered with.
        if candidate != text and abs(len(candidate) - len(text)) <= 1:
            return candidate
    raise MutationError(f"no plausible retune for {text!r}")


def _mutate_instrument_tag(text: str, rng: random.Random) -> str:
    """Bump the loop number, keeping prefix and function letters intact.

    Re-tagging in the real world changes the loop number, not the function code -- a PIT
    stays a PIT. Keeping the digit count fixed keeps the string the same width.
    """
    match = re.fullmatch(r"(\d{2}-[A-Z]{2,5}-)(\d{3,5})([A-Z]{0,2})", text)
    if not match:
        raise MutationError(f"{text!r} is not an instrument tag")
    prefix, number, suffix = match.groups()
    width = len(number)
    delta = rng.choice([1, 2, 3, -1, -2])
    bumped = (int(number) + delta) % (10**width)
    return f"{prefix}{bumped:0{width}d}{suffix}"


def _mutate_line_number(text: str, rng: random.Random) -> str:
    """Resize the line, e.g. 3"-DO-56-9002-AC21-00 -> 4"-DO-56-9002-AC21-00."""
    match = re.match(r'^(\d+(?:/\d+)?(?:"|mm))(-.*)$', text)
    if not match:
        raise MutationError(f"{text!r} is not a line number")
    size, remainder = match.groups()
    return f"{_step_pipe_size(size, rng)}{remainder}"


def _mutate_pipe_size(text: str, rng: random.Random) -> str:
    return _step_pipe_size(text, rng)


def _step_pipe_size(size: str, rng: random.Random) -> str:
    """Move to an adjacent standard size. Falls back to a numeric bump for metric."""
    if size in _PIPE_SIZES:
        index = _PIPE_SIZES.index(size)
        options = [i for i in (index - 1, index + 1) if 0 <= i < len(_PIPE_SIZES)]
        return _PIPE_SIZES[rng.choice(options)]

    match = re.fullmatch(r"(\d+)mm", size)
    if match:
        value = int(match.group(1))
        return f"{value + rng.choice([-6, -2, 2, 6, 13])}mm"

    raise MutationError(f"unknown pipe size {size!r}")


def _mutate_note_ref(text: str, rng: random.Random) -> str:
    value = int(text)
    width = len(text)
    bumped = value + rng.choice([1, 2, 3, -1, -2])
    if bumped < 1:
        bumped = value + 4
    return f"{bumped:0{width}d}" if text.startswith("0") else str(bumped)


def _mutate_doc_ref(text: str, rng: random.Random) -> str:
    """Increment the sheet suffix -- 26-000001-001 -> 26-000001-002."""
    match = re.fullmatch(r"(\d{2}-\d{6}-)(\d{3})", text)
    if not match:
        raise MutationError(f"{text!r} is not a document reference")
    prefix, suffix = match.groups()
    return f"{prefix}{(int(suffix) + rng.choice([1, 2])) % 1000:03d}"


def _mutate_spec_code(text: str, rng: random.Random) -> str:
    """Change the piping class, e.g. 3/4"CBFC21JX -> 3/4"CBFC22JX."""
    match = re.fullmatch(r'^(\d+(?:/\d+)?"[A-Z]+)(\d+)([A-Z]*)$', text)
    if not match:
        raise MutationError(f"{text!r} is not a spec code")
    head, digits, tail = match.groups()
    width = len(digits)
    bumped = (int(digits) + rng.choice([1, 2])) % (10**width)
    return f"{head}{bumped:0{width}d}{tail}"
