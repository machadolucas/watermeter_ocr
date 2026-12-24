"""Text of the LCD lines → numbers."""
from __future__ import annotations



def parse_digital_total(raw, regex):
    """Parse the total-consumption line read from the LCD.

    Accepts both dotted (`"000100.000"`) and undotted (`"000100000"`) strings —
    Vision sometimes misses the decimal on 7-segment displays. When the regex
    matches but no "." is present, the decimal is injected three places from
    the right so the meter's 3 fractional digits always map to the same order
    of magnitude regardless of what Vision emitted.

    Returns the parsed float on success, or None if the input is None, fails
    the regex, or float() chokes. The caller is expected to treat None as
    "wrong view / unreadable" — never as 0.
    """
    if raw is None:
        return None
    s = raw.strip()
    if not regex.match(s):
        return None
    if "." not in s:
        s = s[:-3] + "." + s[-3:]
    try:
        return float(s)
    except ValueError:
        return None


def parse_digital_flow(raw, regex):
    """Parse the instantaneous-flow line (m³/h).

    Accepts both dotted (`"00.125"`) and dotless (`"00125"`) forms — mirrors
    parse_digital_total because Vision routinely drops the small baseline
    decimal dot on 7-segment LCDs. When the regex matches but no "." is
    present, the decimal is injected three places from the right (the meter's
    fractional-digit count is a physical property, same as the total line).
    """
    if raw is None:
        return None
    s = raw.strip()
    if not regex.match(s):
        return None
    if "." not in s:
        s = s[:-3] + "." + s[-3:]
    try:
        return float(s)
    except ValueError:
        return None
