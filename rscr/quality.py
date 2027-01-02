"""Recording checks shared by every RSCR comparison. Loads no data on import."""
from ber.features import measure

# Same screen as BER: a real cut is never made while standing still.
MIN_BREAK_SPEED_YPS = 1.0


def has_usable_stem(row):
    """Return whether an attempt has a trustworthy end to its stem.

    Without a detected break, or with one placed where the receiver is barely
    moving, the stem would include the turn and whatever follows it.
    GO has no break by design, so its whole recording is the stem.
    """
    if row.route_ran == "GO":
        return True
    peak_speed = measure(row).get("peak_break_speed")
    return peak_speed is not None and peak_speed >= MIN_BREAK_SPEED_YPS


def usable_attempts(attempts):
    """Drop attempts whose stem cannot be separated from the break."""
    keep = [has_usable_stem(row) for row in attempts.itertuples()]
    return attempts.loc[keep]
