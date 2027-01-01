"""Export local receiver ratings using only Combine measurements and frozen models."""
from pathlib import Path

import pandas as pd

from .score import aggregate
from .features import add_components, load_combine_attempts


def main():
    _, attempts = load_combine_attempts()
    scores = aggregate(add_components(attempts))
    names = pd.read_csv("nfl-big-data-bowl-2027/players.csv", usecols=["nfl_id", "display_name"])
    years = attempts[["nfl_id", "draft_year"]].drop_duplicates()
    roster = years.merge(names, on="nfl_id", validate="one_to_one")
    detail = scores.merge(roster, on="nfl_id", how="left", validate="many_to_one")
    if detail.display_name.isna().any():
        raise ValueError("Missing receiver name")
    out = Path("outputs/ber")
    out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out / "BER_details.csv", index=False, float_format="%.6f")
    flagged = detail[detail.ber_status.ne("OK")]
    flagged.to_csv(out / "review.csv", index=False, float_format="%.6f")
    for column, filename in [("BER", "BER_ratings.csv"), ("BER_screened", "BER_screened.csv")]:
        wide = detail.pivot(index=["display_name", "nfl_id", "draft_year"],
                            columns="route_ran", values=column)
        notes = (flagged.route_ran + " - " + flagged.ber_status).groupby(flagged.nfl_id).agg(", ".join)
        wide["notes"] = wide.index.get_level_values("nfl_id").map(notes)
        wide.to_csv(out / filename, float_format="%.1f")
    print(f"{len(roster)} receivers, {scores.BER.count()} ratings, {len(flagged)} flagged")


if __name__ == "__main__":
    main()
