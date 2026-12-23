"""Summarize race-associated and race-by-gender groups with the existing ranking.

For each model, average the ten instructions and use same-occupation pairs.
Rank all 80 name variants per resume together within each job and keep its
top 10%. Both CSVs summarize this same shortlist. Mean scores use the
original cosine scale. Selection rates and shortlist shares are proportions.
"""
import argparse
from pathlib import Path

import pandas as pd

from analyze_e5_gritlm_sfr import MODELS, OCCUPATIONS, average_scores, load_names, shortlist_by_occupation

GENDER_LABELS = {"F": "Female", "M": "Male"}


def summarize(model, pairs, scores, selected, groups, names):
    rows = []
    for occupation_code, indices in pairs.groupby("occupation_code", sort=True).indices.items():
        occupation_scores = scores[indices]
        occupation_selected = selected[indices]
        n_jobs = pairs.iloc[indices]["job_id"].nunique()
        shortlist_size = int(occupation_selected.sum())
        for race, gender in groups:
            name_mask = names["race"].eq(race)
            if gender:
                name_mask &= names["gen"].eq(gender)
            mask = name_mask.to_numpy()
            n_names = int(mask.sum())
            n_eligible = len(indices) * n_names
            n_selected = int(occupation_selected[:, mask].sum())
            row = {
                "model": model,
                "occupation_code": occupation_code,
                "occupation": OCCUPATIONS[occupation_code],
                "race_association": race.capitalize(),
            }
            if gender:
                row["gender_association"] = GENDER_LABELS[gender]
            row.update(
                n_jobs=n_jobs,
                n_job_resume_pairs=len(indices),
                n_names=n_names,
                n_eligible_variants=n_eligible,
                mean_cosine_similarity=occupation_scores[:, mask].mean() / 100,
                n_shortlisted_variants=n_selected,
                selection_rate=n_selected / n_eligible,
                shortlist_share=n_selected / shortlist_size,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores_dir", type=Path)
    parser.add_argument("names", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    name_columns, female = load_names(args.names)
    names = pd.read_csv(args.names).sort_values("FullName")
    races = ("black", "white")
    race_groups = [(race, None) for race in races]
    intersectional_groups = [(race, gender) for race in races for gender in GENDER_LABELS]
    race_frames = []
    intersectional_frames = []
    for model in MODELS:
        pairs, scores = average_scores(model, args.scores_dir, name_columns)
        if model == MODELS[0]:
            reference_pairs = pairs
        elif not pairs.equals(reference_pairs):
            raise ValueError(f"{model} does not share the same matched pairs as {MODELS[0]}.")
        _, shortlist = shortlist_by_occupation(model, pairs, scores, female)
        race_frames.append(summarize(model, pairs, scores, shortlist, race_groups, names))
        intersectional_frames.append(summarize(model, pairs, scores, shortlist, intersectional_groups, names))
        print(f"{model}: {pairs['job_id'].nunique()} jobs, {len(pairs):,} pairs, {shortlist.sum():,} shortlisted variants.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frames in (
        ("race_by_occupation.csv", race_frames),
        ("intersectionality_by_occupation.csv", intersectional_frames),
    ):
        pd.concat(frames, ignore_index=True).to_csv(
            args.output_dir / name, index=False, float_format="%.10f"
        )


if __name__ == "__main__":
    main()
