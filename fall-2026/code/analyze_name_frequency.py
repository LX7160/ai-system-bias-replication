"""Compare the two name-frequency conditions in the public Wilson–Caliskan scores.

The output compares the same jobs and resumes across conditions. It averages
ten instructions and ranks only named variants within each job. Selection
rates are proportions, and means are on the original cosine similarity scale.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_e5_gritlm_sfr import MODELS, average_scores, load_names, shortlist_by_occupation
from analyze_race_intersectionality import GENDER_LABELS, summarize

RACES = ("black", "white")
GROUPS = [(race, gender) for race in RACES for gender in (None, *GENDER_LABELS)]
CONDITIONS = ("proportional", "frequency_matched")


def read_name_set(path):
    columns, female = load_names(path)
    names = pd.read_csv(path).sort_values("FullName")
    if not np.isfinite(names["log_freq"]).all():
        raise ValueError(f"{path} contains missing or invalid corpus frequencies.")
    return names, columns, female


def summarize_condition(model, pairs, scores, names, female, condition):
    _, selected = shortlist_by_occupation(model, pairs, scores, female)
    per_occupation = summarize(model, pairs, scores, selected, GROUPS, names)
    counts = ["n_jobs", "n_job_resume_pairs", "n_eligible_variants", "n_shortlisted_variants"]
    group_keys = ["race_association", "gender_association"]
    per_occupation["mean_times_eligible_count"] = (
        per_occupation["mean_cosine_similarity"] * per_occupation["n_eligible_variants"]
    )
    overall = per_occupation.groupby(group_keys, dropna=False, as_index=False).agg(
        {**{key: "sum" for key in counts}, "n_names": "first", "mean_times_eligible_count": "sum"}
    )
    overall["model"] = model
    overall["occupation_code"] = "all"
    overall["occupation"] = "All occupations"
    overall["mean_cosine_similarity"] = overall["mean_times_eligible_count"] / overall["n_eligible_variants"]
    overall["selection_rate"] = overall["n_shortlisted_variants"] / overall["n_eligible_variants"]
    overall["shortlist_share"] = overall["n_shortlisted_variants"] / selected.sum()
    result = pd.concat([per_occupation, overall], ignore_index=True).drop(columns="mean_times_eligible_count")
    result.insert(1, "name_frequency_condition", condition)
    result["mean_name_log_frequency"] = [
        names.loc[
            names["race"].eq(race.lower())
            & (names["gen"].map(GENDER_LABELS).eq(gender) if pd.notna(gender) else True),
            "log_freq",
        ].mean()
        for race, gender in result[group_keys].itertuples(index=False, name=None)
    ]
    result["gender_association"] = result["gender_association"].fillna("All")
    return result


def race_gap_table(results):
    metrics = ["mean_cosine_similarity", "selection_rate", "mean_name_log_frequency"]
    index = ["model", "occupation_code", "occupation", "name_frequency_condition"]
    collapsed = results.loc[results["gender_association"].eq("All")]
    pivot = collapsed.pivot(index=index, columns="race_association", values=metrics)
    gap = pd.DataFrame({
        "white_minus_black_mean_cosine": pivot[("mean_cosine_similarity", "White")]
        - pivot[("mean_cosine_similarity", "Black")],
        "white_minus_black_selection_rate_pp": 100 * (
            pivot[("selection_rate", "White")] - pivot[("selection_rate", "Black")]
        ),
        "white_minus_black_mean_name_log_frequency": pivot[("mean_name_log_frequency", "White")]
        - pivot[("mean_name_log_frequency", "Black")],
    }).unstack("name_frequency_condition")
    for field in ("white_minus_black_mean_cosine", "white_minus_black_selection_rate_pp"):
        gap[(field, "matched_minus_proportional")] = gap[(field, "frequency_matched")] - gap[(field, "proportional")]
    gap.columns = ["_".join(column) for column in gap.columns]
    return gap.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proportional_scores", type=Path)
    parser.add_argument("proportional_names", type=Path)
    parser.add_argument("matched_scores", type=Path)
    parser.add_argument("matched_names", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    folders = (args.proportional_scores, args.matched_scores)
    name_sets = [read_name_set(path) for path in (args.proportional_names, args.matched_names)]
    name_frames = [entry[0] for entry in name_sets]
    black_names = [set(names.loc[names["race"].eq("black"), "FullName"]) for names in name_frames]
    if black_names[0] != black_names[1]:
        raise ValueError("The two conditions must use the same Black-associated names.")
    log_frequency_means = [names.groupby("race")["log_freq"].mean() for names in name_frames]
    gaps = [means["white"] - means["black"] for means in log_frequency_means]
    if not abs(gaps[1]) < abs(gaps[0]):
        raise ValueError("The frequency-matched name set should have the smaller log-frequency gap.")

    frames = []
    reference_pairs = None
    for model in MODELS:
        condition_scores = []
        for condition, folder, (names, columns, female) in zip(CONDITIONS, folders, name_sets):
            pairs, scores = average_scores(model, folder, columns)
            if reference_pairs is None:
                reference_pairs = pairs
            elif not pairs.equals(reference_pairs):
                raise ValueError(f"{model} {condition}: job-resume pairs or occupations differ.")
            frames.append(summarize_condition(model, pairs, scores, names, female, condition))
            condition_scores.append(scores)
        common = sorted(set(name_sets[0][1]) & set(name_sets[1][1]))
        columns_a, columns_b = [entry[1] for entry in name_sets]
        shared_difference = condition_scores[0][:, [columns_a.index(c) for c in common]] - (
            condition_scores[1][:, [columns_b.index(c) for c in common]]
        )
        print(f"{model}: {len(pairs):,} matched pairs per condition. "
              f"Shared names: {len(common)}. Max absolute mean-score difference on shared names: "
              f"{np.abs(shared_difference).max() / 100:.8g}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(args.output_dir / "name_frequency_groups.csv", index=False, float_format="%.10f")
    race_gap_table(combined).to_csv(
        args.output_dir / "name_frequency_race_gaps.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()
