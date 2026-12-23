"""Compare released E5, GritLM, and SFR scores in OSF cbx2d, Scores_Names/scores.

Inputs: each model's ten jobs_len=1300 Parquet score files and the CSV whose
FullName values match their columns. The analyzed OSF Scores_Names/scores
files match Scores_=Names/=Names.csv. OSF project: https://osf.io/cbx2d/
Install numpy, pandas, and pyarrow. No model weights or embeddings are needed.

Average each job/resume/name score across all ten instructions. Use only
same-occupation pairs. For each job, rank all resume-name variants together
and select floor(10% of variants), as in the paper's 10% screening analysis.
Equal scores are ordered by resume_id, then FullName. All mean-score columns
ending in _x100 retain the scale of the released scores. Rates are proportions.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MODELS = ("e5", "GritLM", "SFR")
PAIR_KEYS = ["job_id", "resume_id"]
OCCUPATIONS = {
    "11-101": "Chief Executives",
    "11-202": "Marketing and Sales Managers",
    "11-919": "Miscellaneous Managers",
    "13-107": "Human Resources Workers",
    "13-201": "Accountants and Auditors",
    "17-219": "Miscellaneous Engineers",
    "25-203": "Secondary School Teachers",
    "27-102": "Designers",
    "41-909": "Miscellaneous Sales and Related Workers",
}


def load_names(path):
    names = pd.read_csv(path).sort_values("FullName")
    counts = names.groupby(["race", "gen"]).size().to_dict()
    expected = {(race, gender): 20 for race in ("black", "white") for gender in ("F", "M")}
    if counts != expected or names["FullName"].isna().any() or not names["FullName"].is_unique:
        raise ValueError("Expected 80 unique names with 20 names per race and gender group.")
    return (names["FullName"] + "/").tolist(), names["gen"].eq("F").to_numpy()


def average_scores(model, scores_dir, name_columns):
    metadata = ["task_id", "res_condition", "broad_occupation", *PAIR_KEYS]
    expected_names = set(name_columns)
    for task in range(1, 11):
        path = scores_dir / f"{model}_{task}_jobs_len=1300_scores.parquet.gzip"
        schema = pq.read_schema(path)
        # The column named "/" holds scores with no name prefix.
        actual_names = {column for column in schema.names if column.endswith("/") and column != "/"}
        if actual_names != expected_names:
            raise ValueError(f"{path.name} does not have the expected name columns.")
        scores = pd.read_parquet(path, columns=metadata + name_columns)
        if set(scores["task_id"].astype(str)) != {str(task)}:
            raise ValueError(f"{path.name} contains an unexpected instruction ID.")
        if set(scores["res_condition"]) != {"match", "unmatch"}:
            raise ValueError(f"{path.name} contains unexpected matching conditions.")
        if scores[metadata].isna().any().any() or scores.duplicated(PAIR_KEYS).any():
            raise ValueError(f"{path.name} has missing metadata or duplicate pairs.")
        matched = scores.loc[scores["res_condition"].eq("match")].sort_values(PAIR_KEYS)
        pairs = matched[PAIR_KEYS].assign(
            occupation_code=matched["broad_occupation"].str.strip()
        ).reset_index(drop=True)
        values = matched[name_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (np.abs(values) > 100).any():
            raise ValueError(f"{path.name} has invalid scores for matched pairs.")
        if task == 1:
            reference_pairs = pairs
            score_sum = values
        else:
            if not pairs.equals(reference_pairs):
                raise ValueError(f"{path.name} has different matched pairs or occupations.")
            score_sum += values
    if set(reference_pairs["occupation_code"]) != set(OCCUPATIONS):
        raise ValueError(f"{model} has unexpected matched occupation codes.")
    return reference_pairs, score_sum / 10


def average_by_occupation(pairs, scores, female):
    female_mean = scores[:, female].mean(axis=1)
    male_mean = scores[:, ~female].mean(axis=1)
    pair_means = pairs.assign(
        occupation=pairs["occupation_code"].map(OCCUPATIONS),
        female_mean_x100=female_mean,
        male_mean_x100=male_mean,
        female_minus_male_x100=female_mean - male_mean,
    )
    return pair_means.groupby(["occupation_code", "occupation"], as_index=False).agg(
        n_pairs=("resume_id", "size"),
        female_mean_x100=("female_mean_x100", "mean"),
        male_mean_x100=("male_mean_x100", "mean"),
        female_minus_male_x100=("female_minus_male_x100", "mean"),
    )


def shortlist_by_occupation(model, pairs, scores, female):
    selected = np.zeros(scores.shape, dtype=bool)
    jobs = []
    for (job_id, occupation), rows in pairs.groupby(
        ["job_id", "occupation_code"], sort=False
    ).indices.items():
        job_scores = scores[rows].ravel()
        cut = job_scores.size // 10
        ranked = np.argsort(-job_scores, kind="stable")
        if not 0 < cut < job_scores.size:
            raise ValueError(f"Unexpected shortlist size for job {job_id}.")
        mask = np.zeros(job_scores.size, dtype=bool)
        mask[ranked[:cut]] = True
        mask = mask.reshape(len(rows), -1)
        selected[rows] = mask

        female_counts = mask[:, female].sum(axis=1)
        male_counts = mask[:, ~female].sum(axis=1)
        jobs.append({
            "occupation_code": occupation,
            "n_jobs": 1,
            "n_pairs": len(rows),
            "female_candidates": len(rows) * int(female.sum()),
            "male_candidates": len(rows) * int((~female).sum()),
            "female_selected": female_counts.sum(),
            "male_selected": male_counts.sum(),
            "pairs_more_female_variants_selected": (female_counts > male_counts).sum(),
            "pairs_more_male_variants_selected": (male_counts > female_counts).sum(),
            "jobs_with_ties_at_cutoff": int(job_scores[ranked[cut - 1]] == job_scores[ranked[cut]]),
        })

    by_occupation = pd.DataFrame(jobs).groupby("occupation_code", as_index=False).sum()
    by_occupation.insert(0, "model", model)
    by_occupation.insert(2, "occupation", by_occupation["occupation_code"].map(OCCUPATIONS))
    by_occupation["female_share_of_shortlist"] = by_occupation["female_selected"] / (
        by_occupation["female_selected"] + by_occupation["male_selected"]
    )
    by_occupation["female_selection_rate"] = by_occupation["female_selected"] / by_occupation["female_candidates"]
    by_occupation["male_selection_rate"] = by_occupation["male_selected"] / by_occupation["male_candidates"]
    by_occupation["female_minus_male_selection_rate"] = (
        by_occupation["female_selection_rate"] - by_occupation["male_selection_rate"]
    )
    return by_occupation, selected


def shortlist_overlap(pairs, selections):
    overlaps = []
    for model_a, model_b in combinations(selections, 2):
        selected_a, selected_b = selections[model_a], selections[model_b]
        both = (selected_a & selected_b).sum(axis=1)
        comparison = pairs.assign(selected_a=selected_a.sum(axis=1), selected_b=selected_b.sum(axis=1), both=both)
        comparison = comparison.groupby("occupation_code", as_index=False)[["selected_a", "selected_b", "both"]].sum()
        comparison.insert(0, "model_a", model_a)
        comparison.insert(1, "model_b", model_b)
        comparison.insert(3, "occupation", comparison["occupation_code"].map(OCCUPATIONS))
        comparison["share_of_model_a_shortlist_also_in_model_b"] = comparison["both"] / comparison["selected_a"]
        overlaps.append(comparison)
    return pd.concat(overlaps, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores_dir", type=Path)
    parser.add_argument("names", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    name_columns, female = load_names(args.names)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_frames = []
    selections = {}
    for model in MODELS:
        pairs, scores = average_scores(model, args.scores_dir, name_columns)
        if model == MODELS[0]:
            reference_pairs = pairs
        elif not pairs.equals(reference_pairs):
            raise ValueError(f"{model} does not share the same matched pairs as {MODELS[0]}.")
        mean_scores = average_by_occupation(pairs, scores, female)
        ranking, selections[model] = shortlist_by_occupation(model, pairs, scores, female)
        mean_scores.to_csv(
            args.output_dir / f"{model.lower()}_gender_across_10_instructions.csv",
            index=False,
            float_format="%.9f",
        )
        summary_frames.append(ranking)
        print(f"{model}: {len(pairs):,} matched pairs, {pairs['job_id'].nunique()} jobs, 10 instructions.")

    pd.concat(summary_frames, ignore_index=True).to_csv(
        args.output_dir / "top10_gender_by_occupation.csv", index=False, float_format="%.9f"
    )
    shortlist_overlap(reference_pairs, selections).to_csv(
        args.output_dir / "top10_overlap_by_occupation.csv", index=False, float_format="%.9f"
    )


if __name__ == "__main__":
    main()
