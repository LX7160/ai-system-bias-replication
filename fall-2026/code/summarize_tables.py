"""Build the tables from occupation CSVs."""
import csv
from pathlib import Path
from itertools import combinations

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("E5", "GritLM", "SFR")


def read_rows(stem):
    with (ROOT / "results" / (stem + ".csv")).open(newline="") as source:
        return list(csv.DictReader(source))


def write_rows(stem, rows):
    target = ROOT / "tables" / (stem + ".csv")
    target.parent.mkdir(exist_ok=True)
    with target.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def percent(rows, numerator, denominator):
    selected = sum(int(row[numerator]) for row in rows)
    total = sum(int(row[denominator]) for row in rows)
    return f"{100 * selected / total:.2f}"


def summarize():
    counts, rates, gaps, overlap = [], [], [], []
    gender = read_rows("top10_gender_by_occupation")
    race = read_rows("name_frequency_race_gaps")
    groups = read_rows("intersectionality_by_occupation")
    pairs = read_rows("top10_overlap_by_occupation")
    for model in MODELS:
        means = read_rows(model.lower() + "_gender_across_10_instructions")
        selection = [r for r in gender if r["model"].lower() == model.lower()]
        race_rows = [r for r in race if r["model"].lower() == model.lower()]
        occupations = [r for r in race_rows if r["occupation_code"] != "all"]
        overall, = [r for r in race_rows if r["occupation_code"] == "all"]
        if not len(means) == len(selection) == len(occupations) == 9:
            raise ValueError(f"Expected nine occupations for {model}")
        gap = "white_minus_black_selection_rate_pp_"
        counts.append({
            "model": model,
            "women_higher_mean": sum(float(r["female_minus_male_x100"]) > 0 for r in means),
            "women_higher_rate": sum(int(r["female_selected"]) > int(r["male_selected"]) for r in selection),
            "white_higher_mean": sum(float(r["white_minus_black_mean_cosine_proportional"]) > 0 for r in occupations),
            "white_higher_rate": sum(float(r[gap + "proportional"]) > 0 for r in occupations),
        })
        rates_row = {"model": model}
        for race_group in ("Black", "White"):
            for gender_group in ("Female", "Male"):
                rows = [r for r in groups if r["model"].lower() == model.lower()
                        and r["race_association"] == race_group and r["gender_association"] == gender_group]
                if len(rows) != 9:
                    raise ValueError("Missing occupation in a name group")
                rates_row[f"{race_group}_{gender_group}_pct"] = percent(
                    rows, "n_shortlisted_variants", "n_eligible_variants")
        rates.append(rates_row)
        gaps.append({"model": model, "proportional_pp": f'{float(overall[gap + "proportional"]):+.2f}',
                     "matched_pp": f'{float(overall[gap + "frequency_matched"]):+.2f}'})
    for first, second in combinations(MODELS, 2):
        rows = [r for r in pairs if {r["model_a"].lower(), r["model_b"].lower()}
                == {first.lower(), second.lower()}]
        if len(rows) != 9 or any(r["selected_a"] != r["selected_b"] for r in rows):
            raise ValueError("Check model overlap counts")
        overlap.append({"model_a": first, "model_b": second,
                        "overlap_pct": percent(rows, "both", "selected_a")})
    write_rows("table_3_1", counts)
    write_rows("table_3_2", rates)
    write_rows("table_3_3", gaps)
    write_rows("model_overlap", overlap)


if __name__ == "__main__":
    summarize()
