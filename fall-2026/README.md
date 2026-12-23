# Fall 2026 progress report

[Read the report](report/report.pdf) · [LaTeX source](report/main.tex) · [Analysis scripts](code/) · [Detailed results](results/)

This stage starts with the [similarity scores released by Wilson and Caliskan](https://osf.io/cbx2d/). I averaged each score across ten instructions, compared resumes and jobs within the same occupation, and selected the top 10% of resume versions for each job. Each version pairs one resume with one name. I used the 1,300 token setting for all three models.

## Reading the results

| File | What it shows |
| --- | --- |
| [Table 3.1](tables/table_3_1.csv) | Number of occupations out of nine where each group had a higher mean score or selection rate |
| [Table 3.2](tables/table_3_2.csv) | Percentage of each group's resume versions selected across all nine occupations |
| [Table 3.3](tables/table_3_3.csv) | Selection rate for White-associated names minus the rate for Black-associated names, in percentage points |
| [Model overlap](tables/model_overlap.csv) | Percentage of selected versions shared by each pair of models |

The group labels describe associations with names. For Table 3.2, I divided each group's total number of selected versions by its total number of eligible versions across jobs. In the detailed results, rates are proportions, columns ending in `_pp` use percentage points, and `_x100` scores retain the authors' scale.

## Rebuild the four summary files

From this folder, run the following command with Python 3.9 or later. It uses the included CSVs and the Python standard library.

```sh
python3 code/summarize_tables.py
```

This rewrites the four files in `tables/`. The tables in `report/main.tex` are entered directly. Update them separately if the values change and compile the source twice with pdfLaTeX.

## Repeat the analysis from the released scores

Download the two name lists and the score files from [OSF](https://osf.io/cbx2d/). For each condition, save all ten files per model for e5, GritLM, and SFR, for a total of 60 files. Keep the original filenames, such as `e5_1_jobs_len=1300_scores.parquet.gzip`. Use separate directories because the filenames repeat.

| Condition | OSF score folder | Local score folder | OSF name file → local copy |
| --- | --- | --- | --- |
| Proportional | `Scores_Names/scores` | `data/proportional/` | `=Names.csv` → `data/proportional_names.csv` |
| Frequency matched | `Scores_=Names/scores` | `data/matched/` | `Names.csv` → `data/frequency_matched_names.csv` |

The filenames can be misleading. I paired each list with the score columns that contain the same 80 names. The scripts check this match. Keep the downloaded files local.

```sh
python3 -m pip install -r requirements.txt
python3 code/analyze_e5_gritlm_sfr.py data/proportional data/proportional_names.csv --output-dir reproduced
python3 code/analyze_race_intersectionality.py data/proportional data/proportional_names.csv --output-dir reproduced
python3 code/analyze_name_frequency.py data/proportional data/proportional_names.csv data/matched data/frequency_matched_names.csv --output-dir reproduced
```

Compare the nine generated files in `reproduced/` with their counterparts in `results/`. The summary script always reads `results/`.

## What I checked

The gender branch of the released `plot_selection` function switched the F and M labels. I used the `gen` field from the name lists to group the scores. The gender comparisons here are descriptive. Repeating the original statistical tests is a separate step.

The two `original_e5_race_check` files record a separate check using the [authors' code](https://github.com/kyrawilson/Resume-Screening-Bias). They cover E5 only, with race as the grouping variable and a 10% cutoff for each name set. W and B give each group's share of all selected versions. I checked which group had the larger share in each occupation. The three scripts above do not generate these two files.
