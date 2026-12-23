# Bias and Mitigation in AI-Based Hiring Systems

This is an ongoing independent research project for PSTAT 199 at the University of California, Santa Barbara.

## Project Overview

This project builds on my systematic review of bias and mitigation in AI-based hiring systems. I started with a study by Wilson and Caliskan (2024) to see whether changing the name on a resume affects how often the resume ranks in the top 10% for a job.

## Fall 2026 Progress

The report introduces the study design and explains how the three models compare resumes with job descriptions. It includes a worked example of math calculations using two resumes and one job description, demonstrating tokenization, attention, pooling, normalization, cosine similarity, and ranking. Simplified numbers are used to show how the calculations work.

The similarity scores released by the authors were used to compare the resumes selected by E5, GritLM, and SFR for 571 job descriptions across nine occupations. The report compares the selection rates by race, gender, and the intersection of race and gender, and examines how the results would change when using a different set of names.

The results showed that resume selection varied across models, occupations, and the names used. A detailed discussion of the results is included in the Fall 2026 report.

## Next Steps

I plan to start with a small sample of resumes and job descriptions to generate embeddings, and then compare the scores obtained with those provided by the authors. I also want to repeat the original gender tests after checking the labels and see how the results change with different resume lengths, sets of names, and selection cutoffs.

A second study from my systematic review is still under consideration. The current report covers the resume screening study only.

## Files

- [Fall 2026 progress report](fall-2026/report/report.pdf)
- [Analysis code](fall-2026/code/)
- [Analysis results](fall-2026/results/)
- [Summary tables](fall-2026/tables/)

## Original Study

Wilson, K., and Caliskan, A. (2024). [Gender, Race, and Intersectional Bias in Resume Screening via Language Model Retrieval](https://doi.org/10.1609/aies.v7i1.31748). *Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society*, 7(1), 1578–1590.

- [Authors' code](https://github.com/kyrawilson/Resume-Screening-Bias)
- [Released scores and name lists](https://osf.io/cbx2d/)
