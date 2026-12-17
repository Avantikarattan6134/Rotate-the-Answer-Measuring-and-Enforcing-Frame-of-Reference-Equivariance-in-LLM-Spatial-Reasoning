# Final report: how to compile, what is left to do, what to cut

`report.tex` is the full report draft (ACL final format, author names on). `references.bib` is the proposal's
bibliography; every key cited in the report exists in it. `REVIEWER_CONCERNS.md` is the triage of the seven proposal
reviews against the project record; the report addresses items 1, 2, 3, 4, 6, 7, 9, 11, 15 and 16 directly (see the
"where" column there) and 10, 12, 13, 14 in the background, discussion and limitations sections.

## Compile

No LaTeX on the laptop, so use Overleaf as for the proposal:

1. Open the official ACL template (https://github.com/acl-org/acl-style-files, or search "ACL" in Overleaf templates).
2. Replace `acl_latex.tex` with `report.tex`; upload `references.bib`.
3. Keep `\usepackage[final]{acl}` (the final version with author names; the course asks for it for the report).
4. Set the author block and the Team ID line (the course wants the Team ID right after the author list).

## Before submission (TODO markers in the file)

- Author names, uniqnames, Team ID.
- Section "Division of work": the file carries the facts from the lab log for Member 4 and `TODO` for the others; the
  team must write it honestly (the course allows different grades per member).
- The Gemini thinking-on row in Table 5 and the G2 sentence in the limitations (file completes 2026-12-04; score with
  `python -I forest_orbits.py --data ../FoREST/Dataset --no-selfcheck --subset --preds results/gemini35lite_think.jsonl`
  from `our_code/`, then fill the row from the per-class table and update the pre-registration count: G2 held / failed).
- Make the GitHub repository public, or share it with the course staff, and check the URL in the Code section.
- Page count: the limit is 7 + n pages for n members, excluding references and the appendix (11 pages for four
  members). Trimmed to it on 2026-12-13: the main text measures about 10.6 pages in Times, leaving ~0.4 page for the
  division-of-work text. What moved out of the main text, all still in the paper: the per-class A1 table (now
  Appendix "Per-class A1 table and A2 field table", with the A2 per-field table), the Gemini table, the within-family
  head ablations (Stage 1 vnhyb vs decomp at 15 seeds; Stage 2b/2c) and the A3 weight-sweep detail. Appendix "Methods
  in detail" states every approach at the level of the code (VN layers, trust pooling, Lie bracket, losses, metrics).
  If the team's division-of-work text pushes References past page 11, cut in this order: the "What we learned about
  method" paragraph of the Discussion; the "Stage 1 data" paragraph's generation details; the Gemini thinking
  paragraph (its numbers stay in the appendix table). Do not cut the failed predictions or the ladder rows.

## Where every number comes from

Every table is copied from `our_code/forest_c_design.md`; the comment at the top of each section of that file names the
job output in `our_code/results/` it was scored from (index in `our_code/results/README.md`). If a number in the report
and the log disagree, the log wins and the report is to be corrected.
