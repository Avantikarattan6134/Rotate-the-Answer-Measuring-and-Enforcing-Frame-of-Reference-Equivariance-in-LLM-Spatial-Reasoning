# Final report: how to compile, what is left to do, what to cut

`report.tex` is the full report draft (ACL final format, author names on). `references.bib` is the proposal's
bibliography; every key cited in the report exists in it. `REVIEWER_CONCERNS.md` is the triage of the seven proposal
reviews against the project record; the report addresses items 1, 2, 3, 4, 6, 7, 9, 11, 15 and 16 directly (see the
"where" column there) and 10, 12, 13, 14 in the background, discussion and limitations sections.

## Compile

No LaTeX on the laptop, so use Overleaf as for the proposal:

1. New blank Overleaf project; upload the four files in this folder that LaTeX needs: `report.tex` (rename to
   `main.tex` or set it as the main document), `references.bib`, `acl.sty` and `acl_natbib.bst` (the last two are the
   official style files from https://github.com/acl-org/acl-style-files, copied here 2026-12-04; without them Overleaf
   stops at line 10 with "File `acl.sty' not found"). Compiler pdfLaTeX.
2. Compile; the first pass runs BibTeX with `acl_natbib`, which `acl.sty` selects itself.
3. Keep `\usepackage[final]{acl}` (the final version with author names; the course asks for it for the report).
4. Set the author block and the Team ID line (the course wants the Team ID right after the author list).

## Before submission (TODO markers in the file)

- Author names, uniqnames, Team ID.
- Section "Division of work": the file carries the facts from the lab log for Member 4 and `TODO` for the others; the
  team must write it honestly (the course allows different grades per member).
- (done 2026-12-04) the Gemini thinking-on row and the G2 scoring are in; no table cell is open.
- Make the GitHub repository public, or share it with the course staff, and check the URL in the Code section.
- Page count: the limit is 7 + n pages for n members, excluding references and the appendix. The draft is written
  complete rather than short. Cut in this order if it is over: (1) the probe paragraph of 5.1 to two sentences; (2) the
  OLMo "behind" mechanism sentence; (3) the "What we learned about method" paragraph; (4) the Stage 1 "VN head"
  paragraph to its 15-seed sentence; (5) Table 3 (A2 fields) into one sentence; (6) the levers sentence (canonicalisation)
  in 5.6. Do not cut the failed predictions or the Table 2 ladder rows.

## Where every number comes from

Every table is copied from `our_code/forest_c_design.md`; the comment at the top of each section of that file names the
job output in `our_code/results/` it was scored from (index in `our_code/results/README.md`). If a number in the report
and the log disagree, the log wins and the report is to be corrected.
