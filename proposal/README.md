# Proposal: how to compile and submit

No LaTeX is installed on this machine, so compile on Overleaf.

1. Go to https://www.overleaf.com/latex/templates and search "ACL" — open the
   official **ACL Rolling Review / ACL 2023+ template** (it contains `acl.sty`
   and `acl_natbib.bst`). Alternatively download it from
   https://github.com/acl-org/acl-style-files and upload the zip.
2. Replace the template's `acl_latex.tex` with `proposal.tex` from this folder
   (or paste its contents) and upload `references.bib` as `references.bib`.
3. Keep `\usepackage[review]{acl}` — that is the blind review version the
   course asks for (no author names, line numbers on).
4. Fill in the Team ID in the `\author{}` line.
5. Check the page count. The limit is **2 pages**. If it spills over, trim the
   Related Work paragraph or the milestones table first; keep the four
   approach paragraphs intact.
6. Submit the PDF to **both** OpenReview (deadline Nov 2, 11:59pm, no
   extensions) and Canvas.

Things the team should confirm before submission:

- The four member names and the Team ID in the OpenReview form (not in the PDF).
- Whether anyone has a personal Google AI Studio key; otherwise A4 uses the
  reduced-subset fallback already described in the proposal.
- Great Lakes allocation: a `gpu` partition job with one A40/A100 is enough for
  7--12B inference and LoRA.
