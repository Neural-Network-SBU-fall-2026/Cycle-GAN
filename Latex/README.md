# CycleGAN report

Run `make -C Latex` from the repository root. The build writes two PDFs to
`Reports/`. The page design and student details are adapted from
`Neural-Network-SBU-fall-2026/Auto-encoder`, commit
`1e01513794d4389179cf8ded77df4cce79ba1c54`, `latex/report.tex`.

`report.tex` builds `Reports/project-report.pdf` and analyses the supplied
reference execution, its figures and tables, and all ten comparisons. The
source-document and figure hashes are in `Reports/reference-provenance.json`.
It explicitly distinguishes that record from a fresh Kaggle execution.

`theory.tex` builds the separate `Reports/theory-answers.pdf` with the seven
theory topics. The reference generator weights and complete run output were
not supplied, and a new Kaggle connection is still blocked. The PDFs do not
claim that a new model was executed or independently reproduced here.
