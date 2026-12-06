# Reports

- [Project report](project-report.pdf): data, architecture, reference training
  curves, all ten supplied held-out comparisons, KID, and limitations.
- [Separate theory answers](theory-answers.pdf): the seven conceptual prompts.
- [Reference provenance](reference-provenance.json): hashes of the user-supplied
  notebook, modules, and embedded figures used in the analysis.

The figures and numerical results come from the supplied reference execution.
Its checkpoint and complete run output were not supplied. They have not been
independently reproduced, and no new Kaggle execution is claimed.

Both PDFs use the previous assignment's page design. Rebuild with `make -C Latex`
from the repository root. Sources are `Latex/report.tex` and `Latex/theory.tex`.
