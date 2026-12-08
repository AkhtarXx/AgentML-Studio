# University at Buffalo ODIn Lab

Reviewed 4 December 2026. The ODIn Lab runs the Vizier project with researchers at New York University and Illinois Institute of Technology. Vizier brings notebook, spreadsheet, and query workflows onto versioned artifacts and propagates concerns about data quality alongside results. [Official ODIn Lab project page](https://odin.cse.buffalo.edu/vizier/)

## US2-06 Vizier workflow provenance

Michael Brachmann, William Spoth and Oliver Kennedy list the University at Buffalo. Boris Glavic lists Illinois Institute of Technology. Heiko Mueller, Sonia Castelo, Carlos Bautista and Juliana Freire list New York University. Published at CIDR 2020 as *Your notebook is not crumby enough, REPLace it*. [Proceedings](https://vldb.org/cidrdb/2020/your-notebook-is-not-crumby-enough-replace-it.html) · [Author-hosted paper and affiliations](https://www.cs.uic.edu/~bglavic/dbgroup/assets/pdfpubls/BS20.pdf)

**Evidence.** Vizier models data and transformations as workflow artifacts. An operation can add a caveat about a value or derived result, and subsequent operations can carry that caveat. The paper demonstrates the spreadsheet, notebook, caveat and history views on the New York City Leading Causes of Death dataset. This is systems evidence for making caveats visible and inspectable. It does not establish that a general workflow engine can infer all semantic errors automatically. [Paper, Figure 1 and caveat discussion](https://www.cs.uic.edu/~bglavic/dbgroup/assets/pdfpubls/BS20.pdf)

**AgentML connection.** Carry machine-readable warning summaries from [quality checks](../../../../studio/data_quality.py), relational coverage, and ingestion projection to dependent workflow artifacts. Record warning code, emitting version and affected output scope. Keeping caveats attached to evidence makes a valid result with incomplete source coverage distinguishable from a fully supported result.

**Acceptance.** Produce an output from a legitimate no-match query and from rows with malformed event dates. Their warnings and counts should remain distinct after producing a downstream report. Recompute both outputs from pinned input versions, verify the caveat artifact is bound to the output, and keep warnings from unrelated graph branches out of that report.

## US2-07 Vizier dependency tracking

Oliver Kennedy, Boris Glavic, Juliana Freire and Mike Brachmann describe the same project in *The Right Tool for the Job: Data-Centric Workflows in Vizier*, IEEE Data Engineering Bulletin, volume 45, issue 3, 2022, pages 129–144. The official project lists the University at Buffalo, NYU and Illinois Institute of Technology collaboration. [ODIn Lab full text](https://odin.cse.buffalo.edu/papers/2022/IEEE-DEB-Vizier.pdf) · [Author publication record](https://www.cs.iit.edu/~glavic/)

**Evidence.** The design uses immutable artifact versions. Static dependency analysis over-approximates read and write sets, and runtime tracking refines those dependencies. The scheduler can reuse unaffected cells, mark stale outputs, and schedule independent cells. The article discusses the limits of dependency analysis in dynamic Python and notes that its published design errors on an undeclared dynamic read. This is a design account with examples rather than an AgentML performance study. [Paper, sections 3.2–4](https://odin.cse.buffalo.edu/papers/2022/IEEE-DEB-Vizier.pdf)

**AgentML connection.** Require every new preparation operation to declare and bind its inputs by dataset version and digest before [workflow grading](../../../../studio/workflow.py). Cache reuse, when added, should depend on operation parameters, input digest and recipe version. Keep pinned artifacts available when source data is updated and report any replay mismatch before a derived result is marked verified.

**Acceptance.** Change the contents of one source, its version, and the transform separately. Every material change should alter the relevant artifact identity or invalidate verification. Replaying identical input should be deterministic. An independent branch with unchanged inputs should retain its own artifact identity. A downstream report must fail if an input or its coverage warnings were changed.
