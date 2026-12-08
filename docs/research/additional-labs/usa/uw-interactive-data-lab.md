# University of Washington Interactive Data Lab

Reviewed 4 December 2026. The Interactive Data Lab designs tools for exploring and communicating data, including transformations for hierarchical JSON and scalable visual analysis on structured data. These two projects address how a recipe is specified and how the resulting view is computed. [Official lab](https://idl.uw.edu/)

## US2-03 Sculpin

Joshua Horowitz and Jeffrey Heer list the University of Washington. Devamardeep Hayatpur and Haijun Xia list the University of California, San Diego. Published at ACM UIST 2025. [Lab publication](https://idl.uw.edu/papers/sculpin) · [Full paper and affiliations](https://hci.ucsd.edu/papers/sculpin.pdf) · [Publisher DOI](https://doi.org/10.1145/3746059.3747651)

**Evidence.** Sculpin records small, explicit selections and operations on JSON into a reusable timeline. A demonstrated data-wrangling flow restructures festival website data into GeoJSON. The evaluation uses the Technical Dimensions of Programming Systems framework. The first two authors analyzed the dimensions independently and combined their observations. The paper identifies challenges editing existing programs and translating larger goals into small steps. Its demonstrations and heuristic evaluation leave batch throughput and user efficiency as questions for AgentML. [Paper, sections 5–6 and Figure 2](https://hci.ucsd.edu/papers/sculpin.pdf)

**AgentML connection.** Add a declarative JSON-to-tabular projection beside [current ingestion](../../../../studio/datalake.py). A record path defines an array of objects, and each named output column declares an ordered path or JSON Pointer. Preserve nulls, make absent-field behavior explicit, bound input size and output row count, and record the recipe and both input and output digests. Strict paths and explicit data cardinality translate the demonstrations into a testable local baseline.

**Acceptance.** Project nested objects with repeated and special-character keys, explicit nulls, missing required fields, arrays or objects at scalar field paths, and inconsistent collection shapes. Verify that malformed or oversized input returns an error before publishing an output and that reusing the same recipe on identical bytes reproduces the rows and provenance. Test clearing and rerunning a downstream feature build from the projection rather than trusting the saved output.

## US2-04 Mosaic

Jeffrey Heer is affiliated with the University of Washington, and Dominik Moritz with Carnegie Mellon University. Their joint project is maintained by the UW Interactive Data Lab and CMU Data Interaction Group. The architecture paper appeared in IEEE Transactions on Visualization and Computer Graphics, Proc. VIS, 2024. [Lab publication and manuscript](https://idl.uw.edu/papers/mosaic) · [Project collaboration](https://idl.uw.edu/mosaic/) · [Publisher DOI](https://doi.org/10.1109/TVCG.2023.3327189)

**Evidence.** Mosaic separates view specification from data querying. A coordinator combines selections and optimizes queries against a database. The examples include interactive density maps and histograms over the 1.8-billion-record Gaia star catalog. The paper reports substantial speedups in its linked-visualization benchmark under its backing database, selected queries and optimizations. The scale of that demonstration does not establish row limits or response time for the current AgentML renderer. [Lab publication, benchmark data and article](https://idl.uw.edu/papers/mosaic)

**AgentML connection.** Extend the [chart layer](../../../../studio/charts.py) with narrowly typed aggregate view requests that run against a versioned underlying table. Keep summary counts and visualization presentation distinct, apply shared filters once, and reuse the existing minimum support policy. Report exact, sampled, and suppressed counts separately where applicable.

**Acceptance.** Compare a grouped histogram and totals from the same version and filter with a small hand-calculated fixture. When two versions have identical rows, confirm equal results and distinct provenance. Add a filtered-empty case, a sparse group, a categorical tail, and stale-cache invalidation after an input digest changes. Compare latency using a reproducible large CPU fixture before making scaling claims.
