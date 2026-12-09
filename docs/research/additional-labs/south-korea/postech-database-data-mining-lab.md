# POSTECH Database and Data Mining Lab

Reviewed 4 December 2026. The lab's publications include relational query interfaces, graph processing and mixed table-text retrieval. These papers focus on executable answers and the quality of the evidence that supports them. [Official lab publication list](https://dslab.postech.ac.kr/publications/) · [POSTECH graduate school research announcement](https://ai.postech.ac.kr/research/view/id/853)

## KR2-03 SPARTA and mixed table-text evidence

**Paper.** Sungho Park, Jueun Kim and Wook-Shin Han, *SPARTA: Scalable and Principled Benchmark of Tree-Structured Multi-hop QA over Text and Tables*, ICLR 2026. The paper lists POSTECH in Pohang, Republic of Korea, and the lab publication page identifies it as the lab's work. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ed165f2ff227cf36c7e3ef88957dadd9-Abstract-Conference.html) · [Official research project](https://sparta.postech.ac.kr/)

**Method and result.** SPARTA uses a reference fact database and executable queries to generate and check compositional table–text questions. In Section 4.4 and Table 6, HProPro's token F1 was 45.2 in the table-only category and 16.3 on questions requiring table–text cross reasoning. ODYSSEY scored 39.2 and 28.6, respectively. These comparisons describe categories in the SPARTA corpus and the tested models. They are not controlled measurements of deleting a passage from the same question. [Proceedings PDF, Section 4.4 and Table 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/ed165f2ff227cf36c7e3ef88957dadd9-Paper-Conference.pdf)

**AgentML improvement.** Extend a workflow's existing artifact grading to verify a small, explicitly declared chain across tables, then add text evidence via independent source IDs and exact spans. Grade the computed answer and the cited evidence separately. Treat a source document as untrusted evidence. A table–text fixture can use an artificial field manual bound to equipment IDs. [Workflow grading](../../../../studio/workflow.py) · [Claim verifier](../../../../services/orchestrator_service/verification.py)

**Acceptance.** In a clean fixture, join the declared equipment key to a maintenance table and resolve a fact from the corresponding manual. Remove one join row or one relevant text span without changing a reported answer. The grader must mark the evidence failure. A decoy manual with the same keywords and a different equipment ID must be ineligible.

## KR2-04 Database-backed verification of natural-language query answers

**Paper.** Hyeonji Kim, Byeong-Hoon So, Wook-Shin Han and Hongrae Lee, *Natural language to SQL: Where are we today?*, Proceedings of the VLDB Endowment, 13(10), 1737–1750, 2020. The paper lists the first three authors at POSTECH and Hongrae Lee at Google. [PVLDB PDF and DOI](https://www.vldb.org/pvldb/vol13/p1737-kim.pdf) · [Official lab publication list](https://dslab.postech.ac.kr/publications/)

**Method and result.** A common comparative framework evaluated eleven techniques on more than ten benchmarks. The authors show how string or parse-tree equality rejects semantically equivalent queries, while matching one database instance can fail to reveal a semantic difference. The paper combines database testing and query-rewrite ideas to improve evaluation. The study's models and measurements describe its benchmark suite and 2020 systems. A finite collection of fixture databases cannot prove arbitrary query equivalence. [Paper, Sections 1 and 3](https://www.vldb.org/pvldb/vol13/p1737-kim.pdf)

**AgentML improvement.** Verify declared executable operators on versioned source rows and add counterexample data for assertions that otherwise match by accident. Start with typed keys and built-in aggregations. Multiple execution fixtures strengthen error detection. [Workflow grader](../../../../studio/workflow.py)

**Acceptance.** Use a clean database where an incorrect filter happens to reproduce the correct total. A second fixture with independent predicate values must distinguish the wrong and correct plans. An equivalent reorder of independent predicates should continue to pass on both fixtures.
