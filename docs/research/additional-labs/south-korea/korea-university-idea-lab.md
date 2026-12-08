# Korea University Intelligent Data Science and Applications Lab

Reviewed 4 December 2026. The lab identifies search and retrieval, data and knowledge mining, and retrieval grounding among its areas. The two papers below cover retrieval across relational tables and across user context plus textual policy documents. [Official lab and research areas](https://idea.korea.ac.kr/) · [Official publication list](https://idea.korea.ac.kr/publications/)

## KR2-01 PEARL and declared relationships between tables

**Paper.** Subeen Ho, Hyeongu Kang, SeongKu Kang and Susik Yoon, *PEARL: Front-Loading Relational Chains for Multi-Hop Table Retrieval*, EMNLP 2026, pp. 57952–57976. The proceedings PDF lists all four authors in Computer Science and Engineering at Korea University. The official IDEA Lab publication list includes this collaboration. [ACL proceedings](https://aclanthology.org/2026.emnlp-main.2549/) · [Proceedings PDF](https://aclanthology.org/2026.emnlp-main.2549.pdf)

**Method and result.** PEARL builds a retrieval index offline from column subsets and joined entries along pre-identified relational paths. In the Unified setting, its adjusted Slot Recall@2 was 88.48 on SPIDER, 54.26 on MMQA, and 69.66 on BIRD. Stella-v5 obtained 85.46, 53.10, and 66.71, respectively. This adjusted metric reduces the credit a joined entry gets for covering multiple table slots. It measures retrieval under construction and budget settings chosen by the authors. Predictive utility, correct business key semantics and point-in-time feature availability require separate tests. [Author full text, Sections 3–4 and Tables 1–2](https://arxiv.org/html/2608.30291)

**AgentML improvement.** Start from explicit source datasets, versions, column mappings and relationship cardinality. Compute match and collision evidence before assembling features. A future candidate discovery step can suggest joins for review. Preserve the approved plan and input content hashes. The relationship plan can reuse the existing immutable snapshots and lineage hashes. The paper motivates surfacing relational paths. AgentML's join validation and availability rules are implementation choices. [Lake snapshots](../../../../studio/datalake.py) · [Lineage](../../../../studio/lineage.py)

**Acceptance.** Construct customer, order and order-line tables that include both the declared IDs and plausible similarly named columns. Replay the declared keys, emit matched and unmatched counts, and reject a relationship that breaks its declared target cardinality. Record row-count conservation for a left-preserving feature join and test that a stale input version invalidates the saved report.

## KR2-02 hoBIT and task-specific evidence selection

**Paper.** Yoonseo Kim, Seongmin Lee, Joongheon Kim and SeongKu Kang, *hoBIT: A Profile-Aware Retrieval-Augmented Chatbot for University Academic Advising*, EMNLP 2026 System Demonstrations, pp. 604–613. All four list Korea University. The proceedings PDF gives the first author's name as Yoonseo Kim. [ACL proceedings and PDF](https://aclanthology.org/2026.emnlp-demos.58/) · [Official publication list](https://idea.korea.ac.kr/publications/)

**Method and result.** proFILL gathers the profile attributes needed to find applicable academic rules from institutional text. It uses both structured conditions and text retrieval. With BGE-M3, its retrieval MRR was 0.665 and Recall@1 was 0.579. Removing hard filtering in that condition gave 0.475 and 0.349. These are retrieval scores on the team's academic advising evaluation. They do not estimate outcomes for arbitrary user datasets or prove that an agent can infer unprovided scope. [Author full text, Sections 3–4 and Table 2](https://arxiv.org/html/2608.26604v1)

**AgentML improvement.** Use the workflow objective and the proposed evidence requirement together. Require the requested dataset version, target and relevant time or entity key before a prediction step that depends on them. For text alongside tables, carry explicit source IDs and applicability conditions through to the report verifier. Reuse the existing clarification outcome and per-step evidence. [Typed workflow](../../../../studio/workflow.py)

**Acceptance.** Give two tasks the same natural-language question but different policy versions or scopes. Verify that the correct applicable evidence changes with the declared scope, a missing required value triggers one targeted clarification, and a correct-looking output backed by a different version fails artifact grading.
