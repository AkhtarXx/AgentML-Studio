# KAIST Data Mining Lab led by Kijung Shin

Reviewed 4 December 2026. Kijung Shin lists graph algorithms, network science, recommendations and data mining as research interests. His Data Mining Lab is distinct from Jinwoo Shin's KAIST AGI-LAB in the earlier dossier. The two papers below cover dynamic edge streams and graph-level anomalies with attributes and structure. [Group site](https://sites.google.com/view/kaistdata) · [Kijung Shin's KAIST research page](https://dmlab.kaist.ac.kr/~kijungs/)

## KR2-05 SLADE and chronological relationship features

**Paper.** Jongha Lee, Sunwoo Kim and Kijung Shin, *SLADE: Detecting Dynamic Anomalies in Edge Streams without Labels via Self-Supervised Learning*, KDD 2024, pp. 1506–1517. All three authors list KAIST. [KAIST publication record](https://pure.kaist.ac.kr/en/publications/slade-detecting-dynamic-anomalies-in-edge-streams-without-labels-/) · [Publisher DOI](https://doi.org/10.1145/3637528.3671845)

**Method and result.** The method compares changes in time-dependent node representations and how well recent interactions estimate a longer-term pattern. It uses recent neighbors in scoring and tests on Wikipedia, Reddit, Bitcoin-Alpha and Bitcoin-OTC. In Table 2, SLADE's full configuration reported AUC of 72.19 ± 0.60 on Reddit. The configuration retaining only the temporal-contrast loss and its score reported 48.89 ± 1.53. The result concerns dynamic node anomaly detection; the four tasks differ in label construction. An anomalous interaction statistic alone cannot establish intent or confirm fraud. [Author full text, Sections 4–6 and Table 2](https://arxiv.org/html/2402.11933v3)

**AgentML improvement.** Define a read-only temporal edge representation with declared source, destination and occurrence/availability times. For a baseline, compute strictly past neighbor counts and recency, and report cold-start rows separately. Start with point-in-time relation aggregation and a graph-specific evaluation fixture. [Split manifests](../../../../libs/harness_core/training_split.py) · [Training artifacts](../../../../studio/trainer.py)

**Acceptance.** Shuffle rows, add ties and append future edges. Replaying the same logical cutoff should preserve the derived features for earlier records. Reject or explicitly hold out missing timestamps and unknown entity identifiers. Compare raw degree counts and the lagged baseline under the same chronological split.

## KR2-06 MuSE and distribution-aware graph diagnostics

**Paper.** Sunwoo Kim, Soo Yong Lee, Fanchen Bu, Shinhwan Kang, Kyungho Kim, Jaemin Yoo and Kijung Shin, *Rethinking Reconstruction-based Graph-Level Anomaly Detection: Limitations and a Simple Remedy*, NeurIPS 2024. The author block includes the KAIST AI graduate school and KAIST electrical engineering. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ae03bdef276132fae089692445725635-Abstract-Conference.html) · [Official lab poster](https://dmlab.kaist.ac.kr/~kijungs/posters/museNeurIPS2024.pdf)

**Method and result.** The paper demonstrates a reconstruction flip, where anomalous graphs can be easier to reconstruct than normal graphs. MuSE summarizes errors for attributes and structure with several aggregation statistics. In Table 1, averaged test AUROC ranking across ten datasets was 2.2 for MuSE across eighteen compared approaches and variants. Simulated graph anomalies were defined from classification classes because suitable public graph-level ground truth was unavailable. [Author full text, Sections 3 and 5–6](https://arxiv.org/html/2410.20366)

**AgentML improvement.** Develop a graph snapshot audit with independently defined structural and attribute checks. Record zero-degree nodes, duplicate edges, components, per-entity support and robust dispersion before judging a graph anomaly. Use row-level provenance instead of dataset-level tags to connect edge and node features. [Data quality](../../../../studio/data_quality.py)

**Acceptance.** A pair of generated graphs can share edge count and average degree while differing in connected components or cross-group linkage. The audit should distinguish these graphs and show which check changed. An isolated node must be representable even when it has no edge record.
