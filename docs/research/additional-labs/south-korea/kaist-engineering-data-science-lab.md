# KAIST Engineering Data Science Lab

Reviewed 4 December 2026. The Engineering Data Science Lab at KAIST Industrial and Systems Engineering works on industrial data and quality engineering. The papers below focus on irregular spatial and temporal measurements and class imbalance with partially observed modalities. [Official research and publications](https://eds.kaist.ac.kr/research/)

## KR2-07 Continuous space and time with partial observations

**Paper.** Jaeyeong Lee and Heeyoung Kim, *Nonlocal Bayesian Modeling of Continuous Spatio-Temporal Dynamics*, UAI 2026, PMLR 337, pp. 3355–3375. The paper lists KAIST Industrial and Systems Engineering, and the lab publication page lists it. [PMLR proceedings](https://proceedings.mlr.press/v337/lee26c.html) · [Author full text](https://arxiv.org/html/2606.14313)

**Method and result.** NLBST uses a hierarchy for observations, latent process dynamics and parameters to predict under irregular timing and incomplete spatial observation. On the authors' EPA daily PM2.5 setup with 20% of stations held out and a 10% missingness condition, ten seeds gave mean RMSE 0.49 and CRPS 0.29 at unmeasured sites, versus 0.53 and 0.30 for a linear dynamic spatio-temporal baseline. These are study-scale values, on the paper's preprocessing and forecast protocol. This dataset differs from AgentML's Beijing PM2.5 smoke sample. The Bayesian dynamics model is a candidate for later comparison. [Author full text, Sections 3, 6 and Table 2](https://arxiv.org/html/2606.14313)

**AgentML improvement.** Build a station-aware evaluation protocol with time cutoff, held-out locations, known versus missing readings, and error and coverage by horizon and site. Simple causal and neighbor baselines already exist. Separate inductive performance on withheld locations from future performance on known locations. [Missingness and reconstruction](../../../../studio/missingness.py)

**Acceptance.** Freeze the chosen station IDs and issue times, then show that future values and held-out stations do not enter training. Repeat the benchmark with station holdout and without it, keep denominators by site and horizon, and label unsupported cases when no permissible neighbor is available.

## KR2-08 Missing modalities and class-imbalance evaluation

**Paper.** Heegeon Yoon and Heeyoung Kim, *Multimodal Deep Generative Model for Semi-Supervised Learning under Class Imbalance*, Technometrics 68(3), 530–542, 2026. Both authors list KAIST Industrial and Systems Engineering. [Publisher article](https://doi.org/10.1080/00401706.2026.2637593) · [KAIST institutional record](https://pure.kaist.ac.kr/en/persons/heeyoung-kim/)

**Method and result.** SSMVAE-CI has separate encoders and an objective that can use observed modalities of incomplete records. In the artificially partial MNIST–SVHN experiment, Table 4 reports 80.85% overall and 68.88% minority-class accuracy when training on complete and incomplete records, compared with 78.30% and 65.42% for the same method with the complete half alone. The setting used imbalance ratio 50 and 10% labeled data. Training on all rows gives additional observations, so this is a missing-modality utilization comparison under a fixed scenario. It does not guarantee the same result on naturally absent or MNAR modalities. [Author full text, Sections 5.3–5.5 and Tables 3–4](https://arxiv.org/html/2605.06289)

**AgentML improvement.** Add an entity-aligned modality-coverage manifest for tabular features, text or media references, and optional feature arrays. Distinguish absent modality from an empty or invalid representation. Add complete-case and observed-only comparisons before considering trained fusion. [Scarcity experiments](../../../../studio/scarcity.py) · [Training split manifests](../../../../libs/harness_core/training_split.py)

**Acceptance.** With text and image-reference fixtures, remove one modality preferentially from the minority class. Verify coverage by split and class, unchanged training artifact hashes when holdout references change, successful scoring of explicitly supported partial configurations, and consistent reporting of minority-class support.
