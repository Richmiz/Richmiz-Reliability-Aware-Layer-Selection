# Reliability-Aware Layer Selection for Parameter-Efficient Adaptation under Distribution Shift

**Prepared for:** Richmond Ampah-Mensah  
**Date:** 15 December 2026  
**Status:** Preliminary research proposal; novelty and hypotheses require further validation.  
**Research areas:** Transfer learning, parameter-efficient fine-tuning, domain generalization, predictive reliability, medical computer vision.

## 1. Background and motivation

Pretrained vision models can be adapted to new tasks by fine-tuning their parameters. However, updating all layers may be computationally expensive and may lead to overfitting when labeled data are scarce. Royer and Lampert's Flex-Tuning study [1] proposes a data-dependent approach to selecting an individual network unit for adaptation, with faster variants that reduce selection overhead. Their results suggest that the most useful unit to adapt depends on the relationship between the original and new data distributions.

Parameter-efficient fine-tuning (PEFT), including low-rank adaptation (LoRA), provides an additional mechanism for adapting large vision transformers with relatively few trainable parameters. Recent work has explored selective layer adaptation, rank allocation and medical imaging generalization [2–9]. Consequently, applying Flex-Tuning to LoRA or medical imaging alone is unlikely to constitute a sufficiently distinctive methodological contribution.

A more fundamental issue concerns the criterion used to select an adaptation configuration. A layer that provides the best accuracy on a development dataset may not provide the most reliable predictions when the model is deployed in another environment. In medical imaging, acquisition protocols, scanner characteristics, patient populations and disease prevalence may differ across datasets. Good discrimination does not necessarily imply well-calibrated probabilities under such shifts.

This proposal builds on my previous research in breast ultrasound classification, cross-cohort evaluation, probability calibration and low-rank adaptation of pretrained vision transformers (MobileFaceLoRA). It investigates whether the layer-selection principle introduced by Flex-Tuning can be extended to account explicitly for probabilistic predictive reliability across development environments.

## 2. Research gap and prior art

| Related work | Established contribution | Relevance to the proposed study |
|---|---|---|
| Flex-Tuning (2020) [1] | Data-dependent selection of individual network units for efficient adaptation. | Foundational selection principle; motivates investigating alternative selection criteria. |
| Surgical Fine-Tuning (2023) [2] | Shows that the most suitable layers to adapt depend on the type of distribution shift. | Establishes that selective fine-tuning under shift is already studied. |
| ExPLoRA (2025) [3] | Parameter-efficient extended pretraining of vision transformers for new domains. | Relevant approach to adapting vision models under domain change. |
| SR-LoRA (2025) [4] | Model-prior-guided rank allocation for transfer learning. | Establishes nonuniform allocation of adaptation capacity as existing prior art. |
| La-LoRA (2026) [5] | Adaptive allocation of LoRA rank across layers. | Candidate comparison for data-dependent allocation. |
| Activation-Guided Layer Selection for LoRA (2026) [6] | Selects layers for low-rank adaptation using activation information. | Directly challenges novelty claims based only on selective adapter placement. |
| HPF-Net (2026) [7] | Fisher-information-driven feature-layer selection and LoRA for few-shot medical image classification. | Related medical imaging work; distinguishes feature selection for fusion from adapter placement. |
| LoRSA (2026, preprint) [8] | Global–residual parameter-efficient adaptation evaluated on external breast-density classification cohorts. | Demonstrates existing work on PEFT for biomedical external generalization. |
| Low-Rank Adaptation Provides a Parameter-Efficient Trade-Off for Low-Data Medical Imaging (2026) [9] | Compares PEFT methods and evaluates discrimination and calibration in low-data medical imaging. | Establishes the relevance of calibration to adaptation comparisons. |

**Candidate gap:** It remains worth investigating whether selecting adaptation blocks using probabilistic performance across multiple development environments improves reliability on genuinely unseen environments compared with accuracy-based selection, under matched adaptation budgets.

This gap is a working hypothesis arising from a targeted search using SciSpace, Consensus, alphaXiv and web research. It is not a verified claim of unprecedented novelty. Further searches should examine robust hyperparameter selection, domain generalization, worst-group optimization, calibration-aware PEFT and selective adaptation, including recent preprints and citation networks.

## 3. Research questions

**Primary research question:** Can reliability-aware layer selection improve the external predictive reliability of parameter-efficient vision model adaptation under distribution shift, subject to a fixed computational budget?

Secondary questions:

1. Do layers selected using internal validation accuracy or AUROC coincide with layers selected using probabilistic performance across development environments?
2. Do adaptation configurations selected in one environment remain suitable in another?
3. How do the discrimination, calibration and computational efficiency of reliability-aware selection compare with conventional fine-tuning and PEFT baselines?
4. Under what conditions is preserving a frozen encoder preferable to adapting it?

## 4. Objectives

- Develop and evaluate a reliability-aware selection criterion for candidate low-rank adaptation blocks.
- Quantify the relationship between development-domain selection scores and external-domain predictive performance.
- Compare the proposed selection strategy against conventional and adaptive fine-tuning methods under controlled budgets.
- Characterize when selective adaptation succeeds, fails or offers no improvement over a frozen baseline.

## 5. Proposed methodology

### 5.1 Backbone and candidate adaptation configurations

Use a pretrained vision transformer, initially DINOv2 or CLIP, with a task-specific classification head. Construct candidate configurations by placing LoRA adapters in predefined groups of early, middle or late transformer blocks. Keep the remaining backbone weights frozen. Extend to combinations of blocks only if the initial experiments justify the additional search cost.

Use the same backbone, classification head, preprocessing, training data and optimization protocol across comparable methods. Match trainable parameter budgets where feasible, and separately account for actual computational cost. A frozen-encoder configuration with a trained classification head should be included as a reference and potential fallback.

### 5.2 Reliability-aware selection objective

Let $S$ denote a candidate set of adaptation blocks, $C(S)$ its computational cost, $B$ a predefined budget, and $\mathcal D_{\mathrm{val}}$ the available development validation environments.

Select a configuration using:

$$
S^* = \arg\min_{S:\,C(S)\leq B}\left[\max_{d\in\mathcal D_{\mathrm{val}}}\mathrm{NLL}_d(S)\right].
$$

For a binary classification task, the negative log-likelihood (NLL) in environment $d$ is:

$$
\mathrm{NLL}_d(S) = -\frac{1}{n_d}\sum_{i=1}^{n_d}\left[y_i\log p_{i,S}+(1-y_i)\log(1-p_{i,S})\right].
$$

Here, $p_{i,S}$ is the predicted probability of the positive class, $y_i$ is the corresponding reference label and $n_d$ is the number of validation observations in environment $d$.

This objective prioritizes the candidate with the lowest worst-environment NLL within the available computational budget. NLL is a proper scoring rule that reflects overall probabilistic predictive quality; it is not a pure measure of calibration. Calibration must therefore also be evaluated separately. Different disease prevalences can affect NLL across environments, so prevalence and case mix should be reported and their influence examined in sensitivity analyses.

The initial objective is a proposed design, not a demonstrated improvement. Alternative criteria, including mean-environment NLL or Brier score, may be tested through prespecified ablations.

### 5.3 Data and evaluation protocol

Initially focus on breast ultrasound lesion classification, where independent cohorts can support investigation of acquisition shift. Extend to another medical imaging task if suitable datasets and resources are available.

- Harmonize task definitions, label mappings and eligibility criteria across datasets.
- Use patient-disjoint development and test partitions; check for overlapping patients and duplicate images where possible.
- Where multiple suitable development environments are available, use separate training and validation data or environment-held-out validation for configuration selection.
- Keep at least one independent external cohort entirely separate from model selection, training, calibration and threshold setting.
- Lock the selected configuration and evaluation protocol before external testing.
- If only one development environment is available, evaluate the single-environment selection setting separately rather than presenting it as multi-environment optimization.
- Repeat training using prespecified random seeds and report uncertainty, using patient-level resampling where appropriate.

The primary setting is domain generalization to unseen external environments. The original Flex-Tuning paper studies adaptation with labeled target-domain data; the proposed extension changes this evaluation setting. Any experiment allowing labeled or unlabeled external data for adaptation must be reported separately and must not be confused with unseen-domain evaluation.

### 5.4 Experimental baselines

| Baseline | Purpose |
|---|---|
| Frozen encoder with trained head | Establish whether backbone adaptation is necessary. |
| Full fine-tuning | Conventional adaptation reference. |
| Uniform LoRA | Standard parameter-efficient adaptation. |
| AdaLoRA | Adaptive rank-allocation comparison. |
| Flex-Tuning-inspired block selection | Evaluate the original selection principle in a comparable architecture. |
| Accuracy-selected LoRA | Isolate the effect of changing the selection criterion. |
| Reliability-selected LoRA | Proposed approach. |

Where practical, add a random or fixed-block LoRA baseline at the same parameter budget to determine whether data-dependent selection provides value beyond selective placement itself. Document any modifications required to transfer the original CNN-based Flex-Tuning algorithm to vision transformers.

### 5.5 Evaluation metrics

| Dimension | Metrics |
|---|---|
| Discrimination | AUROC; optionally AUPRC and sensitivity/specificity at a prespecified threshold. |
| Probabilistic prediction quality | NLL and Brier score. |
| Calibration | Calibration slope, intercept and reliability plots. |
| External generalization | Per-cohort results, internal-to-external performance changes and worst-cohort performance. |
| Efficiency | Trainable parameters, training time, peak memory and total selection cost, including candidate training. |

Use identical evaluation data for paired model comparisons. Report per-environment results alongside aggregate performance. If post-hoc calibration is used, fit it only on development data and report both uncalibrated and calibrated results. Avoid treating lower parameter counts as proof of lower training time or memory use.

### 5.6 Conceptual workflow

```mermaid
flowchart TD
    A[Pretrained vision transformer] --> B[Candidate adaptation blocks]
    B --> C[Early blocks]
    B --> D[Middle blocks]
    B --> E[Late blocks]
    C --> F[Train and validate on development environments]
    D --> F
    E --> F
    F --> G[Assess discrimination, NLL and computational cost]
    G --> H[Select configuration within fixed budget]
    H --> I[Lock configuration and evaluation protocol]
    I --> J[Evaluate on untouched external cohorts]
    J --> K[Compare discrimination, calibration, generalization and efficiency]
```

## 6. Hypotheses and anticipated contributions

- **H1:** Accuracy-based and reliability-aware selection may identify different adaptation configurations.
- **H2:** Selecting configurations using worst-environment NLL may improve external probabilistic performance relative to accuracy-based selection under matched budgets.
- **H3:** The benefit of selective adaptation may vary with the type of distribution shift and the amount of available labeled data.
- **H4:** In some settings, a frozen encoder may provide a more dependable external reference than fine-tuned alternatives.

The anticipated contribution is a controlled assessment of whether the criterion used to select adaptation blocks influences external reliability. If the proposed criterion improves performance, it could motivate a reliability-aware extension of selective fine-tuning. If it does not, the study can still clarify the limitations of development-based layer selection under unseen acquisition shift. No improvement or methodological novelty is assumed in advance.

## 7. Alternative research directions

| Direction | Research question | Preliminary assessment |
|---|---|---|
| A. Reliability-aware selective fine-tuning | Does reliability-based selection improve unseen-domain performance compared with accuracy-based selection? | Preferred direction; requires further novelty verification. |
| B. Transferability of layer-selection decisions | Do layers selected in one environment remain suitable in another? | Promising controlled empirical study. |
| C. Selective adaptation with a frozen-model fallback | Can development evidence identify settings in which adapting the model is likely to be detrimental? | Promising, but technically challenging without target labels. |
| D. Flex-Tuning-inspired selective LoRA | Can the original block-selection mechanism be applied to low-rank adapters in vision transformers? | Useful baseline or pilot; limited novelty as a standalone claim. |

## 8. Practical implementation stages

1. **Literature verification:** Extend the prior-art search, examine full texts of the closest studies and refine the research question before asserting novelty.
2. **Pilot:** Select one backbone and one task; compare frozen, uniform LoRA, and early/middle/late block adaptation on development data.
3. **Criterion comparison:** Implement accuracy-based and reliability-aware selection using the same candidate configurations and budgets.
4. **External evaluation:** Lock choices before assessing independent cohorts; quantify discrimination, calibration, cost and failure cases.
5. **Extension and ablation:** Investigate multiple-block selection, adaptive rank allocation, different validation environments or another modality if justified by the pilot.

## 9. Risks and limitations

The proposed selection rule may overfit a small set of development environments. Worst-environment NLL can be sensitive to cohort size, case mix and disease prevalence. Candidate selection can increase total training cost even when the final adapted model is parameter-efficient. Public medical datasets may have incomplete patient identifiers or acquisition metadata, limiting the strength of cross-institutional and leakage claims. The number and suitability of independent cohorts must be confirmed before implementation. These limitations should be explicitly assessed and reported.

## 10. Connection to ISTA and Flex-Tuning

**Paper:** A Flexible Selection Scheme for Minimum-Effort Transfer Learning  
**First author:** Amélie Royer  
**Coauthor:** Christoph H. Lampert  
**Venue:** IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2020  
**DOI:** https://doi.org/10.1109/WACV45572.2020.9093635

The research direction provides a connection between Flex-Tuning's data-dependent selection principle and my experience with low-rank adaptation, medical image analysis and independent-cohort evaluation. It is an exploratory proposal, not a claim that the original paper failed to consider an issue it was intended to address.

### Possible application response (working draft)

What I found particularly interesting about Flex-Tuning was that the most suitable part of a pretrained network to adapt depends on the available data and the nature of the distribution shift. This made me reflect on my own work with low-rank adaptation, where decisions about which layers to adapt were largely based on predefined configurations.

I would have liked to contribute to the experimental investigation of how layer selection affects generalization beyond the dataset used to select those layers. Drawing on my experience with breast ultrasound classification and external validation, I would also have been interested in examining whether the layers that produce the best classification performance are necessarily those that provide the most reliable probability estimates under distribution shift. Exploring this question with pretrained vision transformers and low-rank adaptation would be a natural direction for further research.

## 11. References and reading list

The following links are carried forward from the preliminary literature assessment. The original Flex-Tuning text was examined; several other records were assessed from abstracts and search results. Verify bibliographic metadata and full-text methodological overlap before formal citation in a manuscript or claiming novelty.

1. Royer, A., & Lampert, C. H. (2020). *A Flexible Selection Scheme for Minimum-Effort Transfer Learning*. WACV. https://doi.org/10.1109/WACV45572.2020.9093635 — [open version](https://arxiv.org/abs/2008.11995).
2. *Surgical Fine-Tuning Improves Adaptation to Distribution Shifts*. ICLR 2023. https://arxiv.org/abs/2210.11466
3. *ExPLoRA*. ICML 2025. https://proceedings.mlr.press/v267/khanna25a.html
4. *Beyond Low-Rank Tuning: Model Prior-Guided Rank Allocation for Effective Transfer Learning*. ICCV 2025. https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Beyond_Low-Rank_Tuning_Model_Prior-Guided_Rank_Allocation_for_Effective_Transfer_ICCV_2025_paper.html
5. *La-LoRA* (2026). https://doi.org/10.1016/j.neunet.2025.108095
6. *Activation-Guided Layer Selection for LoRA* (2026). https://doi.org/10.3390/info17030283
7. Zhang, K., Peng, Y., & Pang, B. (2026). *Multiscale feature fusion for few-shot medical image learning with Fisher information-driven layer selection*. https://doi.org/10.1186/s42492-026-00220-6
8. Moradi, S., Ghojogh, B., Sepanj, M. H., Yang, Y., & Saha, A. (2026). *LoRSA: Toward Generalizable Parameter-Efficient Fine-Tuning for Biomedical Downstream Tasks*. Preprint. https://doi.org/10.48550/arXiv.2608.07749
9. Hafiz, A. A., et al. (2026). *Low-Rank Adaptation Provides a Parameter-Efficient Trade-Off for Low-Data Medical Imaging*. ICISS. https://doi.org/10.1109/ICISS71466.2026.11715186

**Recommended reading order:** Flex-Tuning → Surgical Fine-Tuning → HPF-Net → LoRSA. Then examine selective LoRA and robust model-selection literature before finalizing the contribution.
