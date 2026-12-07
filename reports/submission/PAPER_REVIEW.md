# Pre-submission check: "Label-Efficient PCB Defect Detection via Template-Aware Self-Supervised Pretraining"

Checked on 7 Dec 2026 against `reports/figures/*.csv`, `runs/*/metrics.json`, `scripts/run_experiments.py` and `src/pcbssl/`.

## Status (7 Dec 2026): fixes applied

`reports/paper/Draft_Paper_Template_Aware_SSL_PCB.docx` / `.pdf` now include A1–A5, B1, C1–C4, C6 and C7. The paper is still 6 pages. To make room, the unreferenced per-class figure (old Fig. 6) was dropped and later figures were renumbered. Fig. 1 and the detection examples are now cited in the text, and the t-SNE figure is a readable 3×2 grid (`reports/figures/tsne_grid.png`).

**Still open:** C5 (author emails and corresponding author: add these yourself), B2 (extra detection seeds) and B3 (second dataset, for a journal version).

## Verdict (of the original draft)

The experiments are sound and **every number in Tables III to VII matches the run outputs** (all means recomputed from the per-seed CSVs). The training settings in Table II match the code that produced the runs. All 14 references are real and correctly cited.

It is **not ready to submit yet**. Four sentences contradict the data or the figures, the related-work section misses directly competing papers, and the equations and a few figures will look unprofessional to reviewers. All of these can be fixed in a day or two.

## A. Must fix (factual errors)

| # | Where | Problem | Fix |
|---|---|---|---|
| A1 | Sec. VI-C, 2nd sentence from the end | "the naive ablation is worst at every fraction" is false. In Table V, random init is lower than template-positive at 10% (0.962 vs 0.964), 25% (0.972 vs 0.974) and 100% (0.976 vs 0.980). | "...and the naive ablation is the worst at 2% and below every pretrained encoder at every fraction." |
| A2 | Sec. VII, Limitations | "seed ranges of up to 0.04 at 2% of labels" is false. The fine-tune ranges at 2% are 0.078 (random) and 0.096 (template-positive). Ours is 0.039. | "...seed ranges at 2% of labels of up to 0.10 across initialisations (0.04 for template-aware)." |
| A3 | Sec. VI-D, "Unseen designs" vs Fig. 8 | The text quotes the **100%-label** numbers (0.969 seen, 0.973 unseen), but Fig. 8 is titled **"10% labels"**. | Either regenerate Fig. 8 at 100%, or change the text to the 10% numbers: template-aware 0.939 seen / 0.939 unseen, against ImageNet 0.931 / 0.905. The 10% version is the stronger story. |
| A4 | Fig. 6 caption | The caption says "at the lowest and highest label fractions", but the plot shows only 2%. | Caption: "Per-class F1 of the fine-tuned classifiers at 2% of labels." |
| A5 | Sec. II-A | "These works ... are fully supervised" is no longer true of the field (see B1). | Rewrite after adding B1. |

## B. Reviewers will ask (substance)

**B1. Missing related work. This is the most important item.** These papers are close to ours and must be cited and contrasted:

- N. Yao, Y. Zhao, S. G. Kong, Y. Guo, "PCB defect detection with self-supervised learning of local image patches," *Measurement*, 2023. doi:10.1016/j.measurement.2023.113611. **This is self-supervised learning on PCB patches, so it is the closest prior work.** State clearly what differs: we use the aligned template as a label-free positive or hard negative, and we report label-efficiency curves for detection.
- F. He, S. Tang, S. Mehrkanoon, X. Huang, J. Yang, "A real-time PCB defect detector based on supervised and semi-supervised learning," ESANN 2020. This is the DeepPCB group's own semi-supervised follow-up.
- T. T. A. Pham et al., "Defect detection in printed circuit boards using semi-supervised learning," *Sensors*, 2023. doi:10.3390/s23063246
- Y. Wan et al., "Semi-supervised defect detection method with data-expanding strategy for PCB quality inspection," *Sensors*, 2022. doi:10.3390/s22207971
- J. Yu, S. H. Park, "Contrastive attention-based Siamese network for printed circuit board defect detection," *Expert Systems with Applications*, 2026. doi:10.1016/j.eswa.2026.135091. This uses the reference image at inference. Ours uses it only in pretraining.
- H. Wu et al., "CoRe: Contrastive and restorative self-supervised learning for surface defect inspection," *IEEE TIM*, 2023. doi:10.1109/TIM.2023.3291776
- A standard SSL baseline family worth one sentence: BYOL / MoCo v2 / DenseCL (dense contrastive learning for detection).

Journals usually expect 25 to 40 references. 14 is fine for a 4 to 6 page conference paper once the items above are added.

**B2. Single seed for detection.** The 10% gain over plain SimCLR is 0.004 mAP, which is within run-to-run noise. The paper already admits this. If time allows, run seeds 1 and 2 for all four initialisations at 10% and 25%: 16 runs at about 20 to 40 min each on the RTX 4070, so roughly 8 to 10 hours unattended. With error bars, the low-label detection claim becomes defensible.

**B3. Only one dataset.** That is fine for a conference. A journal version will need a second dataset (e.g. the PKU PCB dataset, ref [10]) or raw AOI images.

## C. Presentation

- **C1. Equations (1) and (2) are typed as plain text** with LaTeX-style markup (`Σ_{k≠i}`). Retype them with Word's equation editor (Insert > Equation) or move the paper to the IEEE LaTeX template. Reviewers notice this immediately.
- **C2. Table VII is split across pages 4 and 5.** Keep it together.
- **C3. Fig. 11 (t-SNE) is unreadably small** and Fig. 1's panel titles are clipped. Make Fig. 11 span both columns or drop to three panels. Re-export Fig. 1 and Fig. 9 at a higher resolution.
- **C4. The "Contributions" list runs inline** with justified gaps. Use a proper numbered list.
- **C5. Author block:** add emails and mark the corresponding author. The IEEE template also expects an ORCID if the venue asks for one.
- **C6. Code link:** the abstract says the code is released but gives no URL. Add `https://github.com/divyaprakashcs23-hash/pcb-template-aware-ssl` (make sure the repo is public). **Leave it out of the review copy for double-blind venues.**
- **C7. Approximate fractions:** "2% (20 images)" is 2.2% after stratification. Say "≈2%" once in Sec. V.

## D. Verified, no change needed

- Tables III, IV, V, VI and VII: all values match the CSVs to 3 decimal places.
- "25% labels beats random at 100%": 0.960 > 0.956. ✓
- F-score "within 0.002 of ImageNet at 100%": 0.940 vs 0.942. ✓
- Fine-tune "within 0.006 elsewhere": max gap 0.005. ✓
- 79,295 = 73,098 + 6,197; 168 + 332 = 500 test boards. ✓
- Table II settings match `run_experiments.py` (60 epochs, 1,500 steps, 2,500 iterations, τ = 0.2, p = 0.5, w = 1). ✓
- References [1] to [14] all resolve to the cited works. ✓
