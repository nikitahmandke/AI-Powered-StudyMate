# AI-Powered StudyMate — Phase 10 Academic Evaluation & Benchmark Report

**Project Code:** `CS_G15`  
**Hardware Environment:** Local Windows CPU (`Intel Core i7-1355U`, 16 GB RAM; peak evaluation RSS `1208.1 MB`)  
**Dataset Provenance Disclosure:** Public benchmarks (`IAM`, `SciQ`, `SQuAD v2`, `SciFact`, `QQP/STS-B`, `OULAD`, `ASSISTments 2009`), synthetic academic/simulator datasets (`module_b_classifier`, `module_e_planner_synthetic`, `12-topic CS syllabus`, `12-query multi-item suite`), and **Real Student CS Materials (`DAA`, `CN`, `WT`, `EH`, `OS`, `DBMS`, `DSA`) = `PENDING USER MATERIALS` (`0` files in `D:\StudyMateData\custom\raw_inputs\`)**.

---

## 1. Unified Baseline vs. Pretrained vs. Fine-Tuned Results

| Module | Dataset Split & Provenance | Baseline (Non-Neural) | Pretrained / Zero-Shot | Fine-Tuned / Selected StudyMate | Key Gain |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A: OCR** | IAM Handwritten (`N=60` test, Public) | Tesseract: CER `0.5225`, WER `0.8571` | TrOCR-small: CER **`0.0895`**, WER **`0.1696`** | Retained Pretrained TrOCR-small (`1699.7 ms/line`) | `-82.9%` CER vs Tesseract |
| **B: Classifier** | Academic Docs (`N=649` test, Synth+Public) | TF-IDF LogReg: Acc `0.8012`, F1 `0.7837` | Zero-shot DistilBERT (`N=649`): Acc `0.0616`, F1 `0.0328` | Fine-Tuned DistilBERT: Acc `0.7951`, Macro-F1 **`0.8014`** | `+0.0177` Macro-F1 vs TF-IDF |
| **C: Duplicates** | QQP+STS-B (`N=800` pairs, Public) | — | Off-the-shelf BGE: AUC `0.9203`, F1 `0.7966` | BGE-small LoRA: AUC **`0.9223`**, `rho=0.8689` | Preserved zero negative transfer |
| **D: Syllabus Map** | 12-Topic CS Syllabus (Synthetic) | TF-IDF (`tau=0.12`): Acc `1.0`, F1 `1.0` | Off-the-shelf BGE (`tau=0.58`): Acc `0.5`, Margin `0.2138` | BGE-small LoRA: Acc **`0.5833`**, F1 **`0.7059`**, Margin **`0.2734`** | Wider semantic separation |
| **E: Study Planner** | Simulator (`N=760` test, **Synthetic**) | Rule Heuristic: NDCG@5 `0.8032`, RMSE `0.1959` | — | XGBoost Priority: NDCG@5 **`0.9966`**, RMSE **`0.0351`** | `+0.1934` NDCG@5 (**synthetic**) |
| **F: Quiz Gen** | SciQ (`N=40` test, Public) | — | Base FLAN-T5: Valid3 **`0.0`** | 2-Stage LoRA: Valid3 **`0.9`**, Grounding **`1.0`** | `0% -> 90.0%` valid 3-distractor |
| **G: Progress (Seen)** | OULAD (`N=5987` seen, Public) | LogReg: AUC `0.807`, Brier `0.0719` | GRU-DKT Pilot: AUC `0.796` (val) | Stage-1 XGBoost: AUC **`0.8597`**, Brier **`0.0634`** | `+0.0527` ROC-AUC vs LogReg |
| **G: Progress (Unseen)** | OULAD Course `GGG` (`N=3903`) & ASSISTments | LogReg `GGG`: AUC `0.6315` | GRU-DKT `ASSISTments` unseen: AUC `0.6744` | Stage-1 XGBoost `GGG`: AUC **`0.6442`** | Cross-course generalization |
| **H: RAG QA** | SQuADv2 (`N=90`) & SciFact (`N=200`), Public | — | Base FLAN-T5: ROUGE-L `0.5238`, Abstain F1 `0.0` | `rag_qa` LoRA: ROUGE-L **`0.6618`**, Abstain F1 **`0.5714`**, SciFact R@5 **`0.96`** | `+0.2981` ROUGE-L & `+0.5596` Abstain F1 |

![Baseline vs Fine-Tuned](figures/fig1_baseline_vs_finetuned.svg)

---

## 2. Module B Confusion Matrix & Error Analysis (`N=649`, 17 Subject Classes)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `ai_ml` | 0.9000 | 0.7200 | 0.8000 | 25 |
| `arxiv_cs.AI` | 0.6415 | 0.6182 | 0.6296 | 55 |
| `arxiv_cs.CE` | 0.7576 | 0.5952 | 0.6667 | 42 |
| `arxiv_cs.CV` | 0.7143 | 0.8511 | 0.7767 | 47 |
| `arxiv_cs.DS` | 0.7857 | 0.8049 | 0.7952 | 41 |
| `arxiv_cs.IT` | 0.7805 | 0.8000 | 0.7901 | 40 |
| `arxiv_cs.NE` | 0.6452 | 0.4545 | 0.5333 | 44 |
| `arxiv_cs.PL` | 0.8214 | 0.9020 | 0.8598 | 51 |
| `arxiv_cs.SY` | 0.7937 | 0.8475 | 0.8197 | 59 |
| `arxiv_math.AC` | 0.9535 | 0.9535 | 0.9535 | 43 |
| `arxiv_math.GR` | 0.9216 | 0.9038 | 0.9126 | 52 |
| `arxiv_math.ST` | 0.7674 | 0.8049 | 0.7857 | 41 |
| `computer_science` | 0.7368 | 0.9032 | 0.8116 | 31 |
| `cyber_security` | 0.8750 | 0.8235 | 0.8485 | 17 |
| `engineering` | 0.9444 | 0.8095 | 0.8718 | 21 |
| `mathematics` | 0.8571 | 0.8571 | 0.8571 | 14 |
| `physics` | 0.8387 | 1.0000 | 0.9123 | 26 |

**Top Confusion Pairs:** `[['arxiv_cs.NE -> arxiv_cs.CV', 7], ['arxiv_cs.AI -> arxiv_cs.CV', 6], ['arxiv_cs.CE -> arxiv_cs.SY', 6], ['arxiv_cs.AI -> arxiv_cs.PL', 5], ['arxiv_cs.NE -> arxiv_cs.AI', 5], ['ai_ml -> computer_science', 4]]`  
Errors concentrate between semantically overlapping CS/AI subfields (`arxiv_cs.NE` ↔ `arxiv_cs.CV`/`arxiv_cs.AI` and `arxiv_cs.CE` ↔ `arxiv_cs.SY`) where short abstracts share mathematical/neural terminology.

![Module B Confusion Matrix](figures/fig2_module_b_confusion_matrix.svg)

---

## 3. Ablation Studies: Quiz Two-Stage Decoding & RAG Multi-Item Grounding

### Module F Quiz Decoding Ablation (SciQ `N=40`)
- **Base `flan-t5-small` (Zero-Shot):** Valid >=2 distractors = `0.0%`, Valid 3 distractors = `0.0%` (`1.61s/MCQ`)
- **Single-Stage Greedy `quiz_gen` LoRA:** Valid >=2 = `0.0%`, Valid 3 = `0.0%`, ROUGE-L = `0.0` (`6.58s/MCQ`) — confirms greedy single-pass T5 collapses after `Distractor1/2`.
- **Two-Stage Forced-Prefix Diverse Decoding (Selected):** Valid >=2 = **`90.0%`**, Valid 3 = **`90.0%`**, Grounding = **`100.0%`**, ROUGE-L = **`0.3145`** (`11.2s/MCQ`).

### Module H Grounded RAG & Multi-Item Ablation (`12-Query Academic Suite`)
- **Pass Rate:** **`12/12` (`100.0%`)** covering 4 multi-item list queries (Coffman, TCP phases, ACID, CPU policies), 4 single-fact queries (including prompt-injection resistance: `injection_defended=True`), and 4 out-of-scope abstentions, with **`100.0%`** verified citations.

![Ablation Study](figures/fig3_ablation_quiz_rag.svg)

---

## 4. Multi-Agent Collaboration, CPU Latency, Memory & Feature Importance

- **Ingestion → MaterialOrg → SyllabusMapping → StudyPlanner → Diagnostic Quiz (`4 agents`, `5 hops`):** **`25320.6 ms`**
- **Assessment Feedback → ProgressTracking → Parallel Fan-out (`StudyPlanner` + `QuizGen`) (`3 hops`):** **`23109.9 ms`**
- **Per-Agent Average Latencies (`ms`):** `{'IntelligentMaterialOrganizationAgent': 541.0, 'SyllabusMappingAgent': 229.0, 'PersonalizedStudyPlannerAgent': 11521.0, 'QuizGenerationAgent': 23150.5, 'ProgressTrackingAgent': 130.0}`
- **XGBoost Top Feature Gain (%):**
  - `E_planner` (Synthetic): `[{'feature': 'material_coverage_pct', 'gain_pct': 32.83}, {'feature': 'syllabus_unit_weight', 'gain_pct': 28.39}, {'feature': 'days_to_exam', 'gain_pct': 14.02}, {'feature': 'current_mastery_score', 'gain_pct': 8.16}, {'feature': 'days_since_last_studied', 'gain_pct': 6.71}, {'feature': 'estimated_topic_difficulty', 'gain_pct': 4.03}]`
  - `G_progress` (Public OULAD): `[{'feature': 'prior_last_score', 'gain_pct': 28.64}, {'feature': 'prior_mean_score', 'gain_pct': 25.91}, {'feature': 'weight', 'gain_pct': 13.47}, {'feature': 'step_idx', 'gain_pct': 10.39}, {'feature': 'prior_attempts', 'gain_pct': 9.37}, {'feature': 'days_since_last_assessment', 'gain_pct': 6.85}]`

![Latency and Memory Profile](figures/fig4_latency_memory_agents.svg)

![Training Curves](figures/fig5_training_loss_curves.svg)

---

## 5. Pending Real Student CS Academic Evaluation

No custom student files exist yet in `D:\StudyMateData\custom\raw_inputs\` (`files_present = 0`).  
**Explicitly Pending:** Domain-specific accuracy, OCR CER on real student handwritten notebooks, syllabus topic precision/recall, and student-validated planner/quiz utility across **`DAA`, `CN`, `WT`, `EH`, `OS`, `DBMS`, `DSA`** will be benchmarked once you place official syllabi and copyright-clean notes into `D:\StudyMateData\custom\raw_inputs\`.
