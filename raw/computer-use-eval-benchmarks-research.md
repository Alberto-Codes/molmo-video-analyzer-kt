# Computer-use / GUI evaluation benchmarks survey

**Source**: research subagent, 2026-04-10. Survey of existing computer-use / GUI / screen-understanding benchmark **scoring methodologies**. Goal: find rubrics or metrics we can borrow or adapt rather than inventing a custom 5-axis rubric from scratch.

## TL;DR — three findings that change the study

1. **GUI-World** (ICLR 2025, arXiv:2406.10819) is **the closest published analog to our study**. Video-native, GUI-specific, 12,000+ videos, open-ended description as a first-class subtask, LLM-judge 1-5 scoring, published golden answers. We should consider using its protocol directly or near-directly.

2. **ARGUS** (ICCV 2025, Rawal et al) is the best published framework for **dense video caption evaluation specifically**. Not GUI-specific but transferable. Scores: ArgusCost-H (hallucination via NLI), ArgusCost-O (**omission** — what the model missed, which our rubric doesn't measure), DP-based temporal ordering penalty. **91.26% human agreement.** We should adopt its hallucination + omission + temporal-ordering methodology.

3. **VideoGUI** (NeurIPS 2024) provides a **cleaner hierarchical decomposition** than our 5-axis rubric: high-level (goal) / mid-level (action narration) / atomic (UI element). Maps onto what we care about with better structure.

**Recommendation**: rewrite the study's evaluation methodology to adopt ARGUS-style hallucination + omission + temporal scoring, GUI-World-style detailed/summarized captioning split, and VideoGUI-style hierarchical axes. Our ad-hoc 5-axis rubric should either be replaced or explicitly grounded in these established protocols.

## Benchmarks surveyed

### 1. ScreenSpot / SeeClick (Cheng et al 2024)

- **Paper**: [arXiv:2401.10935](https://arxiv.org/abs/2401.10935)
- **Task**: single screenshot + NL instruction → click point or bounding box
- **Dataset**: ~1200 instructions across iOS/Android/macOS/Windows/Web, split Text vs Icon/Widget
- **Metric**: **point-in-box accuracy** — fraction of samples where predicted point falls inside GT bounding box. No partial credit, no IoU.
- **Relevance**: Low — scores a coordinate not a description. The Text vs Icon split is a precedent for bucketing results by element type.

### 2. ScreenSpot-Pro (Jan 2025)
- Extends ScreenSpot to 1,581 high-res professional-app screenshots
- Same point-in-box metric
- Relevance: same as ScreenSpot

### 3. Mind2Web (OSU-NLP, NeurIPS 2023)
- **Paper**: [mind2web.xyz](https://mind2web.xyz)
- **Task**: cleaned HTML + task description + action history → choose element from ~50 candidates + operation (CLICK/TYPE/SELECT) + value
- **Metrics (three axes — closest analog to a rubric among the static benchmarks)**:
  - **Element Accuracy (Ele.Acc)** — did model pick the right element?
  - **Operation F1 (Op.F1)** — precision/recall over action types (CLICK/TYPE/SELECT + value)
  - **Step Success Rate (Step SR)** — both element AND operation correct at that step
  - **Task Success Rate** — all steps correct (very rare; heavily penalized by early failures)
- **Focus**: trajectory-level static dataset, not live interaction
- **Relevance**: Medium. The three-axis decomposition (what / how / combined) is clean and worth borrowing conceptually. Requires discrete action vocabularies we don't have.

### 4. WebArena (CMU, ICLR 2024)

- **Paper**: [webarena.dev/static/paper.pdf](https://webarena.dev/static/paper.pdf)
- **Task**: live browser environment (self-hosted Shopping, Reddit, GitLab, Maps, CMS). Agent receives accessibility tree + task intent, emits keyboard/mouse/URL actions over many steps
- **Metric**: **programmatic functional correctness**, binary per task. Two validator types:
  1. `exact_match`/`must_include`/`fuzzy_match` string comparisons on output text or URL
  2. Backend state inspection (e.g. was the forum post actually created?)
- **WebArena-Verified (ServiceNow 2025)** upgrades: type-aware exact match with semantic normalization, backend-state verification for mutations, structured JSON schema with explicit status codes. Reduced false-negative rate by 11.3 pp; original brittle string matching inflated scores by 1.4-5.2%.
- **Relevance**: Low as-a-metric (our task isn't executable). **But the "brittle string matching inflates scores" finding is a warning** for any substring-based judge we write.

### 5. VisualWebArena (Koh et al 2024)
- **Paper**: [jykoh.com/vwa](https://jykoh.com/vwa)
- Extends WebArena with 910 visually-grounded tasks (Classifieds, Shopping, Reddit) requiring image inputs in the intent
- Same execution-based functional evaluation as WebArena
- GPT-4o tops out at ~19.8% vs 88.7% human
- **Relevance**: Low — same family as WebArena.

### 6. OSWorld (XLANG Lab, NeurIPS 2024)

- **Paper + code**: [github.com/xlang-ai/OSWorld](https://github.com/xlang-ai/OSWorld)
- **Task**: full VM (Ubuntu/Windows/macOS), agent sees screenshots + optional a11y tree, outputs `pyautogui` code. 369 tasks across office/daily/professional/OS domains, up to 15+ steps
- **Metric**: **per-task custom Python verifier** — 134 unique evaluator functions that read final VM state via "getters" (file contents, a11y trees, browser cookies, DB state, registry keys). Binary success per task; overall = success rate.
- **OSWorld-Verified (2025)**: AWS migration, fixed task ambiguities, 50x parallel eval (~1 hr full run), verified leaderboard requires meeting with maintainers
- **Relevance**: Low for borrowing metrics (our task isn't executable), high as a **warning** — OSWorld's per-task custom scripts are the gold standard for this kind of benchmark and demonstrate that generic rubrics don't work well for agent-complete tasks.

### 7. UI-Vision (ServiceNow, ICML 2025)

- **Paper**: [arXiv:2503.15661](https://arxiv.org/abs/2503.15661)
- **Tasks (three)**:
  - **Element Grounding** — screenshot + text → bounding box
  - **Layout Grounding** — screenshot → segment regions by semantic function (toolbar, canvas, panel)
  - **Action Prediction** — screenshot sequence + goal → next action (click/drag/type)
- **Metrics**: per the paper, Element Grounding uses point-in-box / IoU; Layout Grounding uses region-level IoU; Action Prediction uses exact-match on action type + target. Exact formulas in paper PDF.
- **Dataset**: 8,227 samples across 83 desktop apps, MIT-licensed
- **Relevance**: Medium. The **fine-to-coarse task decomposition** (element → layout → action) maps onto our rubric's UI recognition and action accuracy axes. Already identified as a companion still-image study candidate in the datasets landscape page.

### 8. ScreenAgent (Niu et al 2024)

- **Paper + code**: [github.com/niuzaisheng/ScreenAgent](https://github.com/niuzaisheng/ScreenAgent)
- **Task**: real computer control tasks in a planning-execution-reflection loop
- **Metric**: **no formal quantitative metric published.** Evaluation is qualitative/manual against human-validated trajectories
- **Relevance**: Low. No standardized rubric, not useful as reference.

### 9. ⭐ GUI-World (Chen et al, ICLR 2025) — **HIGH RELEVANCE**

- **Paper**: [arXiv:2406.10819](https://arxiv.org/abs/2406.10819)
- **Code**: [github.com/Dongping-Chen/GUI-World](https://github.com/Dongping-Chen/GUI-World)
- **Task**: **12,000+ GUI videos** across Android, iOS, desktop software, websites, multi-windows, XR
- **Eight question types** in three formats: free-form QA, multiple-choice QA (MCQA), multi-round conversation
- **Subtasks explicitly include**:
  - **Detailed Captioning** — describe what happened in this video (concise)
  - **Summarized Captioning** — describe what happened (high-level summary)
  - Static content retrieval
  - Dynamic content reasoning
  - Round-1 conversation
  - Round-2 conversation
- **Metric**:
  - **MCQA**: plain accuracy
  - **Free-form and conversation**: **LLM-as-judge on 1-5 scale** measuring similarity to a pre-written "golden answer". GPT-4 is the judge.
- **Reference answers**: yes — human-annotated golden answers for every video
- **Focus**: **video-native, GUI-specific, perception (not interaction)**
- **Relevance**: **THE CLOSEST PUBLISHED ANALOG TO OUR STUDY.** Same task shape (video input, open-ended description output, LLM-judge scoring against golden answers), same domain (GUI / computer use). We should consider using GUI-World's protocol directly or mirroring it.
- **Caveat**: would need golden answers for `computeruse-data-psai` videos; GUI-World's native dataset doesn't overlap with ours.

### 10. ⭐ VideoGUI (Lin et al, NeurIPS 2024 D&B) — **HIGH RELEVANCE**

- **Code**: [github.com/showlab/videogui](https://github.com/showlab/videogui)
- **Task**: 86 full tasks averaging 22.7 actions + 463 subtasks, sourced from instructional videos for professional software (Photoshop, Premiere, Stable Diffusion WebUI)
- **Hierarchical eval at three levels**:
  - **High-level planning**: reconstruct procedural subtasks from visual conditions (no language description given)
  - **Mid-level planning**: **generate action narrations from screenshot + goal** — this is essentially video-frame captioning for GUI actions
  - **Atomic action execution**: click/drag/type/scroll on specific elements
- **Metrics**: per-level custom (click accuracy, drag accuracy, typing F1, scroll direction accuracy at atomic level). Mid-level narration is scored against annotated reference narrations — likely BLEU/ROUGE/LLM-judge but exact eval code was marked "TODO" in repo at check time
- **Relevance**: **HIGH**. The mid-level "action narration from visual state" is almost exactly our task. The hierarchical decomposition (high/mid/atomic) is cleaner than our flat 5-axis rubric.
- **Caveat**: verify eval code has been released before planning to use it directly.

### 11. WebVoyager (He et al, ACL 2024)

- **Paper**: [arXiv:2401.13919](https://arxiv.org/abs/2401.13919)
- **Task**: 643 tasks across 15 real live websites. Multimodal agent browses, returns final answer + action history
- **Metric**: **GPT-4V as autograder**. Judge receives the task, agent's final response, and the last *k* screenshots; outputs binary success verdict. Achieves **85.3% agreement with human judgment** (human-human κ ≈ 0.70).
- **Relevance**: Medium-high — the **LLM-as-judge-with-screenshot-context** protocol is directly adaptable. **85.3% human agreement is a strong benchmark to cite for our own judge validation.**

### 12. AndroidWorld / Android in the Wild
- AndroidWorld: live Android, 116 parameterized tasks, state-check metric, binary per task
- AITW: static human demonstrations. Action matching rules: types equal AND for dual-point taps predicted and GT points within 14% screen distance OR same detected bbox inflated by 240%; for scrolls, same primary axis
- **Relevance**: Low directly. The 14%-distance tolerance is a precedent for "fuzzy" click matching.

### 13. WindowsAgentArena (Microsoft 2024)
- Live Windows VM, 154 tasks across 7 app categories
- Execution-based reward from post-processing scripts. Binary success.
- Best GPT-4V agent 19.5% vs 74.5% human
- **Relevance**: Low — same story as OSWorld.

### 14. CRAB (Camel-AI 2024)
- Cross-environment (Ubuntu + Android), 120 tasks, graph-based evaluation
- **Graph evaluator**: encodes each task as DAG of subgoal state-checks. Platform monitors env state as agent operates, marks nodes complete. Outputs **completion ratio** (fraction of subgoal nodes satisfied). GPT-4o reaches 38.01% completion.
- **Relevance**: the graph-based partial credit idea is interesting as a principled alternative to binary success for multi-step tasks. Not applicable to our video-description task but worth knowing.

## ⭐ ARGUS (Rawal et al, ICCV 2025) — bonus finding, HIGH RELEVANCE

Found while searching video-LLM eval literature. Not GUI-specific but methodology is transferable. **This is the most rigorous video caption eval framework published.**

- **Paper**: [ICCV 2025 open access PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Rawal_ARGUS_Hallucination_and_Omission_Evaluation_in_Video-LLMs_ICCV_2025_paper.pdf)
- **Site**: [ruchitrawal.github.io/argus](https://ruchitrawal.github.io/argus)
- **Dataset + artifacts**: [tomg-group-umd/argus](https://huggingface.co/tomg-group-umd/argus) on HuggingFace
- **Task**: dense video captioning. Model emits ~19 sentences describing a video; framework evaluates each sentence.
- **Two costs normalized to [0, 100]**:
  - **ArgusCost-H (hallucination)**: GPT-4o judges each generated sentence against human reference sentences via NLI. Each sentence classified by:
    - **Type**: SUM (summary) / VD (visual description) / DA (dynamic action)
    - **Verdict**: EN (entailed) / CON (contradicted) / UD (undetermined)
    - Non-entailed sentences incur cost
  - **ArgusCost-O (omission)**: same NLI in reverse — are reference sentences entailed by the model output? Measures **what the model missed** (our rubric doesn't measure this at all)
- **Temporal misordering penalty**: for dynamic actions, uses dynamic programming `D(i,j) = C_{i,j} + min_k{D(i-1,k) + π(A_{i-1,k},j)}` with λ=0.1, penalizing sentences whose order contradicts the reference
- **Validation**: **91.26% agreement with human judges**
- **Rubric axes**: Type × Verdict matrix + temporal ordering. Maps directly onto **four of our five axes**: hallucination, goal/factuality (SUM verdicts), UI recognition (via VD subtype), temporal grounding (via DA + ordering)

**For our study**: ARGUS is the strongest candidate for adoption. Concrete changes:
- Replace our free-text "hallucination" axis with **ArgusCost-H** (NLI-based sentence-level scoring)
- **Add omission as a sixth axis** via ArgusCost-O
- Use the Type classification (SUM/VD/DA) to bucket sentences and apply different stringency
- Adopt the DP temporal-ordering penalty for our "temporal grounding" axis

## Which benchmarks best inform our 5-axis rubric?

**Top 3 to borrow from**:

### 1. ARGUS — borrow most heavily

- Replace custom hallucination axis with ArgusCost-H
- Add omission as 6th axis via ArgusCost-O
- Use SUM/VD/DA type classification for bucketed stringency
- Adopt DP temporal-ordering penalty for temporal grounding axis

### 2. GUI-World — borrow protocol and captioning subtask definitions

- **Detailed Captioning vs Summarized Captioning** split is worth copying — run each model at both granularities and score separately
- The **1-5 similarity score against golden answer** is simpler than ARGUS and gives a sanity-check metric per video. Use alongside ArgusCost-H as a cheap baseline.
- The 6-scenario breakdown (web / software / mobile / multi-window / XR / other) is a precedent for bucketing results by UI surface type (we'd bucket by browser vs desktop).

### 3. VideoGUI — borrow the three-level hierarchy

- **High-level planning** (what's the user's overall goal?) == our "goal understanding" axis
- **Mid-level narration** (what actions frame-by-frame?) == our "action accuracy" axis
- **Atomic execution** (which element is clicked?) == our "UI recognition" axis
- **Cleaner than our flat 5-axis rubric** and gives a natural way to report per-level scores rather than one average

**Honorable mentions**:
- Mind2Web's Ele.Acc / Op.F1 / Step-SR split is the same decomposition idea for static screenshots
- WebVoyager's **85.3% human-agreement rate** is the number to beat when validating our own LLM judge

## Which benchmarks could we use DIRECTLY?

1. **GUI-World, directly** — if psai videos are compatible with GUI-World's question types, we can literally run GUI-World's MCQA + free-form eval on our videos with minimal modification. Video-native, GUI-specific, golden answers, published judge prompt. Only caveat: we'd need to author golden answers for psai specifically unless their dataset has them.

2. **ARGUS, directly** — if our dataset has or can get human reference captions, ARGUS runs essentially out-of-the-box. Not GUI-specific but cleanly scores the exact thing we care about (open-ended video description with hallucination + temporal axes). **Strongest recommendation**: run both ARGUS and a custom rubric on the same small pilot, correlate scores, and if ARGUS tracks what we care about, drop the custom rubric entirely.

3. **VideoGUI, directly** — viable if we can get videos annotated at the three levels. **Verify eval code release first** (was TODO in repo).

## Common pitfalls (reviewer complaints to avoid)

- **Brittle string matching inflates scores** (WebArena-Verified: 1.4-5.2pp inflation, 11.3pp false-negative reduction after fix). If we use any substring check in a judge prompt, reviewers will flag it. Use type-aware exact match or semantic normalization.
- **Binary task success hides partial credit.** CRAB's graph evaluator and OSWorld's per-task getters were responses to this. Our rubric already avoids this (1-5 scale per axis).
- **LLM-judge inconsistency.** WebVoyager reports 85.3% agreement and κ ≈ 0.70 human-human. Any custom judge below ~80% human agreement will be criticized. Provide in-context examples in the judge prompt.
- **Temporal hallucination is under-measured.** VIDHALLUC and ARGUS exist because standard captioning metrics (BLEU/CIDEr) don't catch order errors. If we claim to measure "temporal grounding" we need an ordering-aware metric like ARGUS's DP penalty — reviewers will ask.
- **"Factuality" conflates multiple errors.** ARGUS explicitly separates hallucination (said something false) from omission (missed something true). Many rubrics collapse these; reviewers increasingly want both.
- **Benchmark staleness / execution-env drift.** Live benchmarks (WebArena, OSWorld, WindowsAgentArena) break when target websites or OS versions change. Not our problem (static video dataset) but worth noting.

## Dead / gated flags

- **UI-Vision OpenReview PDF**: returns 403. Paper on arXiv (2503.15661) and ICML 2025 proceedings; data on HF (ServiceNow/ui-vision). Not dead, OpenReview link is gated.
- **ScreenAgent**: no quantitative benchmark metric; qualitative only
- **VideoGUI eval code**: repo README said "Upload the Evaluation code and metric implementation" as outstanding TODO at check time. Verify before committing.
- **OSWorld Verified leaderboard**: requires meeting with maintainers to run agent on their side; not self-serve. Irrelevant (we don't want OSWorld anyway) but worth knowing.

## Benchmarks NOT surveyed but worth later review

- **ScreenQA (short/complex)** — single-screenshot QA with exact-match scoring; HuggingFace ScreenSuite
- **VIDHALLUC** — temporal hallucination benchmark for video-LLMs (related to ARGUS)
- **MLLM-as-a-Judge** (Chen et al) — meta-study on using MLLMs as judges; useful when justifying our judge choice

## Sources

- [SeeClick 2401.10935](https://arxiv.org/abs/2401.10935)
- [ScreenSpot-Pro 2504.07981](https://arxiv.org/abs/2504.07981)
- [Mind2Web GitHub](https://github.com/OSU-NLP-Group/Mind2Web)
- [WebArena paper](https://webarena.dev/static/paper.pdf)
- [WebArena Verified](https://github.com/ServiceNow/webarena-verified)
- [VisualWebArena](https://jykoh.com/vwa)
- [OSWorld](https://github.com/xlang-ai/OSWorld)
- [OSWorld-Verified blog](https://xlang.ai/blog/osworld-verified)
- [UI-Vision 2503.15661](https://arxiv.org/abs/2503.15661)
- [UI-Vision site](https://uivision.github.io/)
- [GUI-World 2406.10819](https://arxiv.org/abs/2406.10819) ⭐
- [GUI-World GitHub](https://github.com/Dongping-Chen/GUI-World) ⭐
- [VideoGUI NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/804e757b7d7043c26701c3a313032101-Paper-Datasets_and_Benchmarks_Track.pdf) ⭐
- [VideoGUI GitHub](https://github.com/showlab/videogui) ⭐
- [WebVoyager 2401.13919](https://arxiv.org/abs/2401.13919)
- [AndroidWorld 2405.14573](https://arxiv.org/abs/2405.14573)
- [WindowsAgentArena](https://microsoft.github.io/WindowsAgentArena/)
- [CRAB 2407.01511](https://arxiv.org/abs/2407.01511)
- [ARGUS ICCV 2025 PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Rawal_ARGUS_Hallucination_and_Omission_Evaluation_in_Video-LLMs_ICCV_2025_paper.pdf) ⭐
- [HuggingFace ScreenSuite](https://github.com/huggingface/screensuite)
