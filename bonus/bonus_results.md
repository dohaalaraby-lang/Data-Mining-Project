# Bonus features - test results

**21/21 automated checks passed** (`python tests/test_bonus.py`).

## Task 1 - Assistant: questions and verification

**Q:** How many students are in the dataset and what share is at risk?

The dataset has **1,044 course enrolments** (662 distinct students; 395 Mathematics + 649 Portuguese). Mean final grade G3 = **11.34/20**, pass rate (G3 ≥ 10) = **78%**. Risk classes: At Risk (G3 ≤ 9) **22%**, Moderate (10-13) **50%**, Good (≥ 14) **28%**.

**Q:** How do past failures affect the risk of failing?

**At-Risk rate by past failures** (overall 22%):

Pearson correlation of past failures with G3 = **-0.38**.

Highest risk: **3** (70%, n=30); lowest: **0** (15%, n=861). This is an association in observational data, not proof of cause.

**Q:** What is the average grade of girls in Mathematics?

For **Mathematics / female** (n = 208): mean G3 = **9.97**, median = 10, At-Risk share = **36%**.

**Q:** What are the most important factors for risk?

Permutation importance on the hold-out set for the early-warning model (no grades): the top factors are **schoolsup**, **failures**, **subject**, **study_minus_fail**, **Medu**. (Importance = drop in macro-F1 when the feature is shuffled.) `schoolsup` is a *marker* of students already struggling (they receive support), not a cause.

**Q:** Which model is best and how accurate is it?

Hold-out results (208 students not used for training): **Scenario A (no grades)** – SVM (RBF), macro-F1 0.59, At-Risk recall 0.65, grade RMSE 2.93. **Scenario B (with G1, G2)** – Random Forest, macro-F1 0.89, At-Risk recall 0.93, RMSE 1.45. The majority-class baseline has macro-F1 0.22. Models were selected by cross-validation, not on the hold-out.

**Q:** Predict a student with failures=2, studytime=1, higher=no

Using the **early-warning model (no grades)** with your inputs (failures=2, higher=no, studytime=1) and the dataset median/mode for everything else: predicted class **At Risk**, P(At Risk) = **74%**, predicted final grade ≈ **8.5/20**. This is a statistical estimate, not a judgment about a real student.

**Q:** Who will win the world cup?

I can't answer that from the project's data and models, and I won't guess.

**Things I can answer (all computed live from the project's data and trained models):**
- dataset overview and risk distribution
- how an attribute relates to risk/grades (e.g. *"How do past failures affect risk?"*, *"Math vs Portuguese"*)
- average grades for a group (e.g. *"average grade of girls in math"*)
- most important factors / model performance / best model
- behaviour groups (clusters)
- a prediction for a described student (e.g. *"predict a student with failures=2, studytime=1, higher=no"*)

## Task 2 - What-if scenarios (baseline: Math student, 1 past failure, <2 h study, G1=G2=8, wants higher education)

| Scenario                                                      | Model         |   P(At Risk) before |   P(At Risk) after | Class before   | Class after   |   Pred. G3 before |   Pred. G3 after |
|:--------------------------------------------------------------|:--------------|--------------------:|-------------------:|:---------------|:--------------|------------------:|-----------------:|
| S1 Study 5-10 h/week instead of <2 h                          | A (no grades) |               0.554 |              0.423 | At Risk        | At Risk       |             8.695 |            9.379 |
| S2 No past failures instead of 1                              | A (no grades) |               0.554 |              0.248 | At Risk        | Moderate      |             8.695 |           11.404 |
| S3 Less going out and weekend alcohol (goout 4->2, Walc 3->1) | A (no grades) |               0.554 |              0.524 | At Risk        | At Risk       |             8.695 |            9.038 |
| S4 Mid-term: G2 rises from 8 to 11                            | B (G1,G2)     |               0.925 |              0.425 | At Risk        | Moderate      |             8.174 |           10.203 |

Predictions describe associations learned by the model; they do **not** establish that changing a behaviour would cause the grade change.

## Checks

- PASS - Q1 row count = 395 + 649 (1044)
- PASS - Q1 At-Risk share = share of G3<=9 (0.2203)
- PASS - Q2 At-Risk rate for failures=0 (0.150)
- PASS - Q2 At-Risk rate for failures=1 (0.483)
- PASS - Q2 At-Risk rate for failures=2 (0.667)
- PASS - Q2 At-Risk rate for failures=3 (0.700)
- PASS - Q2 correlation failures~G3 (-0.383)
- PASS - Q3 n girls in math (208)
- PASS - Q3 mean G3 girls in math (9.966)
- PASS - Q4 top-5 factors equal saved permutation importance (schoolsup, failures, subject, study_minus_fail, Medu)
- PASS - Q5 scenario A macro-F1 equals metrics.json (0.593)
- PASS - Q5 scenario B macro-F1 equals metrics.json (0.889)
- PASS - Q6 P(At Risk) equals direct model call (0.736)
- PASS - Q7 out-of-scope question is refused
- PASS - S1 Study 5-10 h/week instead of <2 h: simulator == direct model call (P(At Risk) 0.55 -> 0.42)
- PASS - S2 No past failures instead of 1: simulator == direct model call (P(At Risk) 0.55 -> 0.25)
- PASS - S3 Less going out and weekend alcohol (goout 4->2, Walc 3->1): simulator == direct model call (P(At Risk) 0.55 -> 0.52)
- PASS - S4 Mid-term: G2 rises from 8 to 11: simulator == direct model call (P(At Risk) 0.93 -> 0.42)
- PASS - Sweep returns one row per tested value and valid probabilities
- PASS - S4: raising G2 lowers P(At Risk) (mid-term model)
- PASS - Invalid input rejected (studytime=9)