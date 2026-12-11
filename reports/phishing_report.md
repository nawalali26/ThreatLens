# Web Phishing Detection: Report 

## 1. Problem and dataset setup
**Problem.** Build a browser-side or email-gateway filter that flags deceptive links before a user enters credentials.
**Task.** Binary classification on the extracted tabular features in `dataset_phishing.csv`.
**Target variable.** `status`: `phishing` = 1 (positive class), `legitimate` = 0. Precision, recall and F1 are always measured for the phishing class.
**Data.** 11,430 URLs and 87 engineered features: about 56 describe the URL structure (length, dots, hyphens, digits), 24 the page content (hyperlinks, forms) and 7 external or domain information (`google_index`, `page_rank`, `domain_age`, `web_traffic`).
**Class distribution.** 5,715 phishing and 5,715 legitimate (50% / 50%). Because the data is balanced, accuracy is a fair metric and the interesting question is the type of error:
- **False negative (FN):** a phishing link is let through (security risk).
- **False positive (FP):** a legitimate site is blocked (user friction).

**Preprocessing choices and why.**
- Drop `url`: it is a raw text identifier and the features already describe it.
- Remove duplicates and constant columns before the split, so identical rows cannot appear in both train and test.
- Median imputation and standard scaling, fitted on the training data only (no leakage).
- Scale for Logistic Regression and KNN, not for trees (see section 3).

## 2. Exploratory data analysis
Figures are in `outputs/phishing/figures/`.
1. **Class balance** (`class_balance.png`): 50/50, so no resampling or class weights.
2. **Missing values and duplicates** (`missing_values.png`): nothing is missing. The raw file shows 0 duplicates only because every `url` is different. After `url` is dropped, 174 rows are exact duplicates and are removed, leaving 11,256 rows.
3. **Placeholders:** `-1` means "unknown". `domain_age` is `-1` in 1,769 rows (15.7%) and `domain_registration_length` in 46 rows. I kept `-1` as it is: it is not NaN, so the imputer does not touch it, and trees can use "unknown" as a signal. For Logistic Regression and KNN it is just a small number, which is a limitation.
4. **Feature relationships** (`correlation_heatmap.png`): only two pairs are above 0.9, `longest_words_raw` / `longest_word_path` (0.969) and `nb_and` / `nb_eq` (0.907).
5. **Distributions by class** (`feature_dist_by_class.png`; `length_url`, `nb_dots`, `nb_www`, `ratio_digits_url`, `google_index`, `page_rank`):
   - `google_index` separates the classes most clearly: value 1 is common for phishing and 0 for legitimate (I read 1 as "not found in Google's index").
   - `page_rank` is 0 for most phishing URLs, while legitimate sites are spread over 2 to 7. `nb_www` is 1 for most legitimate URLs and 0 for most phishing URLs.
   - Phishing URLs have a longer tail of `length_url` and a higher `ratio_digits_url`.
6. **Outliers** (`outliers_boxplot.png`): `length_url` (up to about 1,640), `nb_dots` (up to 24) and `ratio_digits_url` have many extreme values. `nb_www`, `google_index` and `page_rank` have none.
7. **Constant columns:** six were dropped: `nb_or`, `ratio_nullHyperlinks`, `ratio_intRedirection`, `ratio_intErrors`, `submit_email`, `sfh`.

## 3. Preprocessing pipeline
- After cleaning, the only non-numeric column is the target, so no `OneHotEncoder` or `OrdinalEncoder` is needed for features. The target is label-encoded.
- Stratified 80/20 split, `random_state=42`. All models use the exact same split (2,252 test rows: 1,143 legitimate, 1,109 phishing).
- **Why scaling:** features range from 0/1 flags to URL lengths in the hundreds. Logistic Regression is trained by gradient steps, so large features dominate and training converges slowly. KNN uses distances, so a large feature drowns out the others. Trees only compare one feature with a threshold, so scale does not matter.

## 4. Model results
Metrics: accuracy, precision, recall, F1 and the confusion matrix. Precision, recall and F1 are for the phishing class.

| Model | Scaled | Test acc | Precision | Recall | F1 | Train F1 | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Random Forest | no | 0.960 | 0.960 | 0.959 | 0.959 | 1.000 | 44 | 46 |
| SVC (RBF) | yes | 0.954 | 0.954 | 0.953 | 0.954 | 0.970 | 51 | 52 |
| Gradient Boosting | no | 0.946 | 0.940 | 0.951 | 0.946 | 0.964 | 67 | 54 |
| LogReg (scaled) | yes | 0.940 | 0.940 | 0.940 | 0.940 | 0.948 | 67 | 67 |
| KNN k=3 | yes | 0.935 | 0.950 | 0.915 | 0.932 | 0.968 | 53 | 94 |
| Decision Tree (full depth) | no | 0.933 | 0.932 | 0.931 | 0.932 | 1.000 | 75 | 76 |
| KNN k=11 | yes | 0.933 | 0.950 | 0.911 | 0.930 | 0.940 | 53 | 99 |
| Decision Tree (max_depth=5) | no | 0.918 | 0.925 | 0.907 | 0.916 | 0.938 | 82 | 103 |
| LogReg (unscaled) | no | 0.802 | 0.797 | 0.801 | 0.799 | 0.818 | 226 | 221 |

Decision tree depth sweep (`decision_tree_depth_curve.png`): test accuracy rises from 0.841 at depth 1 to a best of **0.939 at depth 12**, then falls slightly (0.936 at depth 20, 0.933 unlimited), while train accuracy rises to 1.000.

## 5. Critical analysis

**Q1. Best model overall; does it change with Recall or F1?**
Random Forest is best on accuracy (0.960), F1 and recall and has the fewest FP and FN, so the answer does not change. SVC and Gradient Boosting follow, but gaps of about 1 point come from one test split and may be noise.

**Q2. Underfitting and overfitting.**
- The full-depth Decision Tree overfits most: train F1 1.000 against 0.932 on test (gap 0.068). The train/test accuracy gap in the depth sweep grows from 0.027 at depth 1 to 0.067 at unlimited depth.
- Random Forest also reaches train F1 1.000, but its test F1 is the highest, and it beats the single tree by 2.7 points of accuracy (0.960 versus 0.933). That is the variance reduction of averaging many trees.
- KNN k=3 has a train/test accuracy gap of 0.034 and k=11 only 0.010: a small k means low bias and high variance.
- The depth-5 tree is slightly too simple (test 0.918). Unscaled Logistic Regression underfits strongly (train 0.819). Scaled Logistic Regression has the smallest gap (under 0.01) but is limited to a straight-line boundary.

**Q3. How data characteristics affected the model families.**
- **Feature scale.** Logistic Regression goes from 0.802 accuracy unscaled to 0.940 scaled (about 14 points of F1), and the unscaled model does not converge even with `max_iter=1000` (`ConvergenceWarning`; the scaled one converges without a warning). I also ran KNN without scaling: F1 falls from 0.9325 to 0.8319 for k=3 and from 0.9300 to 0.8243 for k=11, about 10 points. Trees and Random Forest were trained on unscaled data and are the best models.
- **Noise.** I added random Gaussian noise to the standardised train and test features as a stress test (noise level in standard deviations of each feature). Test F1 (my run; yours should match closely):

| Noise | LogReg | KNN k=11 | Decision Tree | Random Forest |
|---|---|---|---|---|
| 0.0 | 0.940 | 0.930 | 0.932 | 0.959 |
| 0.5 | 0.908 | 0.908 | 0.867 | 0.927 |
| 1.0 | 0.859 | 0.827 | 0.769 | 0.868 |

  The single deep tree suffers most because it memorises noise (down 6.6 points at 0.5, 16.4 at 1.0). Random Forest degrades much less (3.2 and 9.1) and is best at every level, but its lead over Logistic Regression is about 2 points up to noise 0.5 and under 1 point at 1.0. KNN is hurt most among the others at high noise.
- **Class imbalance.** None: the classes are 50/50, so no class weights or resampling were needed.
- **Outliers and duplicates.** Skewed features such as `length_url` affect distance-based and linear models, not trees. The 174 duplicate rows were removed before the split so they cannot inflate the scores.

**Q4. Which features matter, and what does it say about the decision boundaries?**
- Top-10 features: Random Forest `google_index`, `page_rank`, `nb_hyperlinks`, `web_traffic`, `nb_www`, `ratio_extHyperlinks`, `domain_age`, `longest_word_path`, `phish_hints`, `ratio_intHyperlinks`. Decision Tree `google_index`, `page_rank`, `nb_hyperlinks`, `nb_www`, `domain_age`, `nb_qm`, `web_traffic`, `phish_hints`, `safe_anchor`, `nb_hyphens`. Logistic Regression (|coefficient|) `longest_words_raw`, `page_rank`, `google_index`, `phish_hints`, `nb_semicolumn`, `nb_hyperlinks`, `nb_www`, `nb_hyphens`, `avg_words_raw`, `length_hostname`. KNN has no built-in importance.
- Random Forest and the Decision Tree share 7 of their top 10. Logistic Regression shares 5 with Random Forest (`google_index`, `page_rank`, `nb_hyperlinks`, `nb_www`, `phish_hints`) and 6 with the tree.
- This is plausible for phishing: such pages are new, often missing from Google's index, have no page rank or traffic, and use words such as "login" or "secure" in long, hyphenated URLs.
- **Decision boundaries (my interpretation).** Logistic Regression draws one straight boundary and must add many small URL clues together, so it favours URL-shape features. A tree cuts the space with axis-aligned splits such as "`google_index` = 1 and `page_rank` = 0", which suit flags and small-scale ranks, and a forest averages many such trees into a smoother boundary. KNN decides locally from the nearest URLs. Random Forest beating Logistic Regression by about 2 points suggests the true boundary is not perfectly linear.
- `longest_words_raw` and `longest_word_path` are 0.97 correlated, so single Logistic Regression coefficients should not be over-interpreted.

## 6. The security trade-off (FN vs FP)
Test set: 1,109 phishing and 1,143 legitimate URLs (`fp_vs_fn.png`, `confusion_matrices.png`).

| Model | FP (legit blocked) | FN (phishing missed) | Miss rate |
|---|---|---|---|
| Random Forest | 44 | 46 | 4.1% |
| LogReg (scaled) | 67 | 67 | 6.0% |
| KNN k=3 | 53 | 94 | 8.5% |
| KNN k=11 | 53 | 99 | 8.9% |
| Decision Tree (depth 5) | 82 | 103 | 9.3% |

- **Bank-grade filter or email gateway:** choose the fewest false negatives: Random Forest (46 missed, 4.1%). KNN is a poor choice because it misses about twice as much phishing as it wrongly blocks.
- **Consumer browser extension:** choose the fewest false positives: also Random Forest (44 blocked, 3.8%). If a very small model is needed, scaled Logistic Regression is the light alternative at 94.0% accuracy.
- Random Forest wins on both, so the models alone do not separate the two uses. A bank could also lower the decision threshold to catch more phishing at the price of more false positives. I did not test this.

## 7. Limitations
- One 80/20 split: differences of about 1 point may be noise. Cross-validation would be more reliable.
- No hyper-parameter tuning (default settings, `max_iter=1000`).
- The noise test is a stress test: noise was added to both train and test, and it turns 0/1 flags into continuous values. It is not a model of real-world noise.
- Reputation features such as `google_index`, `page_rank` and `domain_age` need outside lookups and may be missing for a brand-new legitimate site. `domain_age = -1` (15.7% of rows) is kept as a plain number.
- The data is a snapshot. Attackers change their tricks, so a model trained on it will get worse over time.
- I could not check how the dataset authors computed the features.