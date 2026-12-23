# Bank Marketing: Predicting Term-Deposit Subscription

Data Mining course project (IGSR). We study a Portuguese bank's phone-marketing data and answer one
question: **can we tell, before a call is made, which customers will subscribe to a term deposit?**

The notebook covers the full pipeline: exploratory analysis, two supervised classifiers, customer
segmentation with K-Means, and association rules with Apriori.

## Dataset

[UCI Machine Learning Repository - Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing),
file `bank-additional-full.csv` (the "bank-additional-full" version).

| | |
| --- | --- |
| Rows | 41,188 customers |
| Input features | 20 |
| Target | `y` - did the customer subscribe to a term deposit? (yes / no) |
| Period | May 2008 - November 2010 |
| Class balance | ~11.3% subscribed |

Feature groups:

- **Customer profile** - `age`, `job`, `marital`, `education`, `default`, `housing`, `loan`
- **This campaign** - `contact`, `month`, `day_of_week`, `campaign`, `pdays`, `previous`, `poutcome`
- **Economic context** - `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`

The raw CSV is **not** included in this repository. Download it from the UCI link above.

## Methods

**1. Exploratory analysis.** Target balance, `unknown` counts per column, duplicate rows, subscription
rate broken down by job, marital status, education, contact type, month and previous outcome, plus
boxplots of the economic indicators.

**2. Preprocessing.** Drop the 12 exact duplicate rows; add `not_contacted_before` and set `pdays = 999`
to `-1`; encode the target as 0/1; **drop `duration`** because it is only known after the call and
would leak the answer; one train/test split shared by both models; one-hot encoding fitted on the
training set and aligned on the test set.

**3. Decision Tree.** `DecisionTreeClassifier` tuned over `max_depth` and `min_samples_leaf` with
5-fold cross-validation on the training set (scoring = F1).

**4. Neural Network.** `MLPClassifier` (adam, ReLU, early stopping) on standardised features, scaled
with statistics from the training set only, tuned with the same 5-fold cross-validation.

**5. Class imbalance.** Because ~11% of customers subscribed, accuracy is misleading (always predicting
"no" already scores ~89%). The notebook reports precision, recall, F1, ROC-AUC and PR-AUC, and tests
balanced class weights for the tree and decision thresholds for the network.

**6. K-Means clustering.** Clustering on customer-profile attributes only (age, job, marital,
education, housing, loan), K from 2 to 5 chosen by silhouette score (K = 5), then the subscription rate
of each cluster is profiled.

**7. Apriori association rules.** Age binned into young / middle-age / older, all attributes one-hot
encoded, `min_support` = 50 customers, confidence at or above the base subscription rate, lift > 1.
Rules are ranked by lift and reported with support, confidence, lift and customer count.

## Headline results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Decision Tree | ~0.90 | 0.583 | 0.281 | 0.379 | 0.784 |
| Neural Network | ~0.90 | higher than tree | lower than tree | 0.338 | 0.793 |

- At the default 0.5 threshold the Decision Tree has the higher F1; the network has the higher precision.
- Balanced class weights raise tree recall from 0.281 to 0.689 but drop precision from 0.583 to 0.260,
  leaving F1 roughly unchanged - a real trade-off for the bank to decide.
- K-Means (K = 5) finds the highest-subscribing segment among university-educated admin and management
  staff (13.6%) and the lowest among older married blue-collar customers with basic schooling (8.9%).
  Silhouette scores are low (~0.16), so the clusters are broad segments, not clean types.
- In the association rules, `job = student` appears in 9 of the 10 strongest rules, making student status
  the most consistent signal in the data.

## How to run

```bash
# 1. Python 3.9+ and the dependencies
pip install pandas scikit-learn matplotlib mlxtend jupyter

# 2. Get the data
#    Download bank-additional-full.csv from the UCI page linked above
#    and put it in the same folder as the notebook.

# 3. Start Jupyter and open the notebook
jupyter notebook bank_marketing_project.ipynb
```

Run the cells from top to bottom. The notebook reads the file with `sep=";"` - the UCI CSV is
semicolon-separated. The Apriori section needs `mlxtend`; if it is missing, `pip install mlxtend`
once and restart the kernel.

The notebook also opens directly in Google Colab (upload it, then upload the CSV next to it).

## Repository contents

```
README.md                      this file
bank_marketing_project.ipynb   the full analysis and results
```

## Team

Course project by **Farah**, **Mohamed Hossam**, **Omar Saeed** and **Moustafa Zaalouk**.

## Limitations

Clustering uses profile attributes only, so it leaves out the campaign and economic signals the EDA
found strongest. Classifier results come from a single train/test split and a single clustering run, so
small differences should be read cautiously. Association rules show association, not causation, and
many of the top rules overlap because they share the student characteristic. The data is from 2008-2010,
so economic conditions and customer behaviour may differ today.
