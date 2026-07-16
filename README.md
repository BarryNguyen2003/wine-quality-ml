# Wine Quality — Machine Learning

A machine learning project on the classic red + white **wine quality** dataset, covering three
techniques end-to-end: regression, classification with PCA, and clustering. Built in Python with
scikit-learn.

I made it to practise the full workflow — exploring data, building and comparing models, and
interpreting what the results actually mean.

## The data

The [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) dataset — 11
physicochemical features (alcohol, density, acidity, sulphates, …) and a quality score. I combined
the red and white sets, added a `type` column, and removed duplicates (5,320 wines).

## What's inside

### 1. Regression — predicting the quality score
- Explored feature correlations: **alcohol** has the strongest positive link to quality (0.47);
  density, volatile acidity, and chlorides are the most negative.
- Compared a mean baseline (RMSE **0.88**) against Linear Regression (RMSE **0.72**) and Ridge
  Regression at several alpha values, using learning curves to judge over/under-fitting.
- Ridge (alpha = 10) gave the most stable fit.

### 2. Classification with PCA — is a wine "high quality" (score ≥ 7)?
- Standardised the features and reduced 12 → **8 components** (retaining 90% of the variance).
- Compared **Logistic Regression (82% accuracy)** and **k-NN (k = 11, 84% accuracy)**.
- k-NN performed slightly better overall; both struggled on the minority "high quality" class
  because the data is imbalanced — an honest limitation discussed in the notebook.

### 3. K-Means clustering — natural groupings
- Used the elbow method to pick **k = 3**.
- The clusters line up almost perfectly with wine *type* (one cluster ≈99.5% red, the others
  ≈99.7% white) — meaning red vs white chemistry, not quality, is the dominant structure in the data.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook wine-quality-ml.ipynb
```

The two CSVs are included, so the notebook runs top to bottom as-is.

## Tools

Python · pandas · numpy · scikit-learn · matplotlib · seaborn

---

Built by Xuan Hoang Nguyen — Data Science & Marketing, Western Sydney University.
