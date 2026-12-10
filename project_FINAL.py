# =====================================================================
# Predicting Loss-Making Orders: Kaggle Superstore Dataset (ready to run)
# Run locally: python project_FINAL.py   (or paste into one Google Colab cell)
# If the Kaggle download fails, put "Sample - Superstore.csv" next to this file.
# =====================================================================
import subprocess, sys
try:
    import kagglehub
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])

# ---------- 1. Problem Discovery: imports ----------
import glob, os, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.model_selection import (train_test_split, cross_val_score, cross_val_predict,
    StratifiedKFold, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, RFE, SelectFromModel
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    ConfusionMatrixDisplay, roc_auc_score, roc_curve, precision_recall_curve, classification_report)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
print("Libraries loaded")

# ---------- 2.1 Load the Kaggle dataset ----------
CSV_PATH = None
try:
    import kagglehub
    folder = kagglehub.dataset_download("vivek468/superstore-dataset-final")
    CSV_PATH = glob.glob(os.path.join(folder, "*.csv"))[0]
    print("Downloaded from Kaggle:", CSV_PATH)
except Exception as e:
    print("Kaggle download not available, using local file. Reason:", type(e).__name__)
    CSV_PATH = "Sample - Superstore.csv"      # put the CSV in this folder if the download fails

for enc in ["utf-8", "cp1252", "latin-1"]:     # this file is not always UTF-8
    try:
        raw = pd.read_csv(CSV_PATH, encoding=enc); print("Read with encoding:", enc); break
    except UnicodeDecodeError:
        continue
raw.columns = (raw.columns.str.strip().str.lower().str.replace(r"[ \-]+", "_", regex=True))
d = raw.copy()
print("Rows, columns:", d.shape)
print("\nColumn data types:\n", d.dtypes)
print(d.head())

# ---------- 2.2 Inspect: row counts, data types, missing values, duplicates ----------
print("Missing values per column (only those with missing):")
print(d.isna().sum()[lambda s: s > 0] if d.isna().any().any() else "None")
print("\nUnique order_id:", d.order_id.nunique(), "of", len(d), "rows")
print("Repeated order_id rows:", d.order_id.duplicated().sum(), "(one order can contain several product lines)")
cols_wo_id = [c for c in d.columns if c != "row_id"]
print("Fully duplicated order lines (all columns except row_id):", d.duplicated(subset=cols_wo_id).sum())
print("Duplicate row_id:", d.row_id.duplicated().sum())
print("\nInvalid values -> quantity <= 0:", (d.quantity <= 0).sum(),
      "| sales < 0:", (d.sales < 0).sum(), "| discount outside 0-1:", (~d.discount.between(0, 1)).sum())

# ---------- 2.3 Clean and prepare (every change is documented) ----------
n0 = len(d)
d = d.drop_duplicates(subset=cols_wo_id, keep="first")
print("Removed duplicate lines:", n0 - len(d))

def parse_dates(s):
    for fmt in ["%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"]:
        out = pd.to_datetime(s, format=fmt, errors="coerce")
        if out.isna().mean() < 0.01: return out
    return pd.to_datetime(s, errors="coerce")
d["order_date"] = parse_dates(d.order_date)
d["ship_date"]  = parse_dates(d.ship_date)

for c in d.select_dtypes("object").columns:
    d[c] = d[c].astype(str).str.strip()
for c in ["ship_mode", "segment", "region", "category", "sub_category"]:
    d[c] = d[c].str.title()

n1 = len(d)
d = d[(d.quantity > 0) & (d.discount.between(0, 1)) & (d.sales >= 0)]
print("Removed invalid rows:", n1 - len(d))

num_cols = d.select_dtypes("number").columns
for c in num_cols:
    if d[c].isna().any(): d[c] = d[c].fillna(d[c].median()); print("Imputed median:", c)
for c in d.select_dtypes("object").columns:
    if d[c].isna().any(): d[c] = d[c].fillna(d[c].mode()[0]); print("Imputed mode:", c)
print("Rows after cleaning:", len(d), "| remaining missing:", int(d.isna().sum().sum()))
print("Ship modes:", sorted(d.ship_mode.unique()))

# ---------- 2.4 Derived fields ----------
d["gross_revenue"] = d.sales / (1 - d.discount.clip(upper=0.99))        # sales is already after discount
d["unit_price"]    = d.gross_revenue / d.quantity
d["net_revenue"]   = d.quantity * d.unit_price * (1 - d.discount)       # = sales
d["order_month"]   = d.order_date.dt.month
d["order_year"]    = d.order_date.dt.year
d["ship_days"]     = (d.ship_date - d.order_date).dt.days
d["profit_margin"] = d.profit / d.sales.replace(0, np.nan)
d["is_loss"]       = (d.profit < 0).astype(int)                          # TARGET
print("net_revenue matches sales:", np.allclose(d.net_revenue, d.sales, rtol=1e-3))
print(d[["order_id","quantity","unit_price","discount","net_revenue","order_month","ship_days","profit","is_loss"]].head())

# ---------- 2.5 Date range and summary statistics ----------
print("Date range:", d.order_date.min().date(), "to", d.order_date.max().date())
print("Rows:", len(d), "| Columns:", d.shape[1])
print()
print(d[["quantity","unit_price","discount","sales","profit","ship_days"]].describe().round(2))
print("\nLoss-making share (is_loss = 1):", round(d.is_loss.mean(), 3))
print(d.is_loss.value_counts())

# ---------- 2.6 Visual exploration (close each chart window to continue) ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
sns.countplot(x="is_loss", data=d, ax=ax[0,0]); ax[0,0].set_title("Class balance (0 = profit, 1 = loss)")
d.groupby("discount").is_loss.mean().plot(marker="o", ax=ax[0,1], title="Loss rate by discount")
d.groupby("category").is_loss.mean().sort_values().plot.barh(ax=ax[1,0], title="Loss rate by category")
d.groupby("ship_mode").is_loss.mean().sort_values().plot.barh(ax=ax[1,1], title="Loss rate by ship mode")
plt.tight_layout(); plt.show()

plt.figure(figsize=(8, 5.5))
d.groupby("sub_category").is_loss.mean().sort_values().plot.barh()
plt.title("Loss rate by sub-category"); plt.xlabel("Share of lines with a loss"); plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
d.groupby(d.order_date.dt.to_period("M")).sales.sum().plot(ax=ax[0], title="Monthly sales")
d.groupby(d.order_date.dt.to_period("M")).profit.sum().plot(ax=ax[1], title="Monthly profit", color="green")
plt.tight_layout(); plt.show()

num = ["quantity","unit_price","discount","net_revenue","ship_days","profit","is_loss"]
plt.figure(figsize=(7.5, 6)); sns.heatmap(d[num].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation matrix"); plt.tight_layout(); plt.show()
print("Correlation with is_loss:\n", d[num].corr()["is_loss"].drop("is_loss").round(3).sort_values())

# ---------- 4.1 Encode features and split (80/20, stratified) ----------
features = ["quantity","unit_price","discount","net_revenue","order_month",
            "ship_mode","segment","region","category","sub_category"]
X = pd.get_dummies(d[features], drop_first=True).astype(float)
y = d.is_loss
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
print("Features after encoding:", X.shape[1])
print("Train:", Xtr.shape, "| Test:", Xte.shape)
print("Loss rate train / test:", round(ytr.mean(), 3), "/", round(yte.mean(), 3))
sc = StandardScaler().fit(Xtr)
Xtr_s = pd.DataFrame(sc.transform(Xtr), columns=X.columns, index=Xtr.index)
Xte_s = pd.DataFrame(sc.transform(Xte), columns=X.columns, index=Xte.index)

# ---------- 4.2 Feature selection (filter, wrapper, embedded) ----------
K = 15
skb = SelectKBest(f_classif, k="all").fit(Xtr_s, ytr)
fs = pd.Series(skb.scores_, index=X.columns).sort_values(ascending=False)
print("FILTER - ANOVA F top 10:\n", fs.head(10).round(1))

rfe = RFE(LogisticRegression(max_iter=2000), n_features_to_select=K).fit(Xtr_s, ytr)
rfe_feats = list(X.columns[rfe.support_])
print("\nWRAPPER - RFE selected", K, "features:\n", rfe_feats)

try:                                              # older scikit-learn
    l1_model = LogisticRegression(penalty="l1", solver="liblinear", C=0.1)
except TypeError:                                 # newer scikit-learn removed "penalty"
    l1_model = LogisticRegression(l1_ratio=1, solver="liblinear", C=0.1)
l1 = SelectFromModel(l1_model, max_features=K).fit(Xtr_s, ytr)
print("\nEMBEDDED (L1) kept:", list(X.columns[l1.get_support()]))

rf0 = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(Xtr, ytr)
imp = pd.Series(rf0.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nEMBEDDED (Random Forest importance) top 10:\n", imp.head(10).round(3))
imp.head(12)[::-1].plot.barh(figsize=(7, 5), title="Random Forest feature importance (embedded)")
plt.tight_layout(); plt.show()

sel = rfe_feats
print("Final features used:", len(sel)); print(sel)

# ---------- 4.3 Train the models and cross-validate ----------
logit = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr_s[sel], ytr)
rf = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5, class_weight="balanced",
                            random_state=42, n_jobs=-1).fit(Xtr[sel], ytr)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, m, Xa in [("Logistic Regression", logit, Xtr_s[sel]), ("Random Forest", rf, Xtr[sel])]:
    s = cross_val_score(m, Xa, ytr, cv=cv, scoring="f1")
    print(f"{name}: 5-fold CV F1 = {s.mean():.3f} +/- {s.std():.3f}")

# ---------- 4.3b Tune the Random Forest (takes about a minute) ----------
param_grid = {"max_depth": [6, 10, None], "min_samples_leaf": [3, 5, 10]}
gs = GridSearchCV(RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
                  param_grid, cv=3, scoring="f1", n_jobs=-1).fit(Xtr[sel], ytr)
print("Best parameters:", gs.best_params_)
print("Best 3-fold CV F1:", round(gs.best_score_, 3))
rf = gs.best_estimator_          # the tuned model replaces the earlier forest

# ---------- 4.4 Diagnostics for a classification model ----------
coef = pd.Series(logit.coef_[0], index=sel).sort_values()
print("Standardised logistic coefficients (positive = raises odds of a loss):\n", coef.round(3))
coef.plot.barh(figsize=(7, 5), title="Logistic regression coefficients"); plt.axvline(0, color="k")
plt.tight_layout(); plt.show()

# ---------- 5.1 Evaluation on the unseen test set ----------
res = {}
for name, m, Xa in [("Logistic Regression", logit, Xte_s[sel]), ("Random Forest", rf, Xte[sel])]:
    p = m.predict(Xa); pr = m.predict_proba(Xa)[:, 1]
    res[name] = dict(Accuracy=accuracy_score(yte, p), Precision=precision_score(yte, p),
                     Recall=recall_score(yte, p), F1=f1_score(yte, p), AUC=roc_auc_score(yte, pr), pred=p, prob=pr)
tab = pd.DataFrame({k: {m: v for m, v in r.items() if m not in ("pred", "prob")} for k, r in res.items()}).T.round(3)
print(tab)
print("\nMajority-class baseline accuracy (always predict 'profit'):", round(1 - yte.mean(), 3), "| its recall = 0")
best = tab.F1.idxmax(); print("Best model by F1:", best)

# ---------- 5.2 Confusion matrices ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (name, r) in zip(ax, res.items()):
    ConfusionMatrixDisplay(confusion_matrix(yte, r["pred"]), display_labels=["Profit", "Loss"]).plot(ax=a, colorbar=False)
    a.set_title(name)
plt.tight_layout(); plt.show()
print(classification_report(yte, res[best]["pred"], target_names=["Profit", "Loss"]))

# ---------- 5.3 ROC and precision-recall curves ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for name, r in res.items():
    f, t, _ = roc_curve(yte, r["prob"]); ax[0].plot(f, t, label=f"{name} (AUC={r['AUC']:.2f})")
    p, rc, _ = precision_recall_curve(yte, r["prob"]); ax[1].plot(rc, p, label=name)
ax[0].plot([0,1],[0,1],"k--"); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("ROC curves"); ax[0].legend()
ax[1].axhline(yte.mean(), color="k", ls="--", label="Base rate"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
ax[1].set_title("Precision-recall curves"); ax[1].legend()
plt.tight_layout(); plt.show()

# ---------- 5.4 Reliability checks: overfitting, calibration, permutation importance ----------
mbest = logit if best == "Logistic Regression" else rf
Xb_tr = Xtr_s[sel] if best == "Logistic Regression" else Xtr[sel]
Xb_te = Xte_s[sel] if best == "Logistic Regression" else Xte[sel]
print(f"{best}: train F1 = {f1_score(ytr, mbest.predict(Xb_tr)):.3f} vs test F1 = {res[best]['F1']:.3f} (a small gap means little overfitting)")

fr, mp = calibration_curve(yte, res[best]["prob"], n_bins=8)
plt.figure(figsize=(5, 5)); plt.plot(mp, fr, "o-", label=best); plt.plot([0,1],[0,1],"k--", label="Perfect")
plt.xlabel("Mean predicted probability"); plt.ylabel("Observed share of losses")
plt.title("Calibration plot"); plt.legend(); plt.tight_layout(); plt.show()

pi = permutation_importance(mbest, Xb_te, yte, scoring="f1", n_repeats=10, random_state=42)
pis = pd.Series(pi.importances_mean, index=sel).sort_values(ascending=False)
print("Permutation importance (drop in F1 when the feature is shuffled):\n", pis.head(10).round(3))

# ---------- 5.5 Choose a decision threshold (from training data only) ----------
cv_prob = cross_val_predict(mbest, Xb_tr, ytr, cv=cv, method="predict_proba")[:, 1]
pp, rr, tt = precision_recall_curve(ytr, cv_prob)
f1s = 2 * pp[:-1] * rr[:-1] / (pp[:-1] + rr[:-1] + 1e-9)
thr = tt[np.argmax(f1s)]
print(f"Threshold chosen on training data: {thr:.2f}")
rows = {}
for label, t in [("Default 0.50", 0.5), (f"Tuned {thr:.2f}", thr)]:
    p = (res[best]["prob"] >= t).astype(int)
    rows[label] = dict(Accuracy=accuracy_score(yte, p), Precision=precision_score(yte, p),
                       Recall=recall_score(yte, p), F1=f1_score(yte, p))
print(pd.DataFrame(rows).T.round(3))

# ---------- 5.6 Hypothesis test: discount >= 20% vs loss ----------
ct = pd.crosstab(d.discount >= 0.20, d.is_loss)
chi2, pval, dof, _ = chi2_contingency(ct)
print(ct.rename(index={False: "discount < 20%", True: "discount >= 20%"}, columns={0: "profit", 1: "loss"}))
print(f"\nChi-square = {chi2:.1f}, p-value = {pval:.2e}")
print("Decision:", "reject H0 (loss rate differs by discount level)" if pval < 0.05 else "fail to reject H0 (no significant difference)")

# ---------- 5.7 Out-of-time validation (train on earlier years, test on latest year) ----------
last_year = d.order_year.max()
train_mask = (d.order_year < last_year).values
Xo_tr, Xo_te = X[train_mask], X[~train_mask]
yo_tr, yo_te = y[train_mask], y[~train_mask]
rf_time = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1,
                                 **gs.best_params_).fit(Xo_tr, yo_tr)
po = rf_time.predict(Xo_te); pro = rf_time.predict_proba(Xo_te)[:, 1]
print(f"Train: orders before {last_year} ({len(Xo_tr)}) | Test: orders in {last_year} ({len(Xo_te)})")
print(pd.Series(dict(Accuracy=accuracy_score(yo_te, po), Precision=precision_score(yo_te, po),
                     Recall=recall_score(yo_te, po), F1=f1_score(yo_te, po), AUC=roc_auc_score(yo_te, pro))).round(3))
print("\nIf these scores are close to the random-split results, the model generalises to future orders.")

# ---------- 6. Summary of findings and recommendations (numbers for your report) ----------
hi = d[d.discount >= 0.2].is_loss.mean(); lo = d[d.discount < 0.2].is_loss.mean()
print(f"1) Loss rate with discount >= 20%: {hi:.1%} vs below 20%: {lo:.1%}")
print("\n2) Loss rate by category:\n", d.groupby("category").is_loss.mean().round(3).sort_values(ascending=False).to_string())
print("\n3) Five sub-categories with the highest loss rate:\n", d.groupby("sub_category").is_loss.mean().round(3).sort_values(ascending=False).head(5).to_string())
print("\n4) Total profit by sub-category (worst 5):\n", d.groupby("sub_category").profit.sum().round(0).sort_values().head(5).to_string())
print("\n5) Loss rate by ship mode:\n", d.groupby("ship_mode").is_loss.mean().round(3).to_string())
loss_total = d[d.is_loss == 1].profit.sum(); gain_total = d[d.is_loss == 0].profit.sum()
print(f"\n6) Profit lost on loss-making lines: {loss_total:,.0f} vs profit earned elsewhere: {gain_total:,.0f} (net {loss_total + gain_total:,.0f})")
r = res[best]
print(f"\n7) Best model: {best} | accuracy {r['Accuracy']:.2f}, precision {r['Precision']:.2f}, recall {r['Recall']:.2f}, F1 {r['F1']:.2f}, AUC {r['AUC']:.2f}")
print("\n8) Top predictors (permutation importance):", ", ".join(pis.head(3).index))

print("\nLoss rate and number of lines at each discount level:")
print(d.groupby("discount").is_loss.agg(loss_rate="mean", lines="count").round(3).to_string())