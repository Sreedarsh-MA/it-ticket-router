# IT Ticket Router

Classifies IT support tickets into the 7 queues used by a service desk: **Active Directory, Computer-Services, EOL, Fileservice, O365, Software, Support general**.

A logistic-regression model over **TF-IDF n-grams + MiniLM sentence embeddings**, trained on **2,229 real tickets**. Runs offline after a one-time model download, and ships with a ready-to-deploy Gradio demo.

## Results

Grouped 5-fold cross-validation (whole message templates held out of training), plus a deduplicated held-out test — so the score reflects new tickets, not memorised templates.

| Model | Macro-F1 | Accuracy |
|---|---:|---:|
| Majority class | 0.050 | 0.210 |
| MiniLM embeddings only | 0.740 | 0.759 |
| TF-IDF + logistic regression | 0.753 | — |
| **Hybrid TF-IDF + MiniLM** | **0.800** | **0.830** |

Per class (hybrid, held-out):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Active Directory | 0.543 | 0.564 | 0.554 | 133 |
| Computer-Services | 0.835 | 0.858 | 0.847 | 106 |
| EOL | 0.990 | 1.000 | 0.995 | 103 |
| Fileservice | 0.975 | 0.924 | 0.949 | 684 |
| O365 | 0.580 | 0.826 | 0.682 | 219 |
| Software | 0.684 | 0.829 | 0.749 | 222 |
| Support general | 0.900 | 0.766 | 0.828 | 762 |

## Verified example run

```
$ printf 'My Outlook is not syncing...\nI need access to the shared finance folder\n...' | python src/predict.py

My Outlook is not syncing email since this morning
   91.2%  O365
    7.1%  Support general

I need access to the shared finance folder
   87.5%  Fileservice
    5.1%  O365

The printer on floor 3 shows offline
   99.7%  Computer-Services
```

Ambiguous tickets spread their probability mass instead of faking confidence.

## How it works

```
src/prepare_data.py   download + normalise datasets into CSVs
src/baseline.py       TF-IDF + LogReg baseline, grouped 5-fold OOF
src/embed_compare.py  MiniLM-only vs TF-IDF+MiniLM comparison
src/train_final.py    train final hybrid on all labelled tickets -> models/hybrid.joblib
src/predict.py        classify from CLI or stdin
space/                Gradio app (HF Space ready) with the trained model
```

- **Features:** TF-IDF (word 1–2 grams, min_df=2, sublinear TF) hstacked with 384-dim `all-MiniLM-L6-v2` embeddings
- **Classifier:** `LogisticRegression(class_weight="balanced", C=5, max_iter=3000)`
- **Leakage discipline:** grouped folds keep duplicate templates on one side of the split; a deduplicated test set confirms the gain is real

## Run

```bash
pip install -r requirements.txt

# classify
python src/predict.py "VPN disconnects every 10 minutes"
printf 'one ticket per line\n' | python src/predict.py

# rebuild the model (data CSVs are included)
python src/train_final.py

# demo app
cd space && pip install -r requirements.txt && python app.py
```

## Data & attribution

Real tickets: *Classification of IT Support Tickets* by Leonardo Santiago Benitez Pereira — [DOI 10.5281/zenodo.7648117](https://doi.org/10.5281/zenodo.7648117), **CC BY 4.0**, distributed via [tasksource/it-support-tickets](https://huggingface.co/datasets/tasksource/it-support-tickets). Synthetic tickets (early experiments only): Console-AI/IT-helpdesk-synthetic-tickets, MIT.

Demo only — not a production triage system.

## What I learned

- On short, keyword-heavy tickets, embeddings alone lose to plain TF-IDF; combining them gained ~5 points of macro-F1
- Template leakage is real in ticket datasets — deduplicating the test set dropped baseline macro-F1 from 0.759 to 0.713, so grouped folds are the honest number
- The confusion matrix shows the hard boundary: Active Directory tickets leak into O365 and Support general; `class_weight="balanced"` keeps those smaller classes from collapsing
