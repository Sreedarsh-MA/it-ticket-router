---
title: IT Ticket Router
emoji: 🎫
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "6.30.0"
app_file: app.py
pinned: false
license: cc-by-4.0
short_description: Route IT support tickets to the right queue
---

# IT Ticket Router

Logistic regression over TF-IDF plus MiniLM embeddings, trained on 2,229 real IT
support tickets. Reports 0.80 macro-F1 under grouped 5-fold cross-validation.

Dataset: [Classification of IT Support Tickets](https://doi.org/10.5281/zenodo.7648117)
by Leonardo Santiago Benitez Pereira, CC BY 4.0, distributed via
[tasksource/it-support-tickets](https://huggingface.co/datasets/tasksource/it-support-tickets).
