"""IT Ticket Router — Gradio demo for the hybrid TF-IDF + MiniLM classifier."""
from pathlib import Path

import gradio as gr

from classifier import HybridTicketClassifier

MODEL_PATH = Path(__file__).with_name("hybrid.joblib")
model = HybridTicketClassifier.load(MODEL_PATH)

EXAMPLES = [
    ["My Outlook is not syncing email since this morning"],
    ["I need access to the shared finance folder"],
    ["The printer on floor 3 shows offline"],
    ["Laptop screen flickers and shuts down"],
]

ATTRIBUTION = """
**How it works:** TF-IDF word and bi-gram features plus MiniLM sentence embeddings feed a
logistic-regression classifier trained on 2,229 real IT tickets.

**Model quality:** 0.80 macro-F1 on grouped 5-fold cross-validation (whole message
templates held out of training).

**Data:** *Classification of IT Support Tickets* by Leonardo Santiago Benitez Pereira,
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via
[tasksource](https://huggingface.co/datasets/tasksource/it-support-tickets).
Demo only — not a production triage system.
"""


def classify(text):
    text = (text or "").strip()
    if not text:
        return {}
    return dict(model.top_k(text, k=3))


with gr.Blocks(title="IT Ticket Router") as demo:
    gr.Markdown(
        "# IT Ticket Router\n"
        "Paste an IT support ticket and see which queue it belongs in."
    )
    with gr.Row():
        ticket = gr.Textbox(
            label="Ticket text",
            lines=4,
            placeholder="Paste the subject and description here...",
            scale=3,
        )
        prediction = gr.Label(label="Predicted category", num_top_classes=3, scale=2)
    button = gr.Button("Route ticket", variant="primary")
    button.click(classify, ticket, prediction)
    ticket.submit(classify, ticket, prediction)
    gr.Examples(EXAMPLES, inputs=ticket)
    gr.Markdown(ATTRIBUTION)


if __name__ == "__main__":
    demo.launch()
