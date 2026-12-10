"""
report_tabs.py - HTML for the "Benchmark Evaluation Matrix" and "System Architecture
& Ledger" tabs. Every score shown comes from paper_figures/results.json, which
evaluate_models.py measures; nothing is typed in by hand.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = "DeBERTa (proposed)"
SETS = ["Twitter", "Reddit", "Situations"]

CARD = ("font-family:'Inter', sans-serif; background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; "
        "padding:20px; box-shadow:0 4px 12px rgba(0,0,0,0.03); overflow-x:auto;")
TALL_CARD = ("font-family:'Inter', sans-serif; background:linear-gradient(145deg, #ffffff, #f8fafc); padding:24px; "
             "border-radius:12px; border:1px solid #cbd5e1; box-shadow: 0 4px 20px rgba(148, 163, 184, 0.05); "
             "height:100%;")
HEAD_ROW = "background:#f1f5f9; color:#475569; font-size:11px; text-transform:uppercase;"
CELL = "padding:9px 8px; border:1px solid #cbd5e1;"
TITLE = ("margin-bottom:14px; font-weight:700; color:#0f172a; font-size:13px; text-transform:uppercase; "
         "letter-spacing:0.8px;")
NOTE = "margin-top:14px; font-size:11px; color:#64748b; line-height:1.6;"
SUBHEAD = "margin:0 0 4px 0; font-size:12px; color:#0f172a; text-transform:uppercase; letter-spacing:0.5px;"
BODY = "margin:0; font-size:12px; color:#475569; line-height:1.5;"

MISSING = (f"<div style=\"{CARD} color:#b45309; font-size:13px;\">No measured results found. Run "
           "<code>evaluate_models.py</code> to create <code>paper_figures/results.json</code>.</div>")


def _load():
    path = os.path.join(HERE, "paper_figures", "results.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


R = _load()


def _pooled(name):
    """Accuracy over all test sentences of the three sets together."""
    sets = R["models"][name]["sets"]
    sizes = R["test_sizes"]
    return sum(sets[s]["accuracy"] * sizes[s] for s in SETS) / sum(sizes.values())


def performance_html():
    if R is None:
        return MISSING
    d = R["models"][OURS]["sets"]["Twitter"]
    cm, classes = d["confusion_matrix"], R["classes"]
    heads = "".join(f'<th style="{CELL}">{h}</th>' for h in ("Accuracy", "Precision", "Recall", "F1-score"))
    values = "".join(
        f'<td style="padding:16px; border:1px solid #cbd5e1; color:{color};">{d[key] * 100:.1f}%</td>'
        for key, color in (("accuracy", "#059669"), ("precision", "#2563eb"), ("recall", "#7c3aed"),
                           ("f1", "#d97706")))
    rows = sorted(((cm[i][i] / sum(cm[i]), c, cm[i][i], sum(cm[i])) for i, c in enumerate(classes)), reverse=True)
    breakdown = "".join(f"<div>• <b>{c.capitalize()}</b>: {share * 100:.1f}% ({right}/{total} correct)</div>"
                        for share, c, right, total in rows)
    return f"""
    <div style="{CARD}">
        <h3 style="margin-top:0; color:#0f172a; font-size:14px; text-transform:uppercase; letter-spacing:1px; border-bottom:1px solid #e2e8f0; padding-bottom:10px;">
            Proposed model: DeBERTa-v3 (Twitter test set)
        </h3>
        <table style="width:100%; border-collapse:collapse; text-align:center; margin-top:15px; font-family:'JetBrains Mono';">
            <thead><tr style="{HEAD_ROW}">{heads}</tr></thead>
            <tbody><tr style="font-weight:700; font-size:16px; color:#0f172a;">{values}</tr></tbody>
        </table>
        <div style="margin-top:25px;">
            <h4 style="font-size:12px; color:#475569; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:8px;">Class-level recall</h4>
            <div style="font-size:12px; line-height:1.8; color:#334155; font-family:'JetBrains Mono';">{breakdown}</div>
        </div>
        <div style="{NOTE}">Precision, recall and F1 are macro averages over the six classes.</div>
    </div>
    """


def confusion_html():
    if R is None:
        return MISSING
    d = R["models"][OURS]["sets"]["Twitter"]
    cm = d["confusion_matrix"]
    labels = [c.capitalize() for c in R["classes"]]
    n, max_val = R["test_sizes"]["Twitter"], max(max(r) for r in cm)
    correct = sum(cm[i][i] for i in range(len(cm)))
    head = "".join(f'<th style="{CELL}">{label}</th>' for label in labels)
    body = ""
    for i, row in enumerate(cm):
        total = sum(row)
        body += (f'<tr><td style="font-weight:700; background:#f8fafc; border:1px solid #cbd5e1; '
                 f'color:#0f172a; padding:8px;">{labels[i]}</td>')
        for val in row:
            intensity = val / max_val
            alpha = max(0.04, intensity * 0.85) if val > 0 else 0.02
            color = "#ffffff" if intensity > 0.4 else "#0f172a"
            body += (f'<td style="background:rgba(37, 99, 235, {alpha:.2f}); color:{color}; border:1px solid #cbd5e1; '
                     f'padding:8px 4px;"><b>{val}</b><br><span style="font-size:10px; opacity:0.85;">'
                     f'{val / total * 100:.1f}%</span></td>')
        body += (f'<td style="font-weight:700; background:#f0fdf4; border:1px solid #cbd5e1; color:#15803d; '
                 f'padding:8px;">{row[i] / total * 100:.1f}%</td></tr>')
    return f"""
    <div style="{CARD}">
        <div style="{TITLE}">Confusion Matrix: DeBERTa-v3 on dair-ai/emotion (N={n:,} test set)</div>
        <table style="width:100%; border-collapse:collapse; text-align:center; font-size:12px; font-family:'JetBrains Mono';">
            <thead><tr style="{HEAD_ROW}"><th style="{CELL}">True \\ Pred</th>{head}
                <th style="{CELL} background:#e2e8f0; color:#0f172a;">Recall</th></tr></thead>
            <tbody>{body}</tbody>
        </table>
        <div style="{NOTE} display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px;">
            <span>Benchmark test split: {n:,} samples</span>
            <span style="font-weight:600; color:#059669;">Overall Accuracy: {d['accuracy'] * 100:.1f}% ({correct:,} / {n:,} correct)</span>
        </div>
    </div>
    """


def comparison_html():
    if R is None:
        return MISSING
    models, sizes = R["models"], R["test_sizes"]
    best = {(s, k): max(e["sets"][s][k] for e in models.values()) for s in SETS for k in ("accuracy", "f1")}
    best_pooled = max(_pooled(m) for m in models)
    head = "".join(f'<th style="{CELL}" colspan="2">{s} (n={sizes[s]:,})</th>' for s in SETS)
    sub = "".join(f'<th style="{CELL}">Acc</th><th style="{CELL}">F1</th>' for _ in SETS)

    def cell(value, is_best):
        style = " background:#f0fdf4; color:#15803d; font-weight:700;" if is_best else ""
        return f'<td style="{CELL}{style}">{value * 100:.1f}</td>'

    body = ""
    for name, e in models.items():
        weight = "700" if name == OURS else "500"
        body += (f'<tr><td style="{CELL} text-align:left; font-weight:{weight}; color:#0f172a;">{name}</td>'
                 f'<td style="{CELL}">{e["params_million"]:.0f}M</td><td style="{CELL}">{e["latency_ms"]:.1f} ms</td>')
        for s in SETS:
            for k in ("accuracy", "f1"):
                body += cell(e["sets"][s][k], e["sets"][s][k] == best[(s, k)])
        body += cell(_pooled(name), _pooled(name) == best_pooled) + "</tr>"
    return f"""
    <div style="{CARD} margin-top:12px;">
        <div style="{TITLE}">All models on three test sets (%)</div>
        <table style="width:100%; border-collapse:collapse; text-align:center; font-size:12px; font-family:'JetBrains Mono'; color:#334155;">
            <thead>
                <tr style="{HEAD_ROW}"><th style="{CELL}" rowspan="2">Model</th><th style="{CELL}" rowspan="2">Params</th>
                    <th style="{CELL}" rowspan="2">Latency</th>{head}<th style="{CELL}" rowspan="2">Overall Acc</th></tr>
                <tr style="{HEAD_ROW}">{sub}</tr>
            </thead>
            <tbody>{body}</tbody>
        </table>
        <div style="{NOTE}">
            Scored on the six shared emotions (sadness, joy, love, anger, fear, surprise); F1 is the macro average.
            "RoBERTa" and "ModernBERT" were trained on Reddit only and "DistilBERT" on Twitter only.
            "RoBERTa (3 sources)" is the research baseline trained like the proposed model (not selectable in this app).
            These are model-only scores: the negative-intent adjustment used for live predictions scores
            {" / ".join(f"{R['adjustment'][s]['accuracy'] * 100:.1f}" for s in SETS)} on the three sets.
        </div>
    </div>
    """


def training_html():
    if R is None:
        return MISSING
    train = R["dataset"]["train"]
    count = lambda source: sum(train[source])
    total = sum(count(source) for source in train)
    params = [("Learning Rate", "2e-5 (AdamW, 10% warm-up)"), ("Batch Size", "32"), ("Epochs", "3"),
              ("Max Length", "96 tokens"), ("Backbone", "DeBERTa-v3-base"), ("Semantic Model", "all-MiniLM-L6-v2")]
    rows = "".join(f'<tr style="border-bottom:1px solid #cbd5e1;"><td style="padding:6px 0; color:#64748b;">{k}</td>'
                   f'<td style="text-align:right; color:#0f172a;">{v}</td></tr>' for k, v in params)
    rows += ('<tr style="border-bottom:1px solid #cbd5e1;"><td style="padding:6px 0; color:#64748b;">'
             'Test Accuracy (6 emotions)</td><td style="text-align:right; color:#059669; font-weight:bold;">'
             f'{_pooled(OURS) * 100:.1f}%</td></tr>')
    box = [("Task", "7 emotions + neutral (8 classes)"),
           ("Data", f"{total:,} training sentences"),
           ("Sources", f"Twitter {count('Twitter'):,} · Reddit {count('Reddit'):,} · "
                       f"Situations {count('Situations'):,} · Synthetic {count('Synthetic'):,}"),
           ("Optimization", "Fine-tuned encoder and head, word embeddings frozen"),
           ("Trainable Params", "86,047,496"),
           ("Frozen Params", "98,380,800 (word embeddings)")]
    lines = "<br>".join(f'<span style="color:#64748b;">• {k}:</span> <span style="color:#0f172a;">{v}</span>'
                        for k, v in box)
    return f"""
    <div style="{TALL_CARD}">
        <h2 style="color:#2563eb; font-size:18px; font-weight:700; margin-top:0; margin-bottom:15px; border-bottom:1px solid #e2e8f0; padding-bottom:10px;">
            How the Proposed Model Was Made & Trained
        </h2>
        <div style="margin-bottom:20px; font-size:13px; line-height:1.6; color:#475569;">
            One DeBERTa-v3-base encoder is fine-tuned on three kinds of text (tweets, Reddit comments and
            descriptions of real-life situations), so that it works beyond a single writing style.
        </div>
        <div style="background:#f1f5f9; border:1px solid #cbd5e1; padding:15px; border-radius:8px; margin-bottom:20px; font-family:'JetBrains Mono'; font-size:12px; line-height:1.8;">
            <strong style="color:#4f46e5;">DEBERTA-V3 MULTI-SOURCE TRAINING</strong><br>{lines}
        </div>
        <h3 style="color:#0f172a; font-size:13px; text-transform:uppercase; letter-spacing:1px; margin-bottom:10px; font-weight:700;">
            Academic Training Parameters
        </h3>
        <table style="width:100%; border-collapse:collapse; font-size:12px; font-family:'JetBrains Mono'; margin-bottom:20px; color:#475569;">{rows}</table>
    </div>
    """


def specs_html():
    distil = "" if R is None else (f" Measured accuracy on the Twitter test set: "
                                   f"{R['models']['DistilBERT']['sets']['Twitter']['accuracy'] * 100:.1f}%.")
    return f"""
    <div style="{TALL_CARD}">
        <h2 style="color:#7c3aed; font-size:18px; font-weight:700; margin-top:0; margin-bottom:15px; border-bottom:1px solid #e2e8f0; padding-bottom:10px;">
            Model Architecture Specs
        </h2>
        <div style="margin-bottom:20px;">
            <h4 style="{SUBHEAD}">1. Selectable Classifier Backbones</h4>
            <p style="{BODY}">
                <strong>DeBERTa-v3-base (proposed):</strong> 8 classes, trained on three sources.<br>
                <strong>ModernBERT-Large:</strong> 28 GoEmotions labels.<br>
                <strong>RoBERTa-base:</strong> 28 GoEmotions labels.<br>
                <strong>DistilBERT-dair_ai:</strong> 6 emotions, classification head trained on Twitter.{distil}
            </p>
        </div>
        <div style="margin-bottom:20px;">
            <h4 style="{SUBHEAD}">2. Negative-Intent Adjustment</h4>
            <p style="{BODY}">
                Threats and insults often carry no emotion word. Text patterns, similarity to 34 example
                sentences, toxic-bert and an SST-2 sentiment model estimate negative intent, and the
                classifier scores are blended towards the matching emotions.
            </p>
        </div>
        <div style="margin-bottom:20px;">
            <h4 style="{SUBHEAD}">3. Explainable AI Occlusion Perturbation</h4>
            <p style="{BODY} font-family:'JetBrains Mono';">
                We measure token importance score: <br>
                <span style="color:#2563eb; font-weight:bold;">A(w_i) = P(C | T) - P(C | T \\ {{w_i}})</span><br>
                Each word is dropped in turn. Scores are scaled by the largest change, and words that
                lower the prediction are shown as zero.
            </p>
        </div>
        <div>
            <h4 style="{SUBHEAD}">4. Dense Semantic Proximity Mapping</h4>
            <p style="{BODY}">
                <code>all-MiniLM-L6-v2</code> encodes the input text and 183 emotion words into vectors, and
                the closest word is shown by cosine similarity:<br>
                <strong style="color:#7c3aed;">Cos(θ) = (A • B) / (||A|| ||B||)</strong>
            </p>
        </div>
    </div>
    """
