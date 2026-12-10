"""
app.py — Academic Emotion Intelligence Engine
=============================================
A state-of-the-art research-grade UI utilizing dual model backbones
(ModernBERT-Large GoEmotions & custom fine-tuned DistilBERT), SentenceTransformers
for 200+ open-vocabulary emotion semantic expansion, and real-time occlusion-based XAI.
Features interactive session history logging, architecture ledger, and interactive
benchmark evaluation matrix measured by evaluate_models.py.
"""

import os
import sys
import math
import time
import datetime

# Ensure Windows loopback access for Gradio
os.environ['NO_PROXY'] = 'localhost,127.0.0.1,::1'
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import gradio as gr
import plotly.graph_objects as go
from core_engine import EmotionEngine
import report_tabs

# Initialize the heavy ML engine
engine = EmotionEngine()

# Session history state container
HISTORY_LOG = []

# One fixed chart colour per emotion (28 GoEmotions labels and the custom models)
EMOTION_COLORS = {
    "admiration": "#f59e0b", "amusement": "#fbbf24", "anger": "#ef4444", "annoyance": "#f97316",
    "approval": "#22c55e", "caring": "#f472b6", "confusion": "#a78bfa", "curiosity": "#0ea5e9",
    "desire": "#d946ef", "disappointment": "#64748b", "disapproval": "#e11d48", "disgust": "#65a30d",
    "embarrassment": "#fb7185", "excitement": "#ea580c", "fear": "#7c3aed", "gratitude": "#14b8a6",
    "grief": "#4338ca", "joy": "#eab308", "love": "#db2777", "nervousness": "#9333ea",
    "neutral": "#94a3b8", "optimism": "#10b981", "pride": "#ca8a04", "realization": "#84cc16",
    "relief": "#2dd4bf", "remorse": "#6366f1", "sadness": "#2563eb", "surprise": "#06b6d4",
}

def build_history_html():
    if not HISTORY_LOG:
        return """
        <div style="font-family:'Inter', sans-serif; text-align:center; padding:48px; color:#64748b; font-style:italic; background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.02);">
            No session entries recorded yet. Enter text and trigger analysis in the sandbox tab to log entries.
        </div>
        """
    
    html = """
    <div style="font-family:'Inter', sans-serif; background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; box-shadow: 0 4px 20px rgba(148, 163, 184, 0.05); overflow:hidden;">
        <table style="width:100%; border-collapse:collapse; text-align:left; font-size:13px; line-height:1.6;">
            <thead>
                <tr style="background:#f1f5f9; border-bottom:1px solid #cbd5e1; color:#475569; font-weight:600; text-transform:uppercase; font-size:11px; letter-spacing:0.5px;">
                    <th style="padding:12px 16px;">Timestamp</th>
                    <th style="padding:12px 16px;">Analyzed Input Query</th>
                    <th style="padding:12px 16px;">Model</th>
                    <th style="padding:12px 16px;">Top Prediction</th>
                    <th style="padding:12px 16px;">Nuanced Proximity</th>
                    <th style="padding:12px 16px;">Entropy</th>
                </tr>
            </thead>
            <tbody style="color:#0f172a;">
    """
    for entry in HISTORY_LOG:
        short_text = entry['text'][:65] + "..." if len(entry['text']) > 65 else entry['text']
        html += f"""
                <tr style="border-bottom:1px solid #cbd5e1; transition: background 0.1s ease;">
                    <td style="padding:12px 16px; font-family:'JetBrains Mono'; font-size:11px; color:#64748b;">{entry['timestamp']}</td>
                    <td style="padding:12px 16px; font-weight:500;" title="{entry['text']}">{short_text}</td>
                    <td style="padding:12px 16px; font-family:'JetBrains Mono'; font-size:12px; color:#2563eb;">{entry['model']}</td>
                    <td style="padding:12px 16px; font-weight:600; color:#0f172a;">{entry['emotion']}</td>
                    <td style="padding:12px 16px; font-weight:600; color:#7c3aed; text-transform:uppercase;">{entry['semantic']}</td>
                    <td style="padding:12px 16px; font-family:'JetBrains Mono'; color:#e11d48;">{entry['entropy']} nats</td>
                </tr>
        """
    html += """
            </tbody>
        </table>
    </div>
    """
    return html

def clear_history():
    global HISTORY_LOG
    HISTORY_LOG = []
    return build_history_html()


# ── Inference Logic ──────────────────────────────────────────────────────────
def process_text(text: str, model_type: str, vis_mode: str = "Donut Distribution Chart"):
    if not text or not text.strip():
        # Empty input state
        active_fig = initial_pie if "Donut" in vis_mode else initial_fig
        return active_fig, (initial_pie, initial_fig), "<div style='color:#64748b; font-style:italic;'>Awaiting execution...</div>", "<div style='color:#64748b; font-style:italic;'>Awaiting engine activation.</div>", build_history_html()

    start_time = time.time()

    # 1. Base Predictions & Metrics
    base_results = engine.predict_base(text, model_type)
    
    # Select plot density
    if "DistilBERT" in model_type:
        top_classes = base_results
    else:
        top_classes = base_results[:8] # Show top 8 for 28-class models to prevent clutter

    labels = [r['label'].capitalize() for r in top_classes]
    scores = [r['score'] for r in top_classes]
    # Same percentage the donut chart shows for its largest slice
    main_share = scores[0] / (sum(scores) or 1.0)

    # Calculate Information Entropy (Uncertainty) in nats
    entropy = -sum([r['score'] * math.log(r['score'] + 1e-9) for r in base_results])

    # 2. XAI Occlusion-based Attribution
    top_label, base_score, attributions = engine.get_xai_attribution(text, model_type)

    # 3. Semantic Proximity Mapping (200+ Emotions Dictionary)
    nuanced_label, sem_score, _ = engine.predict_semantic(text)

    latency_ms = (time.time() - start_time) * 1000

    # ── Donut / Pie Chart (Plotly - Replicating Paper Figure 3) ──────────────
    colors = [EMOTION_COLORS.get(l.lower(), '#6366f1') for l in labels]
    percents = [sc / (sum(scores) or 1.0) * 100 for sc in scores]

    fig_pie = go.Figure(data=[go.Pie(
        labels=labels,
        values=percents,
        hole=0.62,
        sort=False,
        direction='clockwise',
        pull=[0.05] + [0] * (len(labels) - 1),  # lift the main emotion
        texttemplate='%{value:.1f}%',
        textposition='inside',
        insidetextorientation='horizontal',
        marker=dict(colors=colors, line=dict(color='#ffffff', width=4)),
        hovertemplate='<b>%{label}</b><br>%{value:.1f}%<extra></extra>',
    )])
    fig_pie.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#1e293b', family="Inter, Segoe UI, Arial, sans-serif"),
        margin=dict(l=10, r=10, t=20, b=10),
        height=420,
        uniformtext=dict(minsize=11, mode='hide'),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5,
                    font=dict(size=12, family="Inter, Segoe UI, Arial, sans-serif")),
        annotations=[dict(
            text=f"<b>{labels[0]}</b><br>{percents[0]:.1f}%",
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
            font=dict(size=19, color=colors[0], family="Inter, Segoe UI, Arial, sans-serif"),
        )],
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f172a", bordercolor="#cbd5e1"),
    )

    # ── Radar Chart (Plotly) ─────────────────────────────────────────────────
    main_rgb = tuple(int(colors[0][i:i + 2], 16) for i in (1, 3, 5))
    fig = go.Figure(go.Scatterpolar(
        r=percents + [percents[0]],  # Close the polar loop
        theta=labels + [labels[0]],
        fill='toself',
        fillcolor=f'rgba({main_rgb[0]}, {main_rgb[1]}, {main_rgb[2]}, 0.18)',
        mode='lines+markers',
        line=dict(color=colors[0], width=3),
        marker=dict(size=13, color=colors + [colors[0]], line=dict(color='#ffffff', width=2.5)),
        hovertemplate='<b>%{theta}</b><br>%{r:.1f}%<extra></extra>',
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='#f8fafc',
            radialaxis=dict(visible=True, range=[0, max(40, max(percents) * 1.15)], ticksuffix='%',
                            gridcolor='#e2e8f0', tickfont=dict(color='#94a3b8', size=10), showline=False),
            angularaxis=dict(gridcolor='#e2e8f0', linecolor='#cbd5e1', rotation=90, direction='clockwise',
                             tickfont=dict(size=12, color='#0f172a', family="Inter, Segoe UI, Arial, sans-serif")),
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#1e293b', family="Inter, Segoe UI, Arial, sans-serif"),
        margin=dict(l=70, r=70, t=40, b=40),
        height=420,
        showlegend=False,
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f172a", bordercolor="#cbd5e1"),
    )

    # ── XAI HTML Output Builder ──────────────────────────────────────────────
    xai_html = f"""
    <div style="font-family:'Inter', sans-serif; background:#ffffff; padding:20px; border-radius:12px; border:1px solid #cbd5e1; box-shadow: inset 0 1px 2px rgba(0,0,0,0.01); max-width:100%; box-sizing:border-box;">
        <div style="margin-bottom:15px; color:#64748b; font-size:11px; text-transform:uppercase; letter-spacing:1.5px; display:flex; justify-content:space-between; font-family:'JetBrains Mono', monospace; font-weight:600;">
            <span>OCCLUSION ATTRIBUTION INDEX</span>
            <span style="color:#2563eb; font-weight:700;">ACTIVE TARGET: {top_label.upper()}</span>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px 6px; width:100%; max-width:100%; box-sizing:border-box;">
    """
    
    for word, score in attributions:
        if score > 0.05:
            alpha = min(0.6, 0.1 + score * 0.7)
            bg_color = f"rgba(13, 148, 136, {alpha:.2f})"
            border_color = f"rgba(13, 148, 136, {min(0.9, alpha + 0.15):.2f})"
            text_color = "#0f766e"
            xai_html += f'<span style="display:inline-flex; align-items:center; background-color:{bg_color}; color:{text_color}; border: 1px solid {border_color}; padding:4px 8px; border-radius:6px; font-weight:600; font-size:13px; word-break:break-all; box-shadow:0 1px 2px rgba(13,148,136,0.05);" title="Attribution Index: +{score:.4f}">{word}</span>'
        else:
            xai_html += f'<span style="display:inline-flex; align-items:center; background-color:rgba(226, 232, 240, 0.4); color:#475569; border: 1px solid #e2e8f0; padding:4px 8px; border-radius:6px; font-weight:400; font-size:13px; word-break:break-all;">{word}</span>'
            
    xai_html += """
        </div>
        <div style="margin-top:20px; border-top:1px solid #cbd5e1; padding-top:12px; font-size:11px; color:#64748b; display:flex; gap:20px; font-weight:500;">
            <span style="display:inline-flex; align-items:center; gap:6px;"><span style="display:inline-block; width:10px; height:10px; background:rgba(13, 148, 136, 0.3); border:1px solid rgba(13,148,136,0.6); border-radius:3px;"></span>Positive Driver</span>
            <span style="display:inline-flex; align-items:center; gap:6px;"><span style="display:inline-block; width:10px; height:10px; background:rgba(226, 232, 240, 0.4); border:1px solid #e2e8f0; border-radius:3px;"></span>Neutral / Inert</span>
        </div>
    </div>
    """

    # ── Diagnostic Metadata Panel ───────────────────────────────────────────
    diag_html = f"""
    <div style="font-family:'Inter', sans-serif; background:linear-gradient(145deg, #ffffff, #f8fafc); padding:24px; border-radius:12px; border:1px solid #cbd5e1; box-shadow: 0 4px 20px rgba(148, 163, 184, 0.08); height:100%; display:flex; flex-direction:column; justify-content:space-between;">
        <div>
            <div style="color:#64748b; font-size:11px; text-transform:uppercase; letter-spacing:2px; margin-bottom:20px; border-bottom:1px solid #e2e8f0; padding-bottom:8px; display:flex; justify-content:space-between;">
                <span>METADATA & DIAGNOSTICS</span>
                <span style="color:#4f46e5; font-weight:bold;">SYSTEM READY</span>
            </div>
            
            <div style="margin-bottom:22px;">
                <div style="font-size:10px; color:#475569; letter-spacing:1px; margin-bottom:6px; font-weight:600;">MAIN EMOTION</div>
                <div style="font-size:26px; font-weight:800; color:#7c3aed; text-transform:uppercase; letter-spacing:0.5px; text-shadow: 0 0 10px rgba(124, 58, 237, 0.05);">
                    {top_label}
                </div>
                <div style="font-size:12px; color:#64748b; font-family:'JetBrains Mono'; margin-top:2px;">
                    Chart share: <span style="color:#7c3aed; font-weight:600;">{(main_share*100):.1f}%</span>
                </div>
            </div>

            <div style="margin-bottom:22px; display:grid; grid-template-columns: 1fr 1fr; gap:15px;">
                <div>
                    <div style="font-size:10px; color:#475569; letter-spacing:1px; margin-bottom:4px; font-weight:600;">ACTIVE BACKBONE</div>
                    <div style="font-size:14px; font-weight:700; color:#2563eb; font-family:'JetBrains Mono';">
                        {model_type.split()[0]}
                    </div>
                </div>
                <div>
                    <div style="font-size:10px; color:#475569; letter-spacing:1px; margin-bottom:4px; font-weight:600;">LATENCY INDEX</div>
                    <div style="font-size:14px; font-weight:700; color:#059669; font-family:'JetBrains Mono';">
                        {latency_ms:.1f} ms
                    </div>
                </div>
            </div>

            <div style="margin-bottom:22px; display:grid; grid-template-columns: 1fr 1fr; gap:15px;">
                <div>
                    <div style="font-size:10px; color:#475569; letter-spacing:1px; margin-bottom:4px; font-weight:600;">RELATED WORD (SIMILARITY)</div>
                    <div style="font-size:14px; font-weight:700; color:#1e293b; font-family:'JetBrains Mono';">
                        {nuanced_label} <span style="font-size:11px; font-weight:normal; color:#64748b;">({sem_score:.2f})</span>
                    </div>
                </div>
                <div>
                    <div style="font-size:10px; color:#475569; letter-spacing:1px; margin-bottom:4px; font-weight:600;">UNCERTAINTY ENTROPY</div>
                    <div style="font-size:14px; font-weight:700; color:#e11d48; font-family:'JetBrains Mono';">
                        {entropy:.3f} <span style="font-size:10px; font-weight:normal; color:#64748b;">nats</span>
                    </div>
                </div>
            </div>
        </div>
        
        <div style="border-top:1px solid #e2e8f0; padding-top:12px; font-size:10px; color:#64748b; display:flex; justify-content:space-between; font-family:'JetBrains Mono';">
            <span>DEVICE: {engine.device_name}</span>
            <span>SHAPLEY VER: 1.2.0</span>
        </div>
    </div>
    """

    # ── History Record Builder ───────────────────────────────────────────────
    now = datetime.datetime.now().strftime("%H:%M:%S")
    entry = {
        "timestamp": now,
        "text": text,
        "model": model_type.split()[0],
        "emotion": f"{top_label.capitalize()} ({(main_share*100):.1f}%)",
        "semantic": nuanced_label,
        "entropy": f"{entropy:.3f}"
    }
    HISTORY_LOG.insert(0, entry)

    active_fig = fig_pie if "Donut" in vis_mode else fig
    return active_fig, (fig_pie, fig), xai_html, diag_html, build_history_html()

# ── Gradio Theme Custom Styling (Premium Light Theme) ──────────────────────────
CSS = """
body, .gradio-container {
    background-color: #f8fafc !important;
    background-image: radial-gradient(at 0% 0%, rgba(241, 245, 249, 0.8) 0, transparent 50%), 
                      radial-gradient(at 50% 0%, rgba(226, 232, 240, 0.4) 0, transparent 50%),
                      radial-gradient(at 100% 0%, rgba(243, 232, 255, 0.4) 0, transparent 50%) !important;
    color: #1e293b !important;
    font-family: 'Inter', sans-serif !important;
}
.gr-box, .gr-panel, .gr-form {
    background-color: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 6px -1px rgba(148, 163, 184, 0.05), 0 2px 4px -2px rgba(148, 163, 184, 0.05) !important;
}
textarea {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.2s ease !important;
}
textarea:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.1) !important;
}
h1, h2, h3, h4, p {
    color: #0f172a !important;
}
button.primary {
    background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
    border: 1px solid #1d4ed8 !important;
    color: white !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.5px !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15) !important;
}
button.primary:hover {
    background: linear-gradient(135deg, #3b82f6, #2563eb) !important;
    box-shadow: 0 4px 18px rgba(37, 99, 235, 0.25) !important;
    transform: translateY(-1px) !important;
}
footer {
    display: none !important;
}
"""

# Initial empty plot figures
initial_fig = go.Figure()
initial_fig.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    xaxis=dict(visible=False),
    yaxis=dict(visible=False),
    margin=dict(l=10, r=10, t=10, b=10),
    height=400,
    annotations=[dict(text="Awaiting analytical input...", showarrow=False, font=dict(size=14, color='#64748b', family='Inter'))]
)
initial_pie = go.Figure(initial_fig)

with gr.Blocks(title="EmoSphere-XAI | Dual Transformer Emotion Intelligence") as demo:
    gr.HTML("""
    <div style="padding: 24px 0; border-bottom: 1px solid #cbd5e1; margin-bottom: 24px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:15px;">
        <div>
            <h1 style="margin: 0; font-size: 24px; font-weight: 800; color: #0f172a; display: flex; align-items: center; gap: 12px; letter-spacing: -0.5px;">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="18" cy="5" r="3"></circle>
                    <circle cx="6" cy="12" r="3"></circle>
                    <circle cx="18" cy="19" r="3"></circle>
                    <line x1="8.59" y1="13.51" x2="15.42" y2="17.49"></line>
                    <line x1="15.41" y1="6.51" x2="8.59" y2="10.49"></line>
                </svg>
                EmoSphere-XAI <span style="font-size:11px; font-weight:600; background:#f1f5f9; color:#3b82f6; padding:3px 8px; border-radius:6px; border:1px solid #cbd5e1; margin-left:8px; letter-spacing:1px; vertical-align:middle; text-transform:uppercase;">Research Architecture</span>
            </h1>
            <p style="margin: 6px 0 0 0; font-size: 13px; color: #475569; font-weight:400; letter-spacing:0.2px;">
                A Dual Transformer Explainable Intelligence Framework for Sustainable Open-Vocabulary Emotion Reasoning from Text
            </p>
        </div>
        <div style="display:flex; gap:10px;">
            <div style="background:#ffffff; border:1px solid #cbd5e1; border-radius:6px; padding:6px 12px; font-size:11px; font-family:'JetBrains Mono'; color:#334155; display:flex; align-items:center; gap:8px; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                <span style="display:inline-block; width:7px; height:7px; background:#059669; border-radius:50%;"></span>
                ENGINE: OPERATIONAL [CUDA RTX 3050]
            </div>
        </div>
    </div>
    """)

    with gr.Tabs():
        # ── TAB 1: INFERENCE SANDBOX ──────────────────────────────────────────
        with gr.Tab("Inference Sandbox"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.HTML("<h3 style='margin-bottom:10px; font-size:13px; color:#475569; text-transform:uppercase; letter-spacing:1.5px; font-weight:700;'>Analytical Input Text</h3>")
                    input_text = gr.Textbox(
                        lines=5, 
                        placeholder="Enter text for emotion analysis. E.g., 'Looking back at our old childhood home, a wave of bittersweet happiness washed over me, remembering the warm summers.'", 
                        label="",
                        elem_id="input_box"
                    )
                    
                    with gr.Row():
                        with gr.Column(scale=2):
                            gr.HTML("<h3 style='margin-top:5px; margin-bottom:5px; font-size:13px; color:#475569; text-transform:uppercase; letter-spacing:1.5px; font-weight:700;'>Model Backbone Architecture</h3>")
                            model_choice = gr.Radio(
                                choices=["ModernBERT (28 Classes)", "DistilBERT (Custom)", "RoBERTa (28 Classes)"]
                                        + (["DeBERTa (Custom, 8 Classes)"] if engine.classifier_deberta else []),
                                value="ModernBERT (28 Classes)",
                                label="Model",
                                show_label=False,
                                container=False
                            )
                        with gr.Column(scale=1):
                            submit_btn = gr.Button("Execute Deep Analysis", variant="primary")
                            
                    gr.HTML("<h3 style='margin-top:24px; margin-bottom:10px; font-size:13px; color:#475569; text-transform:uppercase; letter-spacing:1.5px; font-weight:700;'>Explainable AI Attribution (Occlusion Map)</h3>")
                    xai_output = gr.HTML(value="<div style='color:#64748b; font-size:13px; font-style:italic;'>Awaiting execution... Enter text and execute analysis to populate.</div>")
                    
                    gr.HTML("<h3 style='margin-top:24px; margin-bottom:10px; font-size:13px; color:#475569; text-transform:uppercase; letter-spacing:1.5px; font-weight:700;'>Benchmark Test Cases</h3>")
                    examples = gr.Examples(
                        examples=[
                            ["I watched my rival fail, and though I know it's wrong, a small part of me felt a twisted sense of satisfaction.", "ModernBERT (28 Classes)"],
                            ["Looking back at our old childhood home, a wave of bittersweet happiness washed over me, remembering the warm summers.", "ModernBERT (28 Classes)"],
                            ["There is a strange, empty quietness in the office after everyone leaves, a feeling that nothing really matters.", "DistilBERT (Custom)"],
                            ["When I finally stepped onto the stage and heard the crowd roar, all my doubts evaporated into a state of pure, electric triumph.", "DistilBERT (Custom)"],
                        ],
                        inputs=[input_text, model_choice]
                    )
                    
                with gr.Column(scale=2):
                    gr.HTML("<h3 style='margin-bottom:10px; font-size:13px; color:#475569; text-transform:uppercase; letter-spacing:1.5px; font-weight:700;'>Real-time Diagnostic Output</h3>")
                    diag_output = gr.HTML(value="""
                    <div style="font-family:'Inter', sans-serif; background:#ffffff; border: 1px solid #cbd5e1; padding:24px; border-radius:12px; height:280px; display:flex; justify-content:center; align-items:center; color:#64748b; font-style:italic; text-align:center; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.02);">
                        Awaiting engine activation.<br>Input text and trigger analysis.
                    </div>
                    """)
                    
                    gr.HTML("<h3 style='margin-top:24px; margin-bottom:10px; font-size:13px; color:#475569; text-transform:uppercase; letter-spacing:1.5px; font-weight:700;'>Analytical Visualizations</h3>")
                    chart_toggle = gr.Radio(
                        choices=["Donut Distribution Chart", "Radar Emotion Profile"],
                        value="Donut Distribution Chart",
                        label="Visualization Mode",
                        show_label=False,
                        container=False
                    )
                    cached_plots_state = gr.State(value=(initial_pie, initial_fig))
                    chart_plot = gr.Plot(value=initial_pie)

        # ── TAB 2: BENCHMARK PERFORMANCE & CONFUSION MATRIX ───────────────────
        with gr.Tab("Benchmark Evaluation Matrix"):
            gr.HTML("""
            <div style="padding:10px 0 20px 0; border-bottom:1px solid #cbd5e1; margin-bottom:20px;">
                <h2 style="color:#0f172a; font-size:18px; font-weight:700; margin:0;">
                    Overall Model Performance & Confusion Matrix
                </h2>
            </div>
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML(report_tabs.performance_html())
                with gr.Column(scale=1):
                    gr.HTML(report_tabs.confusion_html())
            gr.HTML(report_tabs.comparison_html())

        # ── TAB 3: SESSION HISTORY LOGS ────────────────────────────────────────
        with gr.Tab("Session History"):
            gr.HTML("""
            <div style="padding:10px 0 20px 0; border-bottom:1px solid #cbd5e1; margin-bottom:20px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:15px;">
                <div>
                    <h2 style="color:#0f172a; font-size:18px; font-weight:700; margin:0;">Session Analytical Logs</h2>
                    <p style="color:#64748b; font-size:12px; margin:4px 0 0 0;">Chronological record of processed textual queries, model outputs, and uncertainty metrics.</p>
                </div>
            </div>
            """)
            with gr.Row():
                with gr.Column(scale=4):
                    history_display = gr.HTML(value=build_history_html())
                with gr.Column(scale=1):
                    clear_btn = gr.Button("Clear Session History", variant="secondary")

            clear_btn.click(
                fn=clear_history,
                inputs=[],
                outputs=history_display
            )

        # ── TAB 4: ARCHITECTURE & TRAINING LEDGER ──────────────────────────────
        with gr.Tab("System Architecture & Ledger"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML(report_tabs.training_html())
                with gr.Column(scale=1):
                    gr.HTML(report_tabs.specs_html())

    def toggle_visualization(mode, cached):
        if not cached or cached[0] is None:
            return initial_pie if "Donut" in mode else initial_fig
        return cached[0] if "Donut" in mode else cached[1]

    chart_toggle.change(
        fn=toggle_visualization,
        inputs=[chart_toggle, cached_plots_state],
        outputs=chart_plot
    )

    submit_btn.click(
        fn=process_text,
        inputs=[input_text, model_choice, chart_toggle],
        outputs=[chart_plot, cached_plots_state, xai_output, diag_output, history_display]
    )

    gr.HTML("""
    <div style="margin-top: 40px; text-align: center; border-top: 1px solid #cbd5e1; padding-top: 20px; font-size: 11px; color: #64748b; font-family:'JetBrains Mono';">
        EmoSphere-XAI — Sustainable Dual Transformer Explainable NLP Architecture
    </div>
    """)

if __name__ == "__main__":
    os.environ['NO_PROXY'] = 'localhost,127.0.0.1,::1'
    share_flag = "--share" in sys.argv or os.environ.get("GRADIO_SHARE", "true").lower() in ("1", "true")
    print(f"[*] Launching EmoSphere-XAI Web Dashboard (Public Share: {share_flag})...")
    try:
        _, local_url, share_url = demo.launch(
            server_name="0.0.0.0", 
            server_port=7860, 
            share=share_flag, 
            prevent_thread_lock=True, 
            show_error=True, 
            css=CSS,
            js="() => document.body.classList.remove('dark')"
        )
    except Exception as e:
        print(f"[!] Port 7860 occupied ({e}). Falling back to port 7861...", flush=True)
        _, local_url, share_url = demo.launch(
            server_name="0.0.0.0", 
            server_port=7861, 
            share=share_flag, 
            prevent_thread_lock=True, 
            show_error=True, 
            css=CSS,
            js="() => document.body.classList.remove('dark')"
        )
    
    print(f"[+] Local URL: {local_url}", flush=True)
    print(f"[+] Public Live URL: {share_url}", flush=True)
    try:
        with open("live_link.txt", "w", encoding="utf-8") as f:
            f.write(f"Local URL: {local_url}\nPublic Live URL: {share_url}\n")
    except Exception:
        pass

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("[*] Dashboard stopped.")
