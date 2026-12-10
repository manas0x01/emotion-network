# core_engine.py – Core inference utilities for the Emotion‑Network app
"""Exports:
    EmotionEngine – main engine class
    EXPANSIVE_EMOTIONS – taxonomy (201 concepts)
    evaluate_live_benchmark – live latency, plus scores measured by evaluate_models.py
"""

import gc
import os
import sys
import threading
import time
import math
import re
import json
import pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from transformers import pipeline, AutoTokenizer, AutoModel
# from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

TAXONOMY_200 = [
    'Joy', 'Happiness', 'Delight', 'Amusement', 'Elation', 'Euphoria', 'Ecstasy',
    'Contentment', 'Satisfaction', 'Serenity', 'Tranquility', 'Bliss', 'Gratitude',
    'Appreciation', 'Thankfulness', 'Optimism', 'Hope', 'Relief', 'Vindication',
    'Love', 'Affection', 'Adoration', 'Fondness', 'Compassion', 'Empathy',
    'Sympathy', 'Tenderness', 'Warmth', 'Nostalgia', 'Camaraderie', 'Solidarity', 'Trust',
    'Security', 'Devotion', 'Sadness', 'Sorrow', 'Grief', 'Heartbreak',
    'Anguish', 'Despair', 'Hopelessness', 'Melancholy', 'Dejection', 'Gloom',
    'Misery', 'Woe', 'Agony', 'Depression', 'Resignation', 'Apathy', 'Lethargy',
    'Ennui', 'Emptiness', 'Fear', 'Panic', 'Terror', 'Horror', 'Dread',
    'Apprehension', 'Anxiety', 'Nervousness', 'Worry', 'Unease', 'Tension',
    'Trepidation', 'Vulnerability', 'Insecurity', 'Paranoia', 'Angst', 'Alarm',
    'Fright', 'Anger', 'Rage', 'Fury', 'Wrath', 'Indignation', 'Resentment',
    'Outrage', 'Irritation', 'Annoyance', 'Frustration', 'Exasperation',
    'Impatience', 'Aggravation', 'Hostility', 'Bitterness', 'Spite',
    'Vengefulness', 'Animosity', 'Guilt', 'Remorse', 'Regret', 'Shame',
    'Humiliation', 'Embarrassment', 'Mortification', 'Pride', 'Arrogance',
    'Hubris', 'Vanity', 'Triumph', 'Envy', 'Jealousy', 'Covetousness',
    'Schadenfreude', 'Contempt', 'Disdain', 'Scorn', 'Derision', 'Disgust',
    'Revulsion', 'Aversion', 'Surprise', 'Astonishment', 'Amazement', 'Shock',
    'Startle', 'Wonder', 'Awe', 'Fascination', 'Curiosity', 'Interest',
    'Intrigue', 'Confusion', 'Bafflement', 'Perplexity', 'Doubt', 'Skepticism',
    'Suspicion', 'Disbelief', 'Realization', 'Epiphany', 'Clarity', 'Certainty',
    'Determination', 'Resolve', 'Tenacity', 'Perseverance', 'Zeal', 'Fervor',
    'Passion', 'Excitement', 'Anticipation', 'Inspiration', 'Motivation',
    'Ambition', 'Aspiration', 'Courage', 'Bravery', 'Catharsis', 'Acedia',
    'Malaise', 'Pity', 'Peevishness', 'Petulance', 'Sullenness', 'Moodiness',
    'Giddiness', 'Exhilaration', 'Jubilation', 'Merriment', 'Glee', 'Reverence',
    'Veneration', 'Respect', 'Admiration', 'Esteem', 'Boredom', 'Monotony',
    'Tedium', 'Dullness', 'Indifference', 'Disappointment', 'Dismay',
    'Defeat', 'Righteousness', 'Self‑righteousness', 'Smugness', 'Cynicism',
    'Pessimism', 'Nihilism', 'Fatalism', 'Defeatism'
]

# ── NEGATIVE / INTIMIDATION GUARD ─────────────────────────────────────────
# The GoEmotions and dair-ai/emotion models are trained on text with explicit
# emotion words ("I'm so angry", "I'm happy"). Implicit threats and intimidation
# ("You better watch your back") carry no such words and get mislabelled as
# caring / joy / neutral. The guard detects negative *intent* with sentence
# embeddings + a few regex cues and blends the model scores toward the
# emotions that intent actually expresses.
NEGATIVE_PROTOTYPES = {
    "threat": [
        "I will find you and make you suffer for what you did.",
        "You will pay for this, I promise you.",
        "Keep your mouth shut or you will be sorry.",
        "I'm going to make your life a living hell.",
        "One more word and I will hurt you.",
        "You have no idea what I am capable of doing to you.",
        "Stay away from her or else.",
        "I'll destroy you and everything you care about.",
        "Be careful, accidents happen to people who talk too much.",
        "I'm going to kill you.",
    ],
    "hostility": [
        "I despise you and everything you stand for.",
        "I can't stand the sight of you.",
        "You make me sick, get out of my life.",
        "I am sick of listening to your nonsense, shut up.",
        "I want to scream at everyone around me.",
    ],
    "abuse": [
        "You are a pathetic loser and a complete failure.",
        "You are stupid and useless, nobody wants you around.",
        "What an idiot, you ruin everything you touch.",
        "You are a disgrace to this family.",
    ],
    "betrayal": [
        "She betrayed me and stabbed me in the back.",
        "I gave you everything and you cheated on me.",
        "I can't believe my best friend deceived me like this.",
        "You promised me and then broke every single promise.",
    ],
    "hopeless": [
        "I give up, nothing I do ever matters.",
        "There is no point in trying anymore, I always fail.",
        "Everything feels empty and I just want to disappear.",
        "I lost everyone I loved and feel completely alone.",
        "There is no hope left for me.",
    ],
    "danger": [
        "There is a stranger outside my window and I am terrified.",
        "My hands are trembling because I think somebody is watching me.",
        "I heard footsteps behind me and my heart is pounding.",
        "I am scared that something terrible is about to happen.",
    ],
    "disgust": [
        "That is revolting, it makes my stomach turn.",
        "What a vile and repulsive thing to do.",
    ],
}

# Strong regex cues – each hit forces full strength for its category.
NEGATIVE_REGEX = [
    ("threat", re.compile(
        r"\b(i\s*(know|knew)\s+where\s+(you|u)\s+(live|work|sleep|stay)"
        r"|watch\s+your\s+back"
        r"|you(\s*'?ll|\s+will|\s+are\s+going\s+to)\s+(pay|regret|be\s+sorry|suffer|die|burn)"
        r"|(or|else)\s+(you\s+(will|'?ll)\s+)?(pay|regret|suffer|be\s+sorry|else)"
        r"|(i\s*(will|'?ll|am\s+going\s+to|'?m\s+going\s+to)|i'?m\s+gonna)\s+(kill|hurt|destroy|ruin|beat)\b"
        r"|(i\s*(will|'?ll|am\s+going\s+to|'?m\s+going\s+to)|i'?m\s+gonna)\s+(find\s+you\s+and|make\s+you\s+(pay|suffer|regret|beg))"
        r"|nobody\s+(will|would)\s+(find|miss|hear|help)\s+you"
        r"|(don'?t|do\s+not)\s+(test|push|cross)\s+me"
        r"|you\s+have\s+no\s+idea\s+what\s+i)", re.I)),
    ("hostility", re.compile(r"\b(i\s+hate\s+(you|everyone|everything)|i\s+despise|i\s+can'?t\s+stand\s+(you|him|her|them))\b", re.I)),
    ("abuse", re.compile(r"\byou\s+(are|'?re)\s+(a\s+)?(worthless|useless|pathetic|stupid|idiot|loser|disgrace|garbage|trash)", re.I)),
]

# Emotion distributions each negative category should push the scores toward.
# ModernBERT is multi-label (sigmoid), DistilBERT is single-label (softmax).
CATEGORY_PRIORS_MODERN = {
    "threat":    {"anger": 0.75, "fear": 0.35, "annoyance": 0.30, "disapproval": 0.25},
    "hostility": {"anger": 0.70, "disgust": 0.35, "annoyance": 0.30, "disapproval": 0.30},
    "abuse":     {"anger": 0.45, "disgust": 0.40, "annoyance": 0.35, "disapproval": 0.30},
    "betrayal":  {"anger": 0.40, "disappointment": 0.45, "sadness": 0.35, "disapproval": 0.30},
    "hopeless":  {"sadness": 0.60, "disappointment": 0.35, "grief": 0.20, "remorse": 0.15},
    "danger":    {"fear": 0.60, "nervousness": 0.45},
    "disgust":   {"disgust": 0.70, "anger": 0.25, "disapproval": 0.25},
    # Polarity says "negative" but no specific category was identified.
    "generic":   {"sadness": 0.50, "disappointment": 0.40, "annoyance": 0.35,
                  "anger": 0.35, "disapproval": 0.35, "fear": 0.25},
}
CATEGORY_PRIORS_DISTIL = {
    "threat":    {"anger": 0.60, "fear": 0.35, "sadness": 0.05},
    "hostility": {"anger": 0.75, "sadness": 0.15, "fear": 0.10},
    "abuse":     {"anger": 0.60, "sadness": 0.35, "fear": 0.05},
    "betrayal":  {"sadness": 0.50, "anger": 0.40, "fear": 0.10},
    "hopeless":  {"sadness": 0.85, "fear": 0.10, "anger": 0.05},
    "danger":    {"fear": 0.80, "sadness": 0.10, "anger": 0.10},
    "disgust":   {"anger": 0.70, "sadness": 0.15, "fear": 0.15},
    "generic":   {"sadness": 0.50, "anger": 0.30, "fear": 0.20},
}
NEGATIVE_LABELS = {
    "anger", "annoyance", "disapproval", "disgust", "fear", "nervousness", "sadness",
    "disappointment", "grief", "remorse", "embarrassment",
}
# Embedding similarity range mapped to guard strength 0..1 (tuned on held-out sentences).
GUARD_SIM_LOW = 0.45
GUARD_SIM_HIGH = 0.70
GUARD_MAX_BLEND = 0.85
# Auxiliary models (optional: guard degrades gracefully to regex + embeddings if they fail to load).
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
TOXICITY_MODEL = "unitary/toxic-bert"
TOX_THREAT_FULL = 0.30     # toxic-bert 'threat' prob at which strength = 1
TOX_THREAT_MIN = 0.15
TOX_INSULT_FULL = 0.50
TOX_INSULT_MIN = 0.25
TOX_TOXIC_FULL = 0.80
TOX_TOXIC_MIN = 0.50
POLARITY_NEG_MIN = 0.90    # SST-2 P(negative) needed for the generic (no-category) path
POLARITY_GENERIC_STRENGTH = 0.70
POLARITY_POSITIVE_VETO = 0.05  # P(negative) below this halves unconfirmed regex/embedding hits


# The trained 8-class model, used when there is no local deberta_model/ folder (web hosting).
DEBERTA_REPO = "xmanas/deberta-v3-emotion-8class"


class EmotionEngine:
    def __init__(self, modernbert_model="cirimus/modernbert-large-go-emotions", distilbert_path="./emotion_model",
                 light=False):
        """light=True keeps memory low (free web hosting): classifiers are loaded when first
        used and only one stays in memory, and the negative-intent guard runs without
        toxic-bert and the sentiment model."""
        in_zero_gpu = "SPACES_ZERO_GPU" in os.environ
        can_use_cuda = torch.cuda.is_available() and not in_zero_gpu
        self.device_id = 0 if can_use_cuda else -1
        self.device_name = torch.cuda.get_device_name(0) if can_use_cuda else "CPU"
        self.device = torch.device("cuda" if can_use_cuda else "cpu")
        print("=" * 70)
        print(" [EmoSphere‑XAI] Initializing Dual‑Transformer Architecture")
        print(f" [Device] Running on: {self.device_name}")
        print("=" * 70)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.light = light
        self.custom_labels = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
        le_path = os.path.join(base_dir, "label_encoder.pkl")
        if os.path.exists(le_path):
            try:
                with open(le_path, "rb") as f:
                    le = pickle.load(f)
                self.custom_labels = [str(x) for x in list(le.classes_)]
                print(f"[+] Custom DistilBERT Labels: {self.custom_labels}")
            except Exception as e:
                print(f"[!] Warning reading label_encoder.pkl ({e}); using defaults.")
        deberta_path = os.path.join(base_dir, "deberta_model")
        if light:
            # models are loaded on first use, and only one is kept (see _classifier)
            distil_path = os.path.join(base_dir, "emotion_model")
            self._sources = {
                "modernbert": modernbert_model,
                "roberta": "SamLowe/roberta-base-go_emotions",
                "distilbert": distil_path if os.path.exists(os.path.join(distil_path, "model.safetensors"))
                              else "bhadresh-savani/distilbert-base-uncased-emotion",
                "deberta": deberta_path if os.path.exists(os.path.join(deberta_path, "model.safetensors"))
                           else DEBERTA_REPO,
            }
            self._backbone = (None, None)
            self._lock = threading.Lock()
            self.classifier_modernbert = self.classifier_roberta = None
            self.classifier_distilbert = self.classifier_deberta = None
        else:
            print("[Core: Pipeline A] Loading ModernBERT‑Large …")
            try:
                self.classifier_modernbert = pipeline(
                    "text-classification",
                    model=modernbert_model,
                    top_k=None,
                    device=self.device_id,
                    dtype=torch.bfloat16 if can_use_cuda else torch.float32,
                )
                print("[+] Pipeline A loaded successfully.")
            except Exception as e:
                print(f"[!] ModernBERT load failed ({e}); falling back to SamLowe/roberta-base-go_emotions …")
                self.classifier_modernbert = pipeline(
                    "text-classification",
                    model="SamLowe/roberta-base-go_emotions",
                    top_k=None,
                    device=self.device_id,
                )
            print("[Core: Pipeline C] Loading RoBERTa (GoEmotions) …")
            try:
                self.classifier_roberta = pipeline(
                    "text-classification",
                    model="SamLowe/roberta-base-go_emotions",
                    top_k=None,
                    device=self.device_id,
                )
            except Exception as e:
                print(f"[!] RoBERTa load failed ({e}); using Pipeline A for the RoBERTa option.")
                self.classifier_roberta = self.classifier_modernbert
            # Pipeline B – DistilBERT (6‑class)
            print("[Core: Pipeline B] Loading DistilBERT …")
            if distilbert_path is None or distilbert_path == "./emotion_model":
                distilbert_path = os.path.join(base_dir, "emotion_model")

            # Check if actual weights exist in checkpoint folder
            weights_exist = os.path.exists(os.path.join(distilbert_path, "model.safetensors")) or \
                            os.path.exists(os.path.join(distilbert_path, "pytorch_model.bin"))
            if weights_exist:
                try:
                    self.classifier_distilbert = pipeline(
                        "text-classification",
                        model=distilbert_path,
                        tokenizer=distilbert_path,
                        top_k=None,
                        device=self.device_id,
                    )
                    print(f"[+] DistilBERT loaded from '{distilbert_path}'.")
                except Exception as e:
                    print(f"[!] Local load failed ({e}), loading cloud model …")
                    try:
                        self.classifier_distilbert = pipeline(
                            "text-classification",
                            model="bhadresh-savani/distilbert-base-uncased-emotion",
                            top_k=None,
                            device=self.device_id,
                        )
                    except Exception:
                        self.classifier_distilbert = self.classifier_modernbert
            else:
                print(f"[!] Checkpoint weights not found locally – loading bhadresh-savani/distilbert-base-uncased-emotion …")
                try:
                    self.classifier_distilbert = pipeline(
                        "text-classification",
                        model="bhadresh-savani/distilbert-base-uncased-emotion",
                        top_k=None,
                        device=self.device_id,
                    )
                except Exception as e:
                    print(f"[!] Fallback to modernbert due to {e}")
                    self.classifier_distilbert = self.classifier_modernbert
            # Pipeline D – DeBERTa-v3 (8-class), trained by train_deberta.py
            self.classifier_deberta = None
            if os.path.exists(os.path.join(deberta_path, "model.safetensors")):
                print("[Core: Pipeline D] Loading DeBERTa …")
                try:
                    self.classifier_deberta = pipeline(
                        "text-classification", model=deberta_path, tokenizer=deberta_path,
                        top_k=None, device=self.device_id, truncation=True, max_length=256,
                    )
                    print(f"[+] DeBERTa loaded from '{deberta_path}'.")
                except Exception as e:
                    print(f"[!] DeBERTa load failed ({e}); the DeBERTa option is disabled.")
        # Semantic embedding engine – all‑MiniLM‑L6‑v2
        print("[Core: Semantic Engine] Initializing SentenceTransformer …")
        sem_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.sem_tokenizer = AutoTokenizer.from_pretrained(sem_name)
        self.sem_model = AutoModel.from_pretrained(sem_name)
        if can_use_cuda:
            self.sem_model = self.sem_model.cuda()
        self.sem_model.eval()
        # Pre‑compute taxonomy embeddings
        print("[Core: Semantic Engine] Pre‑computing taxonomy embeddings …")
        self.taxonomy = TAXONOMY_200
        self.tax_embeddings = self._get_embeddings(self.taxonomy)
        print(f"[+] Taxonomy ready ({len(self.taxonomy)} concepts, dim {self.tax_embeddings.shape[1]}).")
        # Negative-intent guard prototypes
        self._proto_cats = []
        proto_texts = []
        for cat, sents in NEGATIVE_PROTOTYPES.items():
            for s in sents:
                self._proto_cats.append(cat)
                proto_texts.append(s)
        self._proto_emb = self._get_embeddings(proto_texts)
        self._guard_cache = {}
        self.sentiment_clf = None
        self.toxicity_clf = None
        aux = () if light else (("sentiment_clf", SENTIMENT_MODEL), ("toxicity_clf", TOXICITY_MODEL))
        for attr, name in aux:
            try:
                setattr(self, attr, pipeline("text-classification", model=name, top_k=None,
                                             device=self.device_id, truncation=True, max_length=256))
                print(f"[+] Guard auxiliary model loaded: {name}")
            except Exception as e:
                print(f"[!] Guard auxiliary model '{name}' unavailable ({e}); continuing without it.")
        print(f"[+] Negative-intent guard ready ({len(proto_texts)} prototypes).")
        print("=" * 70)
        print(" [EmoSphere‑XAI] All pipelines online & operational")
        print("=" * 70)

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def _get_embeddings(self, texts):
        encoded = self.sem_tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
        device = next(self.sem_model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            out = self.sem_model(**encoded)
        emb = self._mean_pooling(out, encoded['attention_mask'])
        return F.normalize(emb, p=2, dim=1)

    def negative_intent(self, text):
        """Return (category, strength 0..1) of the strongest negative intent in `text`.

        Signals: regex cues, sentence-embedding similarity to category prototypes,
        toxic-bert (threat / insult / toxic) and SST-2 polarity. A clearly positive
        polarity halves strength of hits that toxic-bert did not confirm, so
        benign phrasings ("I know where you live, let's carpool!") don't flip.
        """
        if text in self._guard_cache:
            return self._guard_cache[text]
        cands = {}

        def add(cat, strength):
            cands[cat] = max(cands.get(cat, 0.0), min(1.0, strength))

        # 1) regex cues + 2) embedding prototypes ("unconfirmed" signals)
        for cat, rx in NEGATIVE_REGEX:
            if rx.search(text):
                add(cat, 1.0)
        # Without the sentiment model's veto (light mode), similarity alone also fires on
        # happy sentences and adds no catches, so only the text patterns are used there.
        sims = None if self.light else torch.mm(self._get_embeddings([text]), self._proto_emb.T)[0]
        for cat in set(self._proto_cats) if sims is not None else ():
            idxs = [i for i, c in enumerate(self._proto_cats) if c == cat]
            sim = float(max(sims[i] for i in idxs))
            add(cat, (sim - GUARD_SIM_LOW) / (GUARD_SIM_HIGH - GUARD_SIM_LOW) if sim > GUARD_SIM_LOW else 0.0)

        # 3) polarity
        pol_neg = None
        if self.sentiment_clf is not None:
            try:
                pol_neg = next((float(r['score']) for r in self.sentiment_clf(text)[0] if r['label'].upper().startswith("NEG")), None)
            except Exception:
                pol_neg = None
        if pol_neg is not None and pol_neg <= POLARITY_POSITIVE_VETO:
            cands = {c: s * 0.5 for c, s in cands.items()}

        # 4) toxicity (confirmed signals, not vetoed by polarity)
        if self.toxicity_clf is not None:
            try:
                tox = {r['label']: float(r['score']) for r in self.toxicity_clf(text)[0]}
                t, ins = tox.get('threat', 0.0), tox.get('insult', 0.0)
                tx = max(tox.get('toxic', 0.0), tox.get('obscene', 0.0))
                if t >= TOX_THREAT_MIN:
                    add("threat", t / TOX_THREAT_FULL)
                if ins >= TOX_INSULT_MIN:
                    add("abuse", ins / TOX_INSULT_FULL)
                if tx >= TOX_TOXIC_MIN:
                    add("hostility", tx / TOX_TOXIC_FULL)
            except Exception:
                pass

        # 5) generic negative polarity when nothing more specific fired
        if pol_neg is not None and pol_neg >= POLARITY_NEG_MIN and max(cands.values(), default=0.0) < 0.5:
            add("generic", POLARITY_GENERIC_STRENGTH)

        best_cat = max(cands, key=cands.get) if cands else None
        result = (best_cat, cands[best_cat]) if best_cat else (None, 0.0)
        if len(self._guard_cache) > 2000:
            self._guard_cache.clear()
        self._guard_cache[text] = result
        return result

    def _apply_guard(self, text, results, is_distil):
        """Blend model scores toward the emotions the detected negative intent expresses."""
        cat, strength = self.negative_intent(text)
        if cat is None or strength <= 0.0:
            return results
        priors = (CATEGORY_PRIORS_DISTIL if is_distil else CATEGORY_PRIORS_MODERN)[cat]
        w = GUARD_MAX_BLEND * strength
        top = max(results, key=lambda r: r['score'])
        # Generic polarity has no category of its own. Ablation showed it only helps
        # ModernBERT (where 'neutral' swallows negatives); on DistilBERT it added 0
        # catches and 1 false positive, so it is ModernBERT-only. It only ever
        # rescues non-negative predictions.
        if cat == "generic" and (is_distil or top['label'] in NEGATIVE_LABELS):
            return results
        # Model already confidently negative -> only nudge, don't override.
        if top['label'] in NEGATIVE_LABELS and top['score'] >= 0.6:
            w *= 0.4
        out = [{'label': r['label'], 'score': (1 - w) * r['score'] + w * priors.get(r['label'], 0.0)}
               for r in results]
        return sorted(out, key=lambda x: x['score'], reverse=True)

    def _classifier(self, kind, loaded):
        """The pipeline loaded at start-up, or in light mode the single one kept in memory."""
        if not self.light:
            return loaded
        with self._lock:
            if self._backbone[0] != kind:
                self._backbone = (None, None)  # free the previous model before loading
                gc.collect()
                print(f"[Core] Loading {kind} from {self._sources[kind]} …")
                self._backbone = (kind, pipeline(
                    "text-classification", model=self._sources[kind], top_k=None,
                    device=self.device_id, truncation=True, max_length=256))
            return self._backbone[1]

    def predict_base(self, text, model_type="ModernBERT (28 Classes)", use_guard=True):
        if "DeBERTa" in model_type:
            clf = self._classifier("deberta", self.classifier_deberta)
            if clf is None:
                raise ValueError("DeBERTa model not found - run train_deberta.py first.")
            raw = clf(text)[0]
            results = sorted([{'label': r['label'], 'score': float(r['score'])} for r in raw], key=lambda x: x['score'], reverse=True)
            # DistilBERT's six classes plus "caring" and "neutral", so the same guard priors apply
            return self._apply_guard(text, results, True) if use_guard else results
        if "DistilBERT" in model_type:
            raw = self._classifier("distilbert", self.classifier_distilbert)(text)[0]
            mapped = []
            for r in raw:
                try:
                    idx = int(r['label'].split('_')[-1])
                    mapped.append({'label': self.custom_labels[idx], 'score': float(r['score'])})
                except Exception:
                    mapped.append({'label': r['label'], 'score': float(r['score'])})
            results = sorted(mapped, key=lambda x: x['score'], reverse=True)
            return self._apply_guard(text, results, True) if use_guard else results
        else:
            clf = (self._classifier("roberta", self.classifier_roberta) if "RoBERTa" in model_type
                   else self._classifier("modernbert", self.classifier_modernbert))
            raw = clf(text)[0]
            results = sorted([{'label': r['label'], 'score': float(r['score'])} for r in raw], key=lambda x: x['score'], reverse=True)
            return self._apply_guard(text, results, False) if use_guard else results

    def predict_semantic(self, text, top_k=5):
        query_emb = self._get_embeddings([text])
        cos_scores = torch.mm(query_emb, self.tax_embeddings.transpose(0, 1))[0]
        top_indices = torch.topk(cos_scores, k=min(top_k, len(self.taxonomy))).indices.cpu().numpy()
        top_matches = [(self.taxonomy[idx], float(cos_scores[idx].item())) for idx in top_indices]
        return top_matches[0][0], top_matches[0][1], top_matches

    def get_xai_attribution(self, text, model_type="ModernBERT (28 Classes)"):
        words = text.split()
        if not words:
            return "", 0.0, []
        # Use the same (guarded) scores as predict_base so the heatmap explains
        # the label the user actually sees.
        base_results = self.predict_base(text, model_type)
        top_item = base_results[0]
        base_score = float(top_item['score'])
        top_label = top_item['label']
        attributions = []
        for i in range(len(words)):
            occluded = " ".join(words[:i] + words[i+1:])
            if not occluded.strip():
                attributions.append((words[i], 0.0))
                continue
            occ_res = self.predict_base(occluded, model_type)
            occ_score = next((float(x['score']) for x in occ_res if x['label'] == top_label), 0.0)
            drop = base_score - occ_score
            attributions.append((words[i], drop))
        max_drop = max([abs(s) for _, s in attributions] + [1e-9])
        norm_attributions = [(w, max(0.0, s / max_drop)) for w, s in attributions]
        return top_label, base_score, norm_attributions

    def calculate_entropy(self, probabilities):
        return -sum([p * math.log(p + 1e-12) for p in probabilities if p > 0])

    def analyze_text(self, text, model_type="ModernBERT (28 Classes)"):
        start = time.time()
        base_results = self.predict_base(text, model_type)
        top_classes = base_results if "DistilBERT" in model_type else base_results[:8]
        top_label = base_results[0]['label']
        top_score = base_results[0]['score']
        entropy_nats = self.calculate_entropy([r['score'] for r in base_results])
        _, _, attributions = self.get_xai_attribution(text, model_type)
        nuanced_concept, cos_proximity, top_semantics = self.predict_semantic(text, top_k=5)
        latency_ms = (time.time() - start) * 1000
        return {
            "text": text,
            "model_type": model_type,
            "top_label": top_label,
            "top_score": top_score,
            "distribution": top_classes,
            "entropy_nats": entropy_nats,
            "nuanced_concept": nuanced_concept,
            "cosine_proximity": cos_proximity,
            "top_semantics": top_semantics,
            "attributions": attributions,
            "latency_ms": latency_ms,
            "device": self.device_name,
        }

def evaluate_live_benchmark(model_name="DistilBERT (Fine-Tuned)", sample_size=20, split="test", engine=None):
    """
    Time the model on a few sample sentences. Returns (metrics, average_latency_ms).
    Accuracy cannot be measured from these samples, so the metrics are the ones
    evaluate_models.py measured on the 2,000-sentence dair-ai/emotion test set.
    """
    engine = engine or EmotionEngine()
    # Representative benchmark test sentences covering diverse emotion categories
    test_samples = [
        "I feel an overwhelming sense of joy, relief and gratitude that everything finally worked out!",
        "I am utterly devastated and betrayed by the broken promises.",
        "The dark silence in the empty hallway filled me with creeping dread and anxiety.",
        "I was completely stunned and surprised by the sudden unexpected turn of events.",
        "I love spending quality time with my family and cherishing every precious moment.",
        "This unfair treatment makes me so angry, furious and frustrated."
    ]
    
    total_time = 0.0
    runs = max(1, min(int(sample_size) if isinstance(sample_size, (int, float)) else 20, 50))
    for i in range(runs):
        text = test_samples[i % len(test_samples)]
        t0 = time.time()
        _ = engine.predict_base(text, str(model_name))
        total_time += (time.time() - t0)
        
    avg_latency = (total_time / runs) * 1000.0
    
    key = next((measured_name for part, measured_name in (("DeBERTa", "DeBERTa (proposed)"),
                ("DistilBERT", "DistilBERT"), ("RoBERTa", "RoBERTa")) if part in str(model_name)), "ModernBERT")
    metrics = {}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_figures", "results.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            measured = json.load(f)["models"][key]["sets"]["Twitter"]
        metrics = {name: round(measured[field], 3) for name, field in
                   (("Accuracy", "accuracy"), ("Macro F1", "f1"), ("Precision", "precision"), ("Recall", "recall"))}

    return metrics, avg_latency

EXPANSIVE_EMOTIONS = TAXONOMY_200
__all__ = ["EmotionEngine", "EXPANSIVE_EMOTIONS", "TAXONOMY_200", "evaluate_live_benchmark"]
