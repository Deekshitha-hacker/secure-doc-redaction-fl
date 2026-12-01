"""
Phase 10: contextual ML detector for items regex cannot find
(person names and addresses).

A linear token classifier over hashed context features. The model is just
a weight matrix of fixed size, so Phase 11 can average it with FedAvg.

TRAINING DATA IS SYNTHETIC. Scores on it say little about real documents.
"""
import random
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from detection.regex_detector import Detection

LABELS = ["O", "PERSON", "ADDRESS"]
N_FEATURES = 2 ** 14
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "context.npz"
TOKEN = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

FIRST = ("Aarav Priya Rahul Sneha Vikram Ananya Karthik Divya Arjun Meera Rohan Kavya "
         "Suresh Lakshmi Imran Fatima John Mary David Harpreet Nisha Manoj Pooja Sanjay").split()
LAST = ("Sharma Iyer Reddy Nair Patel Gupta Khan Singh Das Menon Rao Joshi Kumar "
        "Pillai Banerjee Mehta Fernandes Thomas Verma Naidu").split()
STREETS = ["MG Road", "Anna Salai", "Park Street", "Gandhi Nagar", "Lake View Road",
           "Station Road", "Temple Street", "Nehru Colony", "Church Lane", "Ring Road"]
CITIES = ["Chennai", "Mumbai", "Pune", "Hyderabad", "Kolkata", "Bengaluru", "Delhi",
          "Kochi", "Jaipur", "Madurai"]
NAME_T = ["Name : {n}", "Patient Name : {n}", "Employee : {n}", "Dear {n} ,",
          "Mr. {n}", "Mrs. {n}", "Dr. {n}", "Signed by {n}", "S/O {n}",
          "This certifies that {n} has completed the course .",
          "The applicant {n} submitted the form .", "Contact person : {n}"]
ADDR_T = ["Address : {a}", "Residential Address : {a}", "Resides at {a}",
          "Ship to : {a}", "He lives at {a} .", "Permanent address {a}"]
PLAIN = ["Invoice Number : 4821", "Total Amount Due : Rs 5000", "Terms and Conditions",
         "Thank you for your business .", "Please find the report attached .",
         "Date of Issue", "The meeting is scheduled on Monday .", "Department of Computer Science",
         "Annual Performance Summary", "Payment must be made within 30 days .",
         "Account Statement for the Month", "Subject : Leave Request", "Email :", "Phone :",
         "State Bank of India", "Project Title : Document Privacy System"]


def tokenize(text: str) -> list:
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]


def _shape(w: str) -> str:
    return re.sub(r"\d", "d", re.sub(r"[a-z]", "x", re.sub(r"[A-Z]", "X", w)))


def features(tokens: list, i: int) -> list:
    f = ["bias"]
    for off in (-3, -2, -1, 0, 1, 2):
        j = i + off
        w = tokens[j] if 0 <= j < len(tokens) else "<pad>"
        f.append(f"w{off}={w.lower()}")
        if off in (-1, 0, 1):
            f.append(f"s{off}={_shape(w)}")
    f.append("line_first=" + tokens[0].lower())
    f.append("line_second=" + (tokens[1].lower() if len(tokens) > 1 else ""))
    return f


def synthetic_lines(n: int, seed: int) -> list:
    """Return [(tokens, labels), ...]."""
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        kind = rng.random()
        if kind < 0.35:
            name = rng.choice(FIRST) + (" " + rng.choice(LAST) if rng.random() < 0.85 else "")
            template, key, value, label = rng.choice(NAME_T), "{n}", name, "PERSON"
        elif kind < 0.65:
            value = (f"{rng.randint(1, 250)} {rng.choice(STREETS)} , "
                     f"{rng.choice(CITIES)} {rng.randint(110001, 699999)}")
            template, key, label = rng.choice(ADDR_T), "{a}", "ADDRESS"
        else:
            toks = [t for t, _, _ in tokenize(rng.choice(PLAIN))]
            data.append((toks, ["O"] * len(toks)))
            continue
        before, after = template.split(key)
        toks, labels = [], []
        for part, lab in ((before, "O"), (value, label), (after, "O")):
            words = [t for t, _, _ in tokenize(part)]
            toks += words
            labels += [lab] * len(words)
        data.append((toks, labels))
    return data


def vectorize(data: list):
    hasher = FeatureHasher(n_features=N_FEATURES, input_type="string")
    X = hasher.transform(features(t, i) for t, _ in data for i in range(len(t)))
    y = np.array([lab for _, labels in data for lab in labels])
    return X, y


class ContextModel:
    def __init__(self, coef, intercept, classes):
        self.coef, self.intercept, self.classes = coef, intercept, list(classes)

    @classmethod
    def train(cls, data, seed: int = 0):
        X, y = vectorize(data)
        clf = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=seed)
        clf.fit(X, y)
        return cls(clf.coef_, clf.intercept_, clf.classes_)

    def proba(self, X):
        z = np.asarray(X @ self.coef.T) + self.intercept
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.array(self.classes)[self.proba(X).argmax(axis=1)]

    def detect(self, text: str, threshold: float = 0.5) -> list:
        """Detect line by line, merging neighbouring tokens with one label."""
        hasher = FeatureHasher(n_features=N_FEATURES, input_type="string")
        out, offset = [], 0
        for line in text.split("\n"):
            toks = tokenize(line)
            if toks:
                words = [t for t, _, _ in toks]
                P = self.proba(hasher.transform(features(words, i) for i in range(len(words))))
                run = None                       # [label, start, end, scores]
                for (_, s, e), p in zip(toks, P):
                    k = int(p.argmax())
                    label = self.classes[k] if p[k] >= threshold else "O"
                    if run and label == run[0]:
                        run[2] = e
                        run[3].append(p[k])
                        continue
                    if run:
                        out.append(self._make(text, offset, run))
                    run = None if label == "O" else [label, s, e, [p[k]]]
                if run:
                    out.append(self._make(text, offset, run))
            offset += len(line) + 1
        return out

    @staticmethod
    def _make(text, offset, run):
        label, s, e, scores = run
        return Detection(label, text[offset + s:offset + e], offset + s, offset + e,
                         float(np.mean(scores)), "ml")

    def save(self, path=MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, coef=self.coef, intercept=self.intercept,
                            classes=np.array(self.classes))

    @classmethod
    def load(cls, path=MODEL_PATH):
        d = np.load(path, allow_pickle=False)    # no pickle: safe to load
        return cls(d["coef"], d["intercept"], [str(c) for c in d["classes"]])
