"""Train the Phase 10 model:  python -m detection.train_ml"""
from sklearn.metrics import classification_report

from detection import ml_detector as ml

# Hold out some names, streets and cities so the test is not pure memorisation.
held = dict(FIRST=ml.FIRST[-6:], LAST=ml.LAST[-5:], STREETS=ml.STREETS[-3:], CITIES=ml.CITIES[-3:])
full = {k: getattr(ml, k) for k in held}

for k, v in held.items():
    setattr(ml, k, full[k][:-len(v)])
train_data = ml.synthetic_lines(6000, seed=1)

for k, v in held.items():
    setattr(ml, k, v)
test_data = ml.synthetic_lines(1000, seed=2)

model = ml.ContextModel.train(train_data)
X, y = ml.vectorize(test_data)
print("Token-level results (unseen names/places, SAME templates, synthetic):")
print(classification_report(y, model.predict(X), digits=3, zero_division=0))
model.save()
print("Saved to", ml.MODEL_PATH)
