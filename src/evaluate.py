import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
try:
    from .data_utils import load_datasets
except ImportError:
    from data_utils import load_datasets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/classification")
    parser.add_argument("--model", default="models/mobilenet_best.keras")
    parser.add_argument("--classes", default="models/class_names.json")
    parser.add_argument("--output", default="reports")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    _, _, test_ds, _ = load_datasets(args.data, batch_size=32)
    model = tf.keras.models.load_model(args.model)
    class_names = json.loads(Path(args.classes).read_text())

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    probs = model.predict(test_ds, verbose=0).ravel()
    y_pred = (probs >= 0.5).astype(int)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    (out / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Bird vs Drone - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
