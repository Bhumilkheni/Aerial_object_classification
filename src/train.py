import argparse
from pathlib import Path
import tensorflow as tf
try:
    from .data_utils import load_datasets, inspect_dataset, save_class_names
    from .models import build_custom_cnn, build_mobilenetv2
except ImportError:
    from data_utils import load_datasets, inspect_dataset, save_class_names
    from models import build_custom_cnn, build_mobilenetv2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/classification",
                        help="Folder containing train/valid/test")
    parser.add_argument("--model", choices=["cnn", "mobilenet"], default="mobilenet")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="models")
    args = parser.parse_args()

    data_dir = Path(args.data)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    inspect_dataset(data_dir)
    train_ds, valid_ds, test_ds, class_names = load_datasets(
        data_dir, batch_size=args.batch_size
    )
    save_class_names(class_names, output_dir / "class_names.json")

    model = build_custom_cnn() if args.model == "cnn" else build_mobilenetv2()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")]
    )

    model_path = output_dir / f"{args.model}_best.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6
        )
    ]

    history = model.fit(
        train_ds, validation_data=valid_ds, epochs=args.epochs,
        callbacks=callbacks
    )
    model = tf.keras.models.load_model(model_path)
    print("\nTest evaluation:")
    print(dict(zip(model.metrics_names, model.evaluate(test_ds, return_dict=False))))
    print(f"\nBest model saved to: {model_path.resolve()}")

    # Save training history for plotting/comparison.
    import json
    history_path = output_dir / f"{args.model}_history.json"
    history_path.write_text(json.dumps(
        {k: [float(v) for v in values] for k, values in history.history.items()},
        indent=2
    ))

if __name__ == "__main__":
    main()
