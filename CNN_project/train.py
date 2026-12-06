"""Chest X-Ray Pneumonia Classification: training and evaluation.

    python train.py --smoke     # short check that everything runs
    python train.py --quick     # train DenseNet121 (the run used for this project)
    python train.py             # also compare three backbones with Keras Tuner
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save graphs to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras
import keras_tuner as kt
from keras import layers, regularizers
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             roc_auc_score)

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = MODEL_DIR / "pneumonia_model.keras"

BACKBONES = {
    "densenet121": keras.applications.DenseNet121,
    "mobilenetv2": keras.applications.MobileNetV2,
    "resnet50v2": keras.applications.ResNet50V2,
}


# ---------------------------------------------------------------- data
def find_data_dir(path):
    """Accept either .../chest_xray or the folder that contains it."""
    base = Path(path)
    if not base.is_absolute():
        base = ROOT / base
    for candidate in (base, base / "chest_xray"):
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate
    raise SystemExit(f"Could not find 'train' and 'test' folders inside {base}")


def load_split(directory, **kwargs):
    return keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        batch_size=None,
        image_size=IMG_SIZE,
        **kwargs,
    )


def to_uint8(image, label):
    # uint8 keeps the in-memory cache about 4x smaller
    return tf.cast(tf.round(image), tf.uint8), label


def to_float(image, label):
    return tf.cast(image, tf.float32), label


def make_datasets(data_dir, smoke=False):
    # Same data and same 80/20 train/validation split (seed 42) as the notebook
    split = dict(validation_split=0.2, seed=SEED)
    train_raw = load_split(data_dir / "train", subset="training", **split)
    val_raw = load_split(data_dir / "train", subset="validation", **split)
    test_raw = load_split(data_dir / "test", shuffle=False)

    if smoke:  # tiny mixed sample, only to check that the code runs
        train_raw = train_raw.take(96)
        val_raw = val_raw.take(64)
        test_raw = test_raw.shuffle(1000, seed=SEED, reshuffle_each_iteration=False).take(64)

    train_cache = train_raw.map(to_uint8).cache()
    train_labels = np.array([int(y) for _, y in train_cache.as_numpy_iterator()])

    augment = keras.Sequential([
        layers.RandomRotation(0.05, seed=SEED),
        layers.RandomTranslation(0.08, 0.08, seed=SEED),
        layers.RandomZoom(0.12, seed=SEED),
        layers.RandomContrast(0.15, seed=SEED),
    ], name="augmentation")

    def apply_augment(images, labels):
        return augment(images, training=True), labels

    train_ds = (train_cache.shuffle(len(train_labels), seed=SEED)
                .map(to_float)
                .batch(BATCH_SIZE)
                .map(apply_augment, num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))

    def clean(ds):  # no augmentation, no shuffling
        return ds.map(to_float).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    train_clean_ds = clean(train_cache)
    val_ds = clean(val_raw.map(to_uint8).cache())
    test_ds = clean(test_raw.map(to_uint8).cache())
    return train_ds, train_clean_ds, val_ds, test_ds, train_labels


def get_class_weights(labels):
    counts = np.bincount(labels, minlength=2)
    return {i: float(len(labels) / (2 * max(c, 1))) for i, c in enumerate(counts)}


# ---------------------------------------------------------------- model
def preprocessing_layer(name):
    """Normalization lives inside the model, so the app needs no extra step."""
    if name == "densenet121":  # ImageNet mean / std
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        return layers.Rescaling(scale=(1.0 / (255.0 * std)).tolist(),
                                offset=(-mean / std).tolist())
    return layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)  # range [-1, 1]


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )


def build_model(hp):
    name = hp.Choice("backbone", list(BACKBONES))
    base = BACKBONES[name](include_top=False, weights="imagenet",
                           input_shape=(*IMG_SIZE, 3))
    base.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = preprocessing_layer(name)(inputs)
    x = base(x, training=False)  # keeps BatchNorm statistics frozen
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(hp.Choice("dropout_1", [0.3, 0.4, 0.5]))(x)
    x = layers.Dense(
        hp.Choice("dense_units", [128, 256]),
        activation="relu",
        kernel_regularizer=regularizers.l2(hp.Choice("l2", [1e-4, 1e-3])),
    )(x)
    x = layers.Dropout(hp.Choice("dropout_2", [0.2, 0.3, 0.4]))(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    compile_model(model, hp.Choice("learning_rate", [1e-3, 3e-4]))
    return model


def default_hyperparameters():
    hp = kt.HyperParameters()
    hp.Fixed("backbone", "densenet121")
    hp.Fixed("dropout_1", 0.4)
    hp.Fixed("dense_units", 256)
    hp.Fixed("l2", 1e-4)
    hp.Fixed("dropout_2", 0.3)
    hp.Fixed("learning_rate", 1e-3)
    return hp


def search_best_hyperparameters(train_ds, val_ds, class_weights, trials, epochs):
    tuner = kt.RandomSearch(
        build_model,
        objective=kt.Objective("val_auc", direction="max"),
        max_trials=trials,
        seed=SEED,
        directory=str(ROOT / "tuner_results"),
        project_name="chest_xray",
        overwrite=True,
    )
    tuner.search(
        train_ds, validation_data=val_ds, epochs=epochs,
        class_weight=class_weights, verbose=1,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=2)],
    )
    results = [
        {"trial": t.trial_id, "val_auc": float(t.score), **t.hyperparameters.values}
        for t in tuner.oracle.get_best_trials(trials) if t.score is not None
    ]
    return tuner.get_best_hyperparameters(1)[0], results


# ---------------------------------------------------------------- training
def predict(model, ds):
    """Return labels and probabilities collected in the same pass."""
    labels, probs = [], []
    for x, y in ds:
        probs.append(np.asarray(model.predict_on_batch(x)).ravel())
        labels.append(np.asarray(y).ravel())
    return np.concatenate(labels).astype(int), np.concatenate(probs)


def binary_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class TestMonitor(keras.callbacks.Callback):
    """Records test accuracy/loss per epoch for the graphs ONLY.
    It never influences early stopping or model selection."""

    def __init__(self, test_ds):
        super().__init__()
        self.test_ds = test_ds
        self.accuracy, self.loss = [], []

    def on_epoch_end(self, epoch, logs=None):
        y, p = predict(self.model, self.test_ds)
        self.accuracy.append(float(accuracy_score(y, p >= 0.5)))
        self.loss.append(binary_loss(y, p))
        print(f"  test_accuracy (monitoring only): {self.accuracy[-1]:.4f}")


def fit_stage(model, train_ds, val_ds, test_ds, class_weights, epochs):
    monitor = TestMonitor(test_ds)
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs,
        class_weight=class_weights,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                          restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                              patience=2, min_lr=1e-7, verbose=1),
            monitor,
        ],
    )
    h = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    h["test_accuracy"] = monitor.accuracy
    h["test_loss"] = monitor.loss
    return h


def unfreeze_top_layers(model, n_layers):
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def train_model(model, train_ds, val_ds, test_ds, class_weights, args):
    print("\n=== Stage 1: training the classifier head ===")
    history = fit_stage(model, train_ds, val_ds, test_ds, class_weights, args.head_epochs)
    fine_tune_start = len(history["loss"])

    print("\n=== Stage 2: fine-tuning the top layers ===")
    unfreeze_top_layers(model, args.unfreeze)
    compile_model(model, 1e-5)
    head_loss = binary_loss(*predict(model, val_ds))
    head_weights = model.get_weights()
    fine = fit_stage(model, train_ds, val_ds, test_ds, class_weights, args.fine_epochs)
    if binary_loss(*predict(model, val_ds)) > head_loss:
        print("Fine-tuning did not improve validation loss; keeping stage 1 weights.")
        model.set_weights(head_weights)

    for key in history:
        if key in fine:
            history[key] += fine[key]
    return history, fine_tune_start


# ---------------------------------------------------------------- evaluation
def choose_threshold(y, p):
    """Pick the decision threshold on VALIDATION data (never on test data)."""
    grid = np.linspace(0.05, 0.95, 181)
    scores = [balanced_accuracy_score(y, p >= t) for t in grid]
    best = np.flatnonzero(np.isclose(scores, np.max(scores)))
    return float(grid[best[len(best) // 2]])


def save_figure(name):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / name, dpi=150)
    plt.close()


def plot_curves(history, fine_tune_start):
    epochs = range(1, len(history["loss"]) + 1)
    for metric, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[metric], marker="o", label=f"Training {metric}")
        plt.plot(epochs, history[f"val_{metric}"], marker="s", label=f"Validation {metric}")
        plt.plot(epochs, history[f"test_{metric}"], marker="^", label=f"Testing {metric}")
        if fine_tune_start < len(history["loss"]):
            plt.axvline(fine_tune_start + 0.5, ls="--", color="gray", label="Fine-tuning starts")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(f"Training vs Validation vs Testing {title}")
        plt.grid(alpha=0.3)
        plt.legend()
        save_figure(f"{metric}_curves.png")


def plot_model_comparison(results):
    if not results:
        return
    best = {}
    for r in results:
        best[r["backbone"]] = max(best.get(r["backbone"], 0.0), r["val_auc"])
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(list(best), list(best.values()))
    plt.bar_label(bars, fmt="%.4f")
    plt.ylim(max(0.0, min(best.values()) - 0.05), 1.02)
    plt.ylabel("Best validation AUC")
    plt.title("Model comparison from tuning (axis is zoomed)")
    save_figure("model_comparison.png")


def evaluate(model, train_clean_ds, val_ds, test_ds):
    print("\n=== Final evaluation ===")
    y_train, p_train = predict(model, train_clean_ds)
    y_val, p_val = predict(model, val_ds)
    y_test, p_test = predict(model, test_ds)

    threshold = choose_threshold(y_val, p_val)
    acc = {name: float(accuracy_score(y, p >= threshold)) for name, y, p in (
        ("train", y_train, p_train), ("validation", y_val, p_val), ("test", y_test, p_test))}
    test_pred = (p_test >= threshold).astype(int)

    plt.figure(figsize=(7, 5))
    bars = plt.bar(["Training", "Validation", "Testing"], [100 * v for v in acc.values()])
    plt.bar_label(bars, fmt="%.2f%%")
    plt.axhline(90, ls="--", color="red", label="90% target")
    plt.ylim(0, 110)
    plt.ylabel("Accuracy (%)")
    plt.title("Final model accuracy")
    plt.legend(loc="lower right")
    save_figure("final_accuracy.png")

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues", values_format="d")
    plt.title("Test confusion matrix")
    save_figure("confusion_matrix.png")

    RocCurveDisplay.from_predictions(y_test, p_test)
    plt.plot([0, 1], [0, 1], ls="--", color="gray")
    plt.title("Test ROC curve")
    save_figure("roc_curve.png")

    report = classification_report(y_test, test_pred, labels=[0, 1],
                                   target_names=CLASS_NAMES, digits=4, zero_division=0)
    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    metrics = {
        "threshold": threshold,
        "train_accuracy": acc["train"],
        "validation_accuracy": acc["validation"],
        "test_accuracy": acc["test"],
        "test_accuracy_at_0.5": float(accuracy_score(y_test, p_test >= 0.5)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_auc": float(roc_auc_score(y_test, p_test)),
        "train_validation_gap": acc["train"] - acc["validation"],
        "train_test_gap": acc["train"] - acc["test"],
    }

    print("\n" + report)
    for key, value in metrics.items():
        print(f"{key:24s}: {value:.4f}")
    print("\nOverfitting check (train - validation gap):",
          "OK (5 points or less)" if metrics["train_validation_gap"] <= 0.05
          else "WARNING: gap above 5 points")
    print("Test accuracy target of 90%:",
          "MET" if acc["test"] >= 0.90 else "NOT MET (see README, 'If results are low')")
    if metrics["train_test_gap"] > 0.05:
        print("Note: the test score is more than 5 points below the training score.")
    return metrics


# ---------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/chest_xray")
    parser.add_argument("--quick", action="store_true", help="skip hyperparameter tuning")
    parser.add_argument("--smoke", action="store_true", help="tiny run to test the code")
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--tune-epochs", type=int, default=4)
    parser.add_argument("--head-epochs", type=int, default=15)
    parser.add_argument("--fine-epochs", type=int, default=15)
    parser.add_argument("--unfreeze", type=int, default=40, help="backbone layers to fine-tune")
    args = parser.parse_args()
    if args.smoke:
        args.quick = True
        args.head_epochs = args.fine_epochs = 1
    return args


def main():
    global MODEL_DIR, OUTPUT_DIR, MODEL_PATH
    args = parse_args()
    if args.smoke:  # never overwrite real results with a smoke test
        MODEL_DIR = ROOT / "smoke_run" / "models"
        OUTPUT_DIR = ROOT / "smoke_run" / "outputs"
        MODEL_PATH = MODEL_DIR / "pneumonia_model.keras"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    data_dir = find_data_dir(args.data_dir)
    train_ds, train_clean_ds, val_ds, test_ds, train_labels = make_datasets(data_dir, args.smoke)
    class_weights = get_class_weights(train_labels)
    print("Class weights:", class_weights)

    if args.quick:
        best_hps, results = default_hyperparameters(), []
    else:
        best_hps, results = search_best_hyperparameters(
            train_ds, val_ds, class_weights, args.trials, args.tune_epochs)
        plot_model_comparison(results)
    print("Best hyperparameters:", best_hps.values)

    keras.backend.clear_session()
    model = build_model(best_hps)
    history, fine_tune_start = train_model(model, train_ds, val_ds, test_ds, class_weights, args)
    plot_curves(history, fine_tune_start)

    metrics = evaluate(model, train_clean_ds, val_ds, test_ds)
    model.save(MODEL_PATH)

    summary = {**metrics, "class_names": CLASS_NAMES, "image_size": list(IMG_SIZE),
               "best_hyperparameters": best_hps.values}
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "tuning_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nModel saved to  {MODEL_PATH}\nGraphs saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
