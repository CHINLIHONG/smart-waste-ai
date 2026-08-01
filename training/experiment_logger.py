import csv
from pathlib import Path


def log_experiment(
    experiment,
    epochs,
    transforms,
    normalization,
    scheduler,
    early_stopping,
    best_val_accuracy,
    notes=""
):
    csv_path = Path("training/experiments.csv")

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = csv_path.exists()

    with open(csv_path, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "Experiment",
                "Epochs",
                "Transforms",
                "Normalization",
                "Scheduler",
                "EarlyStopping",
                "Best Val Accuracy",
                "Notes"
            ])

        writer.writerow([
            experiment,
            epochs,
            transforms,
            normalization,
            scheduler,
            early_stopping,
            f"{best_val_accuracy:.2f}%",
            notes
        ])

    print("Experiment logged successfully.")