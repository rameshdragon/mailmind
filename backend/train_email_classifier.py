from classifier import DATASET_PATH, MODEL_PATH, METRICS_PATH, build_training_samples, get_email_classifier


def main() -> None:
    classifier = get_email_classifier()
    classifier.train()
    print(f"Trained model saved to: {MODEL_PATH}")
    print(f"Training dataset saved to: {DATASET_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"Samples generated: {len(build_training_samples())}")
    print(f"Metrics: {classifier.metrics}")


if __name__ == "__main__":
    main()
