import argparse
import os
import sys

# Add current dir to path to find our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
import convert_masks
import train_localiser
import train_damage
import inference
import visualize_results
import export_model

def main():
    parser = argparse.ArgumentParser(description="xView2 Satellite Change Detection System - Master Orchestrator")
    subparsers = parser.add_subparsers(dest="command", help="Stages of the pipeline")

    # Command: setup
    subparsers.add_parser("setup", help="Verify environment and setup directories")

    # Command: preprocess
    subparsers.add_parser("preprocess", help="Run JSON to PNG mask conversion")

    # Command: train
    train_parser = subparsers.add_parser("train", help="Train models")
    train_parser.add_argument("--stage", type=int, choices=[1, 2], required=True, help="1: Localization, 2: Damage")
    train_parser.add_argument("--subset", type=int, default=None, help="Limit number of training samples (Dry Run)")
    train_parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    train_parser.add_argument("--lr", type=float, default=None, help="Override learning rate")

    # Command: infer
    infer_parser = subparsers.add_parser("infer", help="Run inference on test set")
    infer_parser.add_argument("--subset", type=int, default=None, help="Limit number of test images")

    # Command: audit
    subparsers.add_parser("audit", help="Calculate metrics and generate evaluation visuals")

    # Command: export
    subparsers.add_parser("export", help="Export models to ONNX")

    # Command: full-pipeline
    full_parser = subparsers.add_parser("full-pipeline", help="Run the entire pipeline (Dry Run mode recommended on CPU)")
    full_parser.add_argument("--subset", type=int, default=100, help="Subset size for the dry run")

    args = parser.parse_args()

    if args.command == "setup":
        print("--- SETUP STAGE ---")
        os.makedirs(config.CHECKPOINT_PATH, exist_ok=True)
        os.makedirs(config.PREDICTION_PATH, exist_ok=True)
        os.makedirs(os.path.join("logs", "visuals"), exist_ok=True)
        print("Success: Directory structure verified.")

    elif args.command == "preprocess":
        print("--- PREPROCESSING STAGE (Mask Conversion) ---")
        convert_masks.process_split(config.TRAIN_PATH, "Train")
        print("Pre-processing complete.")

    elif args.command == "train":
        if args.stage == 1:
            print("--- STAGE 1 TRAINING (Localization) ---")
            train_localiser.main(limit=args.subset, epochs=args.epochs, lr=args.lr)
        else:
            print("--- STAGE 2 TRAINING (Damage Classification) ---")
            train_damage.main(limit=args.subset, epochs=args.epochs, lr=args.lr)

    elif args.command == "infer":
        print("--- INFERENCE STAGE ---")
        inference.main(limit=args.subset)

    elif args.command == "audit":
        print("--- EVALUATION & VISUALIZATION STAGE ---")
        visualize_results.main(n_samples=5)
        print("Visuals generated in logs/visuals/")

    elif args.command == "export":
        print("--- EXPORT STAGE (ONNX) ---")
        localizer_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage1_localizer_best.pth")
        classifier_ckpt = os.path.join(config.CHECKPOINT_PATH, "stage2_damage_best.pth")
        export_model.export_localizer(localizer_ckpt, "models/onnx/localizer.onnx")
        export_model.export_classifier(classifier_ckpt, "models/onnx/classifier.onnx")

    elif args.command == "full-pipeline":
        print("--- STARTING FULL PIPELINE DRY RUN ---")
        # Preprocess
        convert_masks.process_split(config.TRAIN_PATH, "Train")
        # Train Loc
        train_localiser.main(limit=args.subset, epochs=1)
        # Train Dmg
        train_damage.main(limit=args.subset, epochs=1)
        # Infer
        inference.main(limit=5)
        # Visualize
        visualize_results.main(n_samples=2)
        print("--- FULL PIPELINE DRY RUN COMPLETE ---")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
