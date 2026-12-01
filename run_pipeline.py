"""Convenience entrypoint to execute EDA and model training end-to-end."""

from src.eda import run_eda
from src.train import train_and_evaluate


def main() -> None:
    eda_summary = run_eda()
    print(
        f"[1/2] EDA complete: {eda_summary['audit']['rows']} rows, "
        f"{eda_summary['audit']['total_nulls']} nulls, "
        f"classes={eda_summary['audit']['target_counts']}"
    )

    eval_summary = train_and_evaluate()
    print(f"[2/2] Training complete. Selected model: {eval_summary['best_model_name']}")
    for name, metrics in eval_summary["models"].items():
        print(
            f"  - {name}: Accuracy={metrics['accuracy']:.4f}, "
            f"F1_macro={metrics['f1_macro']:.4f}, "
            f"Recall_Bajo={metrics['recall_bajo']:.4f}"
        )


if __name__ == "__main__":
    main()
