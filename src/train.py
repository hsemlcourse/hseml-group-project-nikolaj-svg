from src.modeling import run_training


if __name__ == "__main__":
    result = run_training()

    print(result["metrics"].to_string(index=False))
    print(f"\nBest model: {result['best_model_name']}")
    print("\nArtifacts:")
    for name, path in result["artifact_paths"].items():
        print(f"- {name}: {path}")
