#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import os

SCRIPT_MAP = {
    "descriptive": Path("descriptive-statistics") / "generate_descriptive_statistics.py",
    "preprocess": Path("preprocessing") / "model_preprocessing.py",
    "mlp": Path("models") / "train_mlp.py",
    "mlp_gpu": Path("models") / "train_mlp_gpu.py",
    "xgboost": Path("models") / "train_xgboost.py",
    "xgboost_gpu": Path("models") / "train_xgboost_gpu.py",
    "logistic": Path("models") / "train_unregularised_logistic_regression.py",
    "unregularised_logistic": Path("models") / "train_unregularised_logistic_regression.py",
    "unregularised_logistic_regression": Path("models") / "train_unregularised_logistic_regression.py",
    "unregularised_logistic_gpu": Path("models") / "train_unregularised_logistic_regression_gpu.py",
    "unregularised_logistic_regression_gpu": Path("models") / "train_unregularised_logistic_regression_gpu.py",
    "unregularized_logistic": Path("models") / "train_unregularised_logistic_regression.py",
    "unregularized_logistic_regression": Path("models") / "train_unregularised_logistic_regression.py",
    "unregularized_logistic_gpu": Path("models") / "train_unregularised_logistic_regression_gpu.py",
    "unregularized_logistic_regression_gpu": Path("models") / "train_unregularised_logistic_regression_gpu.py",
    "regularised_logistic": Path("models") / "train_regularised_logistic_regression.py",
    "regularised_logistic_regression": Path("models") / "train_regularised_logistic_regression.py",
    "regularised_logistic_gpu": Path("models") / "train_regularised_logistic_regression_gpu.py",
    "regularised_logistic_regression_gpu": Path("models") / "train_regularised_logistic_regression_gpu.py",
    "regularized_logistic": Path("models") / "train_regularised_logistic_regression.py",
    "regularized_logistic_regression": Path("models") / "train_regularised_logistic_regression.py",
    "regularized_logistic_gpu": Path("models") / "train_regularised_logistic_regression_gpu.py",
    "regularized_logistic_regression_gpu": Path("models") / "train_regularised_logistic_regression_gpu.py",
    "evaluate": Path("evaluation") / "evaluate_pretrained_model.py",
    "foundation_evaluate": Path("evaluation") / "evaluate_foundation_model.py",
    "foundation_evaluation": Path("evaluation") / "evaluate_foundation_model.py",
    "xai": Path("xai") / "run_xai.py",
    "foundation_xai": Path("xai") / "foundation_xai.py",
}
DEFAULT_MODEL_TYPE = "mlp"
DEFAULT_FOUNDATION_MODEL_TYPE = "tabiclv2"
FOUNDATION_MODEL_ALIASES = {
    "real_tabpfn": "real_tabpfn",
    "real-tabpfn": "real_tabpfn",
    "realtabpfn": "real_tabpfn",
    "tabpfn_wide": "tabpfn_wide",
    "tabpfn-wide": "tabpfn_wide",
    "tabpfnwide": "tabpfn_wide",
    "tabicl_v2": "tabiclv2",
    "tabicl-v2": "tabiclv2",
    "tabiclv2": "tabiclv2",
}


def extractOptionValue(cliArgs: list[str], optionName: str, defaultValue: str) -> str:
    for index, argument in enumerate(cliArgs):
        if argument == optionName and index + 1 < len(cliArgs):
            return cliArgs[index + 1]
        if argument.startswith(f"{optionName}="):
            return argument.split("=", 1)[1]
    return defaultValue


def validateXaiPreconditions(rootDir: Path, scriptArgs: list[str]) -> None:
    if "-h" in scriptArgs or "--help" in scriptArgs:
        return
    rawModelType = extractOptionValue(scriptArgs, "--modelType", DEFAULT_MODEL_TYPE)
    modelType = rawModelType.strip() or DEFAULT_MODEL_TYPE
    predictionPath = rootDir / "evaluation" / modelType / "test_predictions.xlsx"
    if not predictionPath.exists():
        raise FileNotFoundError(
            "Cannot run `xai` because predicted test probabilities are missing for the chosen model type. "
            f"Expected file: `{predictionPath}`. Run `evaluate --modelType {modelType}` first."
        )


def validateFoundationXaiPreconditions(rootDir: Path, scriptArgs: list[str]) -> None:
    if "-h" in scriptArgs or "--help" in scriptArgs:
        return
    rawModelType = extractOptionValue(scriptArgs, "--modelType", DEFAULT_FOUNDATION_MODEL_TYPE)
    modelTypeKey = (rawModelType.strip() or DEFAULT_FOUNDATION_MODEL_TYPE).lower().replace(" ", "_")
    modelType = FOUNDATION_MODEL_ALIASES.get(modelTypeKey, modelTypeKey)
    predictionPath = rootDir / "evaluation" / modelType / "test_predictions.xlsx"
    if not predictionPath.exists():
        raise FileNotFoundError(
            "Cannot run `foundation_xai` because predicted test probabilities are missing for the chosen "
            f"foundation model. Expected file: `{predictionPath}`. "
            f"Run `foundation_evaluate --modelType {modelType}` first."
        )


def resolveScriptAndArguments(rootDir: Path, cliArgs: list[str]) -> tuple[Path, list[str]]:
    if not cliArgs or cliArgs[0].startswith("-"):
        return rootDir / SCRIPT_MAP["descriptive"], cliArgs

    requestedCommand = cliArgs[0].strip().lower()
    if requestedCommand not in SCRIPT_MAP:
        validCommands = ", ".join(sorted(SCRIPT_MAP))
        raise ValueError(f"Unknown command `{requestedCommand}`. Valid commands: {validCommands}.")
    scriptPath = rootDir / SCRIPT_MAP[requestedCommand]
    scriptArgs = cliArgs[1:]
    if requestedCommand == "xai":
        validateXaiPreconditions(rootDir, scriptArgs)
    if requestedCommand == "foundation_xai":
        validateFoundationXaiPreconditions(rootDir, scriptArgs)
    return scriptPath, scriptArgs


def runMain() -> None:
    rootDir = Path(__file__).resolve().parent
    scriptPath, scriptArgs = resolveScriptAndArguments(rootDir, sys.argv[1:])
    command = [sys.executable, str(scriptPath), *scriptArgs]
    env = os.environ.copy()
    env["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1" # Added manually for real-tabpfn
    mplConfigDir = rootDir / ".mplconfig"
    mplConfigDir.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mplConfigDir)
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    runMain()
