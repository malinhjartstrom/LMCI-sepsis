#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluation.evaluate_pretrained_model import (
    loadPretrainedModel,
    resolveModelArtifactPaths,
    resolveModelDirectory,
)
from preprocessing.model_preprocessing import (
    DEFAULT_TARGET,
    FIXED_RANDOM_SEED,
    loadImputedDatasetForModel,
    loadPreprocessedDatasetForModel,
    loadInfoConfig,
    parseTargetSeries,
    resolveRandomSeed,
)
from xai.shap_common import (
    aggregateShapByVariable,
    buildGroupedShapExplanation,
    buildImportanceFrame,
    computeShapExplanation,
    saveBeeswarmPlot,
    saveFigureWithPdf,
    saveInteractionScatterPlots,
)

DEFAULT_INFO_PATH = Path("info.json")
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_EVALUATION_ROOT = Path("evaluation")
DEFAULT_XAI_OUTPUT_ROOT = Path("xai")
DEFAULT_MODEL_TYPE = "mlp"
DEFAULT_BACKGROUND_SIZE = 100
DEFAULT_KERNEL_SAMPLES = 200
DEFAULT_TOP_VARIABLE_COUNT = 20


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SHAP-based explainable AI on test predictions.")
    parser.add_argument("--info", type=Path, default=DEFAULT_INFO_PATH, help="Path to info.json.")
    parser.add_argument(
        "--resultsRoot",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Root directory for trained model artifacts.",
    )
    parser.add_argument(
        "--evaluationRoot",
        type=Path,
        default=DEFAULT_EVALUATION_ROOT,
        help="Root directory for evaluation artifacts.",
    )
    parser.add_argument(
        "--outputRoot",
        type=Path,
        default=DEFAULT_XAI_OUTPUT_ROOT,
        help="Root directory for explainability outputs.",
    )
    parser.add_argument(
        "--modelType",
        type=str,
        default=DEFAULT_MODEL_TYPE,
        help="Model type subfolder name (for example: mlp).",
    )
    parser.add_argument(
        "--backgroundSize",
        type=int,
        default=DEFAULT_BACKGROUND_SIZE,
        help=(
            "Number of transformed training-background rows sampled with outcome stratification "
            "for probability-scale SHAP explainers."
        ),
    )
    parser.add_argument(
        "--kernelSamples",
        type=int,
        default=DEFAULT_KERNEL_SAMPLES,
        help="Number of SHAP kernel samples per explained row.",
    )
    parser.add_argument(
        "--topVariableCount",
        type=int,
        default=DEFAULT_TOP_VARIABLE_COUNT,
        help="Number of highest-importance variables/features used for LOESS plots and beeswarm display.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=FIXED_RANDOM_SEED,
        help=f"Random seed (fixed by project rules to {FIXED_RANDOM_SEED}).",
    )
    return parser.parse_args()


def sanitizeFileComponent(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return cleaned or "value"


def normalizePatientRecordId(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numericValue = float(value)
        if np.isfinite(numericValue) and numericValue.is_integer():
            return str(int(numericValue))
        return str(numericValue)
    return str(value).strip()


def resolvePredictionPath(evaluationRoot: Path, modelType: str) -> Path:
    predictionPath = evaluationRoot / modelType / "test_predictions.xlsx"
    if not predictionPath.exists():
        raise FileNotFoundError(
            "Cannot run XAI because predicted test probabilities are missing. "
            f"Expected: `{predictionPath}`. Run evaluation first."
        )
    return predictionPath


def findColumnName(dataFrame: pd.DataFrame, candidates: List[str], required: bool) -> str:
    for candidate in candidates:
        if candidate in dataFrame.columns:
            return candidate
    normalizedLookup = {str(column).strip().lower(): str(column) for column in dataFrame.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key in normalizedLookup:
            return normalizedLookup[key]
    if required:
        joinedCandidates = ", ".join(candidates)
        raise ValueError(f"Could not find required column. Expected one of: {joinedCandidates}.")
    return ""


def loadSavedPredictions(predictionPath: Path, targetColumn: str) -> pd.DataFrame:
    savedPredictions = pd.read_excel(predictionPath)
    if savedPredictions.empty:
        raise ValueError(f"Prediction file is empty: `{predictionPath}`.")

    idColumn = findColumnName(
        savedPredictions,
        candidates=["patient_record_idx", "patient record idx", "patient_id", "id", "index"],
        required=False,
    )
    probabilityColumn = findColumnName(
        savedPredictions,
        candidates=["predicted_test_probability", "predicted probability", "probability", "prediction"],
        required=True,
    )
    targetCandidates = ["true_target", "true target", targetColumn, "target"]
    targetValueColumn = findColumnName(savedPredictions, candidates=targetCandidates, required=True)

    if idColumn:
        patientIds = savedPredictions[idColumn]
    else:
        patientIds = pd.Series(np.arange(1, len(savedPredictions) + 1), dtype="int64")

    probabilities = pd.to_numeric(savedPredictions[probabilityColumn], errors="coerce")
    if probabilities.isna().any():
        raise ValueError(
            f"Prediction file contains non-numeric probabilities in column `{probabilityColumn}`."
        )

    parsedTarget = parseTargetSeries(savedPredictions[targetValueColumn], targetValueColumn)
    if parsedTarget.isna().any():
        raise ValueError(f"Prediction file contains invalid target values in `{targetValueColumn}`.")

    cleaned = pd.DataFrame(
        {
            "patient_record_idx": patientIds,
            "patientRecordKey": patientIds.map(normalizePatientRecordId),
            "predicted_test_probability": probabilities.astype(float),
            "true_target": parsedTarget.astype(int),
        }
    )
    if cleaned["patientRecordKey"].duplicated().any():
        raise ValueError("Prediction file contains duplicate patient identifiers.")
    return cleaned


def loadModelAndTestData(
    infoPath: Path,
    resultsRoot: Path,
    modelType: str,
    randomSeed: int,
) -> Tuple[object, pd.DataFrame, np.ndarray, List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Path, Path, Path, Path]:
    modelDir = resolveModelDirectory(resultsRoot, modelType)
    metadataPath, modelArtifactPath = resolveModelArtifactPaths(modelDir)
    metadata = json.loads(metadataPath.read_text(encoding="utf-8"))

    targetColumn = str(metadata.get("targetColumn", DEFAULT_TARGET))
    transformedFeatureNames = [
        value for value in metadata.get("transformedFeatureNames", []) if isinstance(value, str)
    ]

    infoConfig = loadInfoConfig(infoPath)
    if "target" in infoConfig:
        targetColumn = str(infoConfig.get("target") or targetColumn).strip() or targetColumn

    transformedFeatures, transformedNames, testLabels, patientRecordIdx, preprocessedTestDataPath = loadPreprocessedDatasetForModel(
        modelType=modelType,
        datasetRole="test",
        targetColumn=targetColumn,
        preprocessingRoot=ROOT_DIR / "preprocessing",
    )
    backgroundFeatures, backgroundNames, backgroundLabels, _, preprocessedTrainingDataPath = loadPreprocessedDatasetForModel(
        modelType=modelType,
        datasetRole="train",
        targetColumn=targetColumn,
        preprocessingRoot=ROOT_DIR / "preprocessing",
    )
    rawFeatureFrame, rawLabels, rawPatientIds, _ = loadImputedDatasetForModel(
        modelType=modelType,
        datasetRole="test",
        targetColumn=targetColumn,
        preprocessingRoot=ROOT_DIR / "preprocessing",
    )
    if transformedFeatureNames and [str(value) for value in transformedNames] != transformedFeatureNames:
        raise ValueError(
            "Persisted preprocessed test feature layout does not match saved model metadata. "
            "Regenerate preprocessing and retrain the model."
        )
    if [str(value) for value in backgroundNames] != [str(value) for value in transformedNames]:
        raise ValueError(
            "Persisted preprocessed training feature layout does not match preprocessed test feature layout. "
            "Regenerate preprocessing and retrain the model."
        )
    if len(rawFeatureFrame) != transformedFeatures.shape[0]:
        raise ValueError("Mismatch between persisted imputed test rows and persisted preprocessed test rows.")
    if rawLabels.shape[0] != testLabels.shape[0] or not np.array_equal(rawLabels.astype(int), testLabels.astype(int)):
        raise ValueError("Mismatch between target values in persisted imputed and preprocessed test datasets.")
    if rawPatientIds.shape[0] != patientRecordIdx.shape[0]:
        raise ValueError("Mismatch between patient identifier counts in persisted test datasets.")

    model = loadPretrainedModel(
        metadata=metadata,
        modelArtifactPath=modelArtifactPath,
        randomSeed=randomSeed,
        expectedInputSize=(len(transformedFeatureNames) if transformedFeatureNames else len(transformedNames)),
    )
    return (
        model,
        rawFeatureFrame,
        transformedFeatures,
        [str(value) for value in transformedNames],
        testLabels.astype(int),
        patientRecordIdx,
        backgroundFeatures,
        backgroundLabels.astype(int),
        targetColumn,
        metadataPath,
        modelArtifactPath,
        preprocessedTestDataPath,
        preprocessedTrainingDataPath,
    )


def alignSavedPredictions(
    patientRecordIdx: np.ndarray,
    trueTargets: np.ndarray,
    modelProbabilities: np.ndarray,
    savedPredictions: pd.DataFrame,
) -> pd.DataFrame:
    prepared = pd.DataFrame(
        {
            "row_index": np.arange(len(trueTargets)),
            "patient_record_idx": patientRecordIdx,
            "patientRecordKey": [normalizePatientRecordId(value) for value in patientRecordIdx],
            "true_target": trueTargets.astype(int),
            "model_predicted_probability": modelProbabilities.astype(float),
        }
    )

    if prepared["patientRecordKey"].duplicated().any():
        raise ValueError("Prepared test data contains duplicate patient identifiers.")

    merged = prepared.merge(
        savedPredictions[["patientRecordKey", "true_target", "predicted_test_probability"]],
        on=["patientRecordKey", "true_target"],
        how="left",
        validate="one_to_one",
    )

    if merged["predicted_test_probability"].isna().any():
        missingRows = merged.loc[merged["predicted_test_probability"].isna(), "patient_record_idx"].tolist()
        preview = ", ".join([str(value) for value in missingRows[:5]])
        raise ValueError(
            "Could not align all test rows to saved predictions. "
            f"Example missing patient ids: {preview}"
        )

    merged["prediction_difference"] = np.abs(
        merged["model_predicted_probability"] - merged["predicted_test_probability"]
    )
    return merged


def saveHeatmapPlot(shapExplanation: shap.Explanation, outputPath: Path) -> None:
    shap.plots.heatmap(shapExplanation, max_display=len(shapExplanation.feature_names), show=False)
    fig = plt.gcf()
    fig.set_size_inches(12, max(6.0, 0.22 * len(shapExplanation.feature_names)))
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg", bbox_inches="tight")
    plt.close(fig)


def prepareLoessAxisValues(
    rawSeries: pd.Series,
) -> Tuple[np.ndarray, List[str], bool]:
    numericSeries = pd.to_numeric(rawSeries, errors="coerce")
    if float(numericSeries.notna().mean()) >= 0.95:
        return numericSeries.to_numpy(dtype=float), [], False

    categoricalSeries = rawSeries.astype("string").fillna("MISSING")
    categories = pd.Categorical(categoricalSeries)
    categoryCodes = categories.codes.astype(float)
    categoryLabels = [str(label) for label in categories.categories.tolist()]
    return categoryCodes, categoryLabels, True


def saveLoessPlots(
    rawFeatureFrame: pd.DataFrame,
    variableNames: List[str],
    aggregatedShapValues: np.ndarray,
    topVariables: List[str],
    outputDir: Path,
    randomSeed: int,
) -> List[Path]:
    variableIndexMap = {name: index for index, name in enumerate(variableNames)}
    rng = np.random.default_rng(randomSeed)
    outputPaths: List[Path] = []

    for rank, variableName in enumerate(topVariables, start=1):
        if variableName not in rawFeatureFrame.columns:
            continue
        if variableName not in variableIndexMap:
            continue

        shapSeries = aggregatedShapValues[:, variableIndexMap[variableName]]
        xValues, categoryLabels, isCategorical = prepareLoessAxisValues(rawFeatureFrame[variableName])
        validMask = np.isfinite(xValues) & np.isfinite(shapSeries)
        xValid = xValues[validMask]
        yValid = shapSeries[validMask]
        if len(xValid) == 0:
            continue

        if isCategorical:
            scatterX = xValid + rng.normal(0.0, 0.05, size=len(xValid))
        else:
            scatterX = xValid

        fig, axis = plt.subplots(figsize=(8.0, 5.0))
        axis.scatter(scatterX, yValid, alpha=0.55, s=24, color="#2a6f97", edgecolor="none")

        uniqueCount = len(np.unique(xValid))
        if uniqueCount >= 3:
            loessCurve = lowess(yValid, xValid, frac=0.6, return_sorted=True)
            axis.plot(loessCurve[:, 0], loessCurve[:, 1], color="#000000", linewidth=2.2, label="LOESS")
            axis.legend(loc="best")

        axis.set_xlabel(variableName)
        axis.set_ylabel("Aggregated SHAP value")
        axis.set_title(f"Variable {rank}: {variableName}")
        axis.grid(alpha=0.3)

        if isCategorical:
            uniqueCodes = np.unique(xValid.astype(int))
            if len(uniqueCodes) <= 20:
                labels: List[str] = []
                for code in uniqueCodes:
                    if 0 <= int(code) < len(categoryLabels):
                        labels.append(categoryLabels[int(code)])
                    else:
                        labels.append(str(code))
                axis.set_xticks(uniqueCodes.astype(float))
                axis.set_xticklabels(labels, rotation=30, ha="right")

        fileName = f"loess_{rank:02d}_{sanitizeFileComponent(variableName)}.svg"
        outputPath = outputDir / fileName
        fig.tight_layout()
        saveFigureWithPdf(fig, outputPath, format="svg")
        plt.close(fig)
        outputPaths.append(outputPath)

    return outputPaths


def selectRecordForScenario(
    alignedPredictions: pd.DataFrame,
    targetValue: int,
    referenceProbability: float,
    scenarioLabel: str,
) -> Dict[str, object]:
    classSubset = alignedPredictions.loc[alignedPredictions["true_target"] == int(targetValue)].copy()
    if classSubset.empty:
        raise ValueError(f"No rows available for target={targetValue}; cannot select `{scenarioLabel}`.")

    classSubset["distance"] = np.abs(classSubset["predicted_test_probability"] - float(referenceProbability))
    classSubset = classSubset.sort_values(
        by=["distance", "patientRecordKey", "row_index"],
        ascending=[True, True, True],
    )
    selected = classSubset.iloc[0]

    return {
        "scenario": scenarioLabel,
        "target_value": int(targetValue),
        "reference_probability": float(referenceProbability),
        "patient_record_idx": selected["patient_record_idx"],
        "row_index": int(selected["row_index"]),
        "predicted_test_probability": float(selected["predicted_test_probability"]),
        "distance_to_reference": float(selected["distance"]),
    }


def buildWaterfallSelectionFrame(alignedPredictions: pd.DataFrame) -> pd.DataFrame:
    scenarioSpecs = [
        ("target1_closest_to1", 1, 1.0),
        ("target1_closest_to0", 1, 0.0),
        ("target0_closest_to0", 0, 0.0),
        ("target0_closest_to1", 0, 1.0),
    ]
    rows = [
        selectRecordForScenario(alignedPredictions, targetValue, referenceProbability, scenarioLabel)
        for scenarioLabel, targetValue, referenceProbability in scenarioSpecs
    ]
    return pd.DataFrame(rows)


def saveWaterfallPlots(
    shapExplanation: shap.Explanation,
    selectedRecords: pd.DataFrame,
    outputDir: Path,
) -> List[Path]:
    outputPaths: List[Path] = []
    for _, row in selectedRecords.iterrows():
        rowIndex = int(row["row_index"])
        scenario = str(row["scenario"])
        title = (
            f"{scenario} | patient={row['patient_record_idx']} | "
            f"p={float(row['predicted_test_probability']):.4f}"
        )
        shap.plots.waterfall(shapExplanation[rowIndex], max_display=20, show=False)
        fig = plt.gcf()
        fig.set_size_inches(11.0, 6.0)
        axis = plt.gca()
        axis.set_title(title)
        fig.tight_layout()
        outputPath = outputDir / f"waterfall_{sanitizeFileComponent(scenario)}.svg"
        saveFigureWithPdf(fig, outputPath, format="svg", bbox_inches="tight")
        plt.close(fig)
        outputPaths.append(outputPath)
    return outputPaths


def writeSummaryFile(
    outputPath: Path,
    modelType: str,
    predictionPath: Path,
    metadataPath: Path,
    modelArtifactPath: Path,
    testDataPath: Path,
    backgroundDataPath: Path,
    topVariableImportance: pd.DataFrame,
    selectedRecords: pd.DataFrame,
    alignedPredictions: pd.DataFrame,
    kernelSamples: int,
    backgroundSize: int,
    backgroundAvailableRows: int,
    randomSeed: int,
    transformedFeatureCount: int,
    groupedVariableCount: int,
) -> None:
    effectiveBackgroundRows = min(max(1, int(backgroundSize)), max(1, int(backgroundAvailableRows)))
    lines: List[str] = [
        "Explainable AI Summary",
        "=====================",
        "",
        f"Model type: {modelType}",
        f"Prediction file: {predictionPath}",
        f"Model metadata: {metadataPath}",
        f"Model artifact: {modelArtifactPath}",
        f"Test data path: {testDataPath}",
        f"SHAP background data path: {backgroundDataPath}",
        f"Seed: {randomSeed}",
        "SHAP output scale: predicted probability in [0, 1]",
        "SHAP background source: transformed training features",
        "SHAP background sampling: random, outcome-stratified on training labels",
        "SHAP background target handling: outcome used only for row sampling and excluded from backgroundData",
        f"SHAP background requested size: {backgroundSize}",
        f"SHAP background sampled rows: {effectiveBackgroundRows}",
        f"SHAP background available training rows: {backgroundAvailableRows}",
        f"SHAP kernel samples: {kernelSamples}",
        f"Transformed feature count: {transformedFeatureCount}",
        f"Grouped variable count: {groupedVariableCount}",
        "One-hot encoded categories are summed to their original variable before plotting.",
        "Interaction scatter plots: the top 5 variables are plotted as ordered pairs, with each variable colored by each of the other four variables.",
        "",
        f"Rows explained: {len(alignedPredictions)}",
        (
            "Max |saved probability - model probability| after row alignment: "
            f"{float(alignedPredictions['prediction_difference'].max()):.6f}"
        ),
        "",
        "Top variables by mean |SHAP|:",
    ]

    for _, row in topVariableImportance.iterrows():
        lines.append(f"- {row['variable']}: {float(row['mean_abs_shap']):.6f}")

    lines.extend(["", "Selected waterfall patients:"])
    for _, row in selectedRecords.iterrows():
        lines.append(
            f"- {row['scenario']}: patient={row['patient_record_idx']}, "
            f"target={int(row['target_value'])}, "
            f"predicted_probability={float(row['predicted_test_probability']):.6f}"
        )

    outputPath.write_text("\n".join(lines), encoding="utf-8")


def runXai(args: argparse.Namespace) -> None:
    randomSeed = resolveRandomSeed(args.seed)
    modelType = str(args.modelType).strip()
    if not modelType:
        raise ValueError("`modelType` cannot be empty.")

    predictionPath = resolvePredictionPath(Path(args.evaluationRoot), modelType)
    (
        model,
        rawFeatureFrame,
        transformedFeatures,
        transformedFeatureNames,
        testLabels,
        patientRecordIdx,
        backgroundFeatures,
        backgroundLabels,
        targetColumn,
        metadataPath,
        modelArtifactPath,
        testDataPath,
        backgroundDataPath,
    ) = loadModelAndTestData(
        infoPath=Path(args.info),
        resultsRoot=Path(args.resultsRoot),
        modelType=modelType,
        randomSeed=randomSeed,
    )
    if transformedFeatures.shape[1] != int(model.inputSize):
        raise ValueError(
            f"Input feature count mismatch. Model expects {model.inputSize}, "
            f"but transformed test data has {transformedFeatures.shape[1]}."
        )
    modelProbabilities = np.asarray(model.predictProba(transformedFeatures), dtype=float)

    savedPredictions = loadSavedPredictions(predictionPath, targetColumn)
    alignedPredictions = alignSavedPredictions(
        patientRecordIdx=patientRecordIdx,
        trueTargets=testLabels,
        modelProbabilities=modelProbabilities,
        savedPredictions=savedPredictions,
    )

    shapValues, shapExplanation = computeShapExplanation(
        model=model,
        transformedFeatures=transformedFeatures,
        transformedFeatureNames=transformedFeatureNames,
        backgroundSize=int(args.backgroundSize),
        kernelSamples=int(args.kernelSamples),
        randomSeed=randomSeed,
        backgroundFeatures=backgroundFeatures,
        backgroundLabels=backgroundLabels,
    )

    aggregatedShapValues, variableNames, variableToIndices = aggregateShapByVariable(
        shapValues,
        transformedFeatureNames,
    )
    groupedShapExplanation = buildGroupedShapExplanation(
        shapExplanation=shapExplanation,
        rawFeatureFrame=rawFeatureFrame,
        transformedFeatures=transformedFeatures,
        transformedFeatureNames=transformedFeatureNames,
        aggregatedShapValues=aggregatedShapValues,
        variableNames=variableNames,
        variableToIndices=variableToIndices,
    )
    transformedFeatureImportance = buildImportanceFrame(
        names=transformedFeatureNames,
        values=shapValues,
        nameColumn="feature",
    )
    variableImportance = buildImportanceFrame(
        names=variableNames,
        values=aggregatedShapValues,
        nameColumn="variable",
    )

    selectedRecords = buildWaterfallSelectionFrame(alignedPredictions)
    topVariableCount = max(1, int(args.topVariableCount))

    outputDir = Path(args.outputRoot) / modelType
    plotsDir = outputDir / "plots"
    tablesAndTextsDir = outputDir / "tables-and-texts"
    plotsDir.mkdir(parents=True, exist_ok=True)
    tablesAndTextsDir.mkdir(parents=True, exist_ok=True)

    saveBeeswarmPlot(
        groupedShapExplanation,
        plotsDir / "shap_beeswarm_all_features.svg",
        maxDisplay=topVariableCount,
    )
    saveHeatmapPlot(groupedShapExplanation, plotsDir / "shap_heatmap_all_features.svg")

    topVariables = variableImportance["variable"].head(topVariableCount).tolist()
    saveLoessPlots(
        rawFeatureFrame=rawFeatureFrame,
        variableNames=variableNames,
        aggregatedShapValues=aggregatedShapValues,
        topVariables=topVariables,
        outputDir=plotsDir,
        randomSeed=randomSeed,
    )
    saveInteractionScatterPlots(
        groupedShapExplanation,
        topVariables=variableImportance["variable"].head(5).tolist(),
        outputDir=plotsDir / "interaction_scatter",
    )
    saveWaterfallPlots(groupedShapExplanation, selectedRecords, plotsDir)

    transformedFeatureImportance.to_excel(
        tablesAndTextsDir / "shap_importance_transformed_features.xlsx",
        index=False,
    )
    variableImportance.to_excel(
        tablesAndTextsDir / "shap_importance_variables.xlsx",
        index=False,
    )
    selectedRecords.to_excel(
        tablesAndTextsDir / "selected_waterfall_patients.xlsx",
        index=False,
    )

    groupedShapValueFrame = pd.DataFrame(aggregatedShapValues, columns=variableNames)
    groupedShapValueFrame.insert(0, "patient_record_idx", patientRecordIdx)
    groupedShapValueFrame.insert(1, "true_target", testLabels.astype(int))
    groupedShapValueFrame.insert(
        2,
        "predicted_test_probability",
        alignedPredictions["predicted_test_probability"],
    )
    groupedShapValueFrame.to_excel(tablesAndTextsDir / "shap_values.xlsx", index=False)

    transformedShapValueFrame = pd.DataFrame(shapValues, columns=transformedFeatureNames)
    transformedShapValueFrame.insert(0, "patient_record_idx", patientRecordIdx)
    transformedShapValueFrame.insert(1, "true_target", testLabels.astype(int))
    transformedShapValueFrame.insert(
        2,
        "predicted_test_probability",
        alignedPredictions["predicted_test_probability"],
    )
    transformedShapValueFrame.to_excel(
        tablesAndTextsDir / "shap_values_transformed_features.xlsx",
        index=False,
    )

    writeSummaryFile(
        outputPath=tablesAndTextsDir / "xai_summary.txt",
        modelType=modelType,
        predictionPath=predictionPath,
        metadataPath=metadataPath,
        modelArtifactPath=modelArtifactPath,
        testDataPath=testDataPath,
        backgroundDataPath=backgroundDataPath,
        topVariableImportance=variableImportance.head(topVariableCount),
        selectedRecords=selectedRecords,
        alignedPredictions=alignedPredictions,
        kernelSamples=int(args.kernelSamples),
        backgroundSize=int(args.backgroundSize),
        backgroundAvailableRows=int(backgroundFeatures.shape[0]),
        randomSeed=randomSeed,
        transformedFeatureCount=len(transformedFeatureNames),
        groupedVariableCount=len(variableNames),
    )

    print(f"XAI outputs written to: {outputDir.resolve()}")


def main() -> None:
    args = parseArgs()
    runXai(args)


if __name__ == "__main__":
    main()
