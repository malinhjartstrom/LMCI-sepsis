#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import shap

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.foundation_adapters import (
    FoundationProbabilityAdapter,
    buildFoundationModelAdapter,
    loadFoundationDatasets,
    normalizeFoundationModelType,
)
from preprocessing.model_preprocessing import FIXED_RANDOM_SEED, resolveRandomSeed
from xai.run_xai import (
    alignSavedPredictions,
    buildWaterfallSelectionFrame,
    loadSavedPredictions,
    saveHeatmapPlot,
    saveLoessPlots,
    saveWaterfallPlots,
)
from xai.shap_common import (
    buildImportanceFrame,
    chooseStratifiedBackgroundIndices,
    saveBeeswarmPlot,
    saveInteractionScatterPlots,
)

DEFAULT_INFO_PATH = Path("info.json")
DEFAULT_EVALUATION_ROOT = Path("evaluation")
DEFAULT_OUTPUT_ROOT = Path("xai")
DEFAULT_MODEL_TYPE = "tabiclv2"
DEFAULT_TOP_VARIABLE_COUNT = 20
DEFAULT_TABPFN_SHAP_BUDGET = 256
DEFAULT_TABPFN_BACKGROUND_SIZE = 100


@dataclass
class FoundationShapInput:
    encodedTrainingFrame: pd.DataFrame
    encodedTestFrame: pd.DataFrame
    displayTestFrame: pd.DataFrame
    featureColumns: List[str]
    categoricalLevels: Dict[str, List[object]]
    categoricalColumns: List[str]


class FoundationShapBridgeModel:
    def __init__(
        self,
        foundationModel: FoundationProbabilityAdapter,
        shapInput: FoundationShapInput,
    ) -> None:
        self.foundationModel = foundationModel
        self.shapInput = shapInput
        self.featureColumns = shapInput.featureColumns
        self.classes_ = np.asarray([0, 1], dtype=int)
        self.modelFamily = f"{foundationModel.modelFamily}_native_shap_bridge"

    def decodeFeatureMatrix(self, featureMatrix: object) -> pd.DataFrame:
        matrix = np.asarray(featureMatrix, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.featureColumns):
            raise ValueError(
                "Native SHAP bridge received an unexpected feature matrix shape. "
                f"Received {matrix.shape}, expected (_, {len(self.featureColumns)})."
            )

        decoded = pd.DataFrame(index=np.arange(matrix.shape[0]))
        categoricalSet = set(self.shapInput.categoricalColumns)
        for columnIndex, column in enumerate(self.featureColumns):
            values = matrix[:, columnIndex]
            if column not in categoricalSet:
                decoded[column] = values
                continue

            levels = self.shapInput.categoricalLevels[column]
            decodedValues: List[object] = []
            for value in values:
                if not np.isfinite(value):
                    decodedValues.append(np.nan)
                    continue
                roundedCode = int(np.rint(value))
                if roundedCode < 0 or roundedCode >= len(levels):
                    decodedValues.append(np.nan)
                else:
                    decodedValues.append(levels[roundedCode])
            decoded[column] = pd.Series(decodedValues, dtype="category")

        return decoded.loc[:, self.featureColumns]

    def predictProba(self, featureMatrix: object) -> np.ndarray:
        decodedFrame = self.decodeFeatureMatrix(featureMatrix)
        return self.foundationModel.predictProba(decodedFrame)

    def predict_proba(self, featureMatrix: object) -> np.ndarray:
        positiveProbabilities = self.predictProba(featureMatrix)
        return np.column_stack([1.0 - positiveProbabilities, positiveProbabilities])

    def predict(self, featureMatrix: object) -> np.ndarray:
        return (self.predictProba(featureMatrix) >= 0.5).astype(int)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run native SHAP XAI for a tabular foundation model.")
    parser.add_argument("--info", type=Path, default=DEFAULT_INFO_PATH, help="Path to info.json.")
    parser.add_argument(
        "--evaluationRoot",
        type=Path,
        default=DEFAULT_EVALUATION_ROOT,
        help="Root directory for foundation evaluation artifacts.",
    )
    parser.add_argument(
        "--outputRoot",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory for foundation XAI outputs.",
    )
    parser.add_argument(
        "--modelType",
        type=str,
        default=DEFAULT_MODEL_TYPE,
        help="Foundation model type: real_tabpfn, tabpfn_wide, or tabiclv2.",
    )
    parser.add_argument(
        "--topVariableCount",
        type=int,
        default=DEFAULT_TOP_VARIABLE_COUNT,
        help="Number of highest-importance variables used for LOESS plots and beeswarm display.",
    )
    parser.add_argument(
        "--tabpfnShapBudget",
        type=int,
        default=DEFAULT_TABPFN_SHAP_BUDGET,
        help="Native shapiq budget per explained row for Real-TABPFN and TABPFN-Wide.",
    )
    parser.add_argument(
        "--backgroundSize",
        type=int,
        default=DEFAULT_TABPFN_BACKGROUND_SIZE,
        help="Training-background rows sampled for TabPFN native imputation SHAP.",
    )
    parser.add_argument(
        "--tabpfnShapImputer",
        type=str,
        default="baseline",
        help="Native shapiq imputer for Real-TABPFN and TABPFN-Wide.",
    )
    parser.add_argument(
        "--allowAutoDownload",
        action="store_true",
        help="Allow a foundation backend to download a missing checkpoint when that backend supports it.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional inference device override, for example cuda or cpu. Omit for backend default.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=FIXED_RANDOM_SEED,
        help=f"Random seed (fixed by project rules to {FIXED_RANDOM_SEED}).",
    )
    return parser.parse_args()


def resolvePredictionPath(evaluationRoot: Path, modelType: str) -> Path:
    predictionPath = evaluationRoot / modelType / "test_predictions.xlsx"
    if not predictionPath.exists():
        raise FileNotFoundError(
            "Cannot run foundation XAI because predicted test probabilities are missing. "
            f"Expected: `{predictionPath}`. Run `foundation_evaluate --modelType {modelType}` first."
        )
    return predictionPath


def buildCategoricalLevels(trainingSeries: pd.Series, testSeries: pd.Series) -> List[object]:
    combined = pd.concat([trainingSeries, testSeries], ignore_index=True)
    nonMissing = combined.loc[combined.notna()]
    if nonMissing.empty:
        return ["MISSING"]
    levelFrame = pd.DataFrame({"value": nonMissing.astype(object)})
    levelFrame["sortKey"] = levelFrame["value"].map(lambda value: str(value))
    levels: List[object] = []
    seen = set()
    for _, row in levelFrame.sort_values("sortKey").iterrows():
        key = str(row["value"])
        if key in seen:
            continue
        seen.add(key)
        levels.append(row["value"])
    return levels or ["MISSING"]


def shouldEncodeAsCategorical(
    column: str,
    trainingSeries: pd.Series,
    testSeries: pd.Series,
    configuredCategoricalColumns: List[str],
) -> bool:
    if column in set(configuredCategoricalColumns):
        return True
    combined = pd.concat([trainingSeries, testSeries], ignore_index=True)
    if (
        pd.api.types.is_bool_dtype(combined)
        or pd.api.types.is_object_dtype(combined)
        or isinstance(combined.dtype, pd.CategoricalDtype)
    ):
        return True
    numericValues = pd.to_numeric(combined, errors="coerce")
    return int(numericValues.notna().sum()) < int(combined.notna().sum())


def encodeFoundationShapInput(
    trainingFeatures: pd.DataFrame,
    testFeatures: pd.DataFrame,
    featureColumns: List[str],
    configuredCategoricalColumns: List[str],
) -> FoundationShapInput:
    encodedTraining = pd.DataFrame(index=trainingFeatures.index)
    encodedTest = pd.DataFrame(index=testFeatures.index)
    displayTest = pd.DataFrame(index=testFeatures.index)
    categoricalLevels: Dict[str, List[object]] = {}
    categoricalColumns: List[str] = []

    for column in featureColumns:
        trainSeries = trainingFeatures[column]
        testSeries = testFeatures[column]
        displayTest[column] = testSeries.astype(object)
        if shouldEncodeAsCategorical(column, trainSeries, testSeries, configuredCategoricalColumns):
            print("Encoding categorical column for SHAP:", column)
            levels = buildCategoricalLevels(trainSeries, testSeries)
            levelLookup = {str(level): float(index) for index, level in enumerate(levels)}
            encodedTraining[column] = trainSeries.astype(object).map(lambda value: np.nan if pd.isna(value) else levelLookup.get(str(value), np.nan))
            encodedTest[column] = testSeries.astype(object).map(lambda value: np.nan if pd.isna(value) else levelLookup.get(str(value), np.nan))
            categoricalLevels[column] = levels
            categoricalColumns.append(column)
            print("Categorical levels for column '{}': {}".format(column, levels))
            continue

        encodedTraining[column] = pd.to_numeric(trainSeries, errors="coerce").astype(float)
        encodedTest[column] = pd.to_numeric(testSeries, errors="coerce").astype(float)
        
    ###
    print("Categorical variables casted to category/object")
    print(categoricalColumns)
    print("--------------------------------------------")
    ###

    return FoundationShapInput(
        encodedTrainingFrame=encodedTraining.loc[:, featureColumns],
        encodedTestFrame=encodedTest.loc[:, featureColumns],
        displayTestFrame=displayTest.loc[:, featureColumns],
        featureColumns=featureColumns,
        categoricalLevels=categoricalLevels,
        categoricalColumns=categoricalColumns,
    )


def subsetTabpfnBackground(
    shapInput: FoundationShapInput,
    trainingLabels: np.ndarray,
    backgroundSize: int,
    randomSeed: int,
) -> pd.DataFrame:
    backgroundCount = min(max(1, int(backgroundSize)), len(shapInput.encodedTrainingFrame))
    indices = chooseStratifiedBackgroundIndices(
        labels=np.asarray(trainingLabels).astype(int),
        sampleCount=backgroundCount,
        randomSeed=randomSeed,
    )
    return shapInput.encodedTrainingFrame.iloc[indices].reset_index(drop=True)


def coercePositiveClassExplanation(
    rawExplanation: shap.Explanation,
    shapInput: FoundationShapInput,
) -> shap.Explanation:
    values = np.asarray(rawExplanation.values, dtype=float)
    baseValuesRaw = np.asarray(rawExplanation.base_values, dtype=float)

    if values.ndim == 3:
        if values.shape[2] < 2:
            values = values[:, :, 0]
        else:
            values = values[:, :, 1]
        if baseValuesRaw.ndim == 2 and baseValuesRaw.shape[1] >= 2:
            baseValues = baseValuesRaw[:, 1]
        elif baseValuesRaw.ndim == 1 and baseValuesRaw.shape[0] >= 2 and baseValuesRaw.shape[0] != values.shape[0]:
            baseValues = np.full(values.shape[0], float(baseValuesRaw[1]), dtype=float)
        else:
            baseValues = np.asarray(baseValuesRaw).reshape(-1)
    elif values.ndim == 2:
        baseValues = np.asarray(baseValuesRaw).reshape(-1)
    else:
        raise ValueError(f"Unexpected native SHAP value shape: {values.shape}.")

    if baseValues.size == 1:
        baseValues = np.full(values.shape[0], float(baseValues[0]), dtype=float)
    if baseValues.size != values.shape[0]:
        raise ValueError(
            "Native SHAP base values do not match explained rows. "
            f"Received {baseValues.size}, expected {values.shape[0]}."
        )

    return shap.Explanation(
        values=values,
        base_values=baseValues.astype(float),
        data=shapInput.encodedTestFrame.to_numpy(dtype=float),
        display_data=shapInput.displayTestFrame.to_numpy(dtype=object),
        feature_names=shapInput.featureColumns,
    )


def computeTabiclNativeShap(
    bridgeModel: FoundationShapBridgeModel,
    shapInput: FoundationShapInput,
) -> Tuple[shap.Explanation, str]:
    try:
        from tabicl.shap import get_shap_values  # type: ignore
    except ImportError as error:
        raise ImportError(
            "`tabicl[shap]` is required for TabICLv2 native SHAP. "
            "Install it in the sepsis-linux environment before running foundation_xai."
        ) from error
    rawExplanation = get_shap_values(
        estimator=bridgeModel,
        X_test=shapInput.encodedTestFrame,
        attribute_names=shapInput.featureColumns,
    )
    return coercePositiveClassExplanation(rawExplanation, shapInput), "tabicl.shap.get_shap_values"


def computeTabpfnNativeShap(
    bridgeModel: FoundationShapBridgeModel,
    shapInput: FoundationShapInput,
    backgroundFrame: pd.DataFrame,
    shapBudget: int,
    shapImputer: str,
) -> Tuple[shap.Explanation, str]:
    try:
        from tabpfn_extensions.interpretability.shap import shapiq_to_shap_explanation  # type: ignore
        from tabpfn_extensions.interpretability.shapiq import get_tabpfn_imputation_explainer  # type: ignore
    except ImportError as error:
        raise ImportError(
            "`tabpfn-extensions` with interpretability support and `shapiq` are required for "
            "Real-TABPFN/TABPFN-Wide native SHAP. Install them in the sepsis-linux environment first."
        ) from error
        
    ###
    print(backgroundFrame)
    print(backgroundFrame.columns)
    
    if "Dopamine" in backgroundFrame.columns.to_list():
      j = backgroundFrame.columns.get_loc("Dopamine")
      jdata = np.asarray(backgroundFrame)
      feature_values = pd.Series(jdata[:, j], name="Dopamine")
              
      print("\n Feature values:")
      print(feature_values)
  
      print("\nOriginal feature dtype:")
      print(feature_values.dtype)
  
      print("\nMissing values:")
      print(pd.isna(feature_values).sum(), "missing out of", len(feature_values))
  
      print("\nUnique values:")
      print(pd.Series(feature_values).value_counts(dropna=False).head(3))
    
    ###

    explainer = get_tabpfn_imputation_explainer(
        model=bridgeModel,
        data=backgroundFrame,
        index="SV",
        max_order=1,
        imputer=str(shapImputer),
        class_index=1,
    )
    rawExplanation = shapiq_to_shap_explanation(
        explainer,
        shapInput.encodedTestFrame,
        budget=int(shapBudget),
        feature_names=shapInput.featureColumns,
    )
    return coercePositiveClassExplanation(rawExplanation, shapInput), "tabpfn_extensions.interpretability.shapiq"


def computeFoundationNativeShap(
    modelType: str,
    foundationModel: FoundationProbabilityAdapter,
    shapInput: FoundationShapInput,
    trainingLabels: np.ndarray,
    args: argparse.Namespace,
    randomSeed: int,
) -> Tuple[shap.Explanation, str, pd.DataFrame, bool]:
    bridgeModel = FoundationShapBridgeModel(foundationModel=foundationModel, shapInput=shapInput)
    backgroundFrame = subsetTabpfnBackground(
        shapInput=shapInput,
        trainingLabels=trainingLabels,
        backgroundSize=int(args.backgroundSize),
        randomSeed=randomSeed,
    )
    if modelType == "tabiclv2":
        shapExplanation, nativeShapProvider = computeTabiclNativeShap(bridgeModel, shapInput)
        return shapExplanation, nativeShapProvider, backgroundFrame, False
    shapExplanation, nativeShapProvider = computeTabpfnNativeShap(
        bridgeModel=bridgeModel,
        shapInput=shapInput,
        backgroundFrame=backgroundFrame,
        shapBudget=int(args.tabpfnShapBudget),
        shapImputer=str(args.tabpfnShapImputer),
    )
    return shapExplanation, nativeShapProvider, backgroundFrame, True


def writeFoundationXaiSummary(
    outputPath: Path,
    modelType: str,
    predictionPath: Path,
    nativeShapProvider: str,
    topVariableImportance: pd.DataFrame,
    selectedRecords: pd.DataFrame,
    alignedPredictions: pd.DataFrame,
    featureCount: int,
    categoricalColumns: List[str],
    omittedFeatureColumns: List[str],
    randomSeed: int,
    args: argparse.Namespace,
    backgroundMatrixPath: Path,
    backgroundRowCount: int,
    backgroundUsedByProvider: bool,
) -> None:
    lines: List[str] = [
        "Foundation Model Explainable AI Summary",
        "=======================================",
        "",
        f"Model type: {modelType}",
        f"Prediction file: {predictionPath}",
        f"Native SHAP provider: {nativeShapProvider}",
        f"Seed: {randomSeed}",
        "SHAP output scale: predicted probability for target class 1",
        "Data handling: raw selected variables; no project preprocessing, no imputation, no standardisation.",
        "Native SHAP bridge: categorical/string variables are represented as reversible codes for masking only, then decoded before model prediction.",
        "Interaction scatter plots: the top 5 variables are plotted as ordered pairs, with each variable colored by each of the other four variables.",
        f"Feature count: {featureCount}",
        f"Omitted configured feature count: {len(omittedFeatureColumns)}",
        f"Categorical/string bridge columns: {len(categoricalColumns)}",
        f"Top variable count requested: {int(args.topVariableCount)}",
        f"TabPFN native SHAP budget: {int(args.tabpfnShapBudget)}",
        f"TabPFN native SHAP background size: {int(args.backgroundSize)}",
        f"Native SHAP encoded background matrix: {backgroundMatrixPath}",
        f"Native SHAP encoded background rows saved: {int(backgroundRowCount)}",
        (
            "Native SHAP background note: saved matrix was passed to the native SHAP provider."
            if backgroundUsedByProvider
            else "Native SHAP background note: this provider does not accept an explicit background; saved matrix is the stratified encoded training reference sample."
        ),
        "",
        f"Rows explained: {len(alignedPredictions)}",
        (
            "Max |saved probability - model probability| after row alignment: "
            f"{float(alignedPredictions['prediction_difference'].max()):.6f}"
        ),
    ]
    if omittedFeatureColumns:
        lines.extend(["", "Configured variables omitted because they were absent from the raw split files:"])
        lines.extend([f"- {column}" for column in omittedFeatureColumns])
    lines.extend(["", "Top variables by mean |SHAP|:"])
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


def runFoundationXai(args: argparse.Namespace) -> None:
    randomSeed = resolveRandomSeed(args.seed)
    modelType = normalizeFoundationModelType(args.modelType)
    predictionPath = resolvePredictionPath(Path(args.evaluationRoot), modelType)

    bundle = loadFoundationDatasets(infoPath=Path(args.info), randomSeed=randomSeed)
    foundationModel = buildFoundationModelAdapter(
        modelType=modelType,
        infoConfig=bundle.infoConfig,
        featureColumns=bundle.featureColumns,
        categoricalColumns=bundle.categoricalColumns,
        randomSeed=randomSeed,
        allowAutoDownloadOverride=bool(args.allowAutoDownload) if bool(args.allowAutoDownload) else None,
        deviceOverride=args.device,
    )
    foundationModel.fitContext(bundle.trainingFeatures, bundle.trainingLabels)
    modelProbabilities = foundationModel.predictProba(bundle.testFeatures)
    savedPredictions = loadSavedPredictions(predictionPath, bundle.targetColumn)
    alignedPredictions = alignSavedPredictions(
        patientRecordIdx=bundle.patientRecordIds,
        trueTargets=bundle.testLabels,
        modelProbabilities=np.asarray(modelProbabilities, dtype=float),
        savedPredictions=savedPredictions,
    )

    shapInput = encodeFoundationShapInput(
        trainingFeatures=bundle.trainingFeatures,
        testFeatures=bundle.testFeatures,
        featureColumns=bundle.featureColumns,
        configuredCategoricalColumns=bundle.categoricalColumns,
    )
    shapExplanation, nativeShapProvider, encodedBackgroundFrame, backgroundUsedByProvider = computeFoundationNativeShap(
        modelType=modelType,
        foundationModel=foundationModel,
        shapInput=shapInput,
        trainingLabels=bundle.trainingLabels,
        args=args,
        randomSeed=randomSeed,
    )
    shapValues = np.asarray(shapExplanation.values, dtype=float)
    variableImportance = buildImportanceFrame(
        names=bundle.featureColumns,
        values=shapValues,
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
        shapExplanation,
        plotsDir / "shap_beeswarm_all_features.svg",
        maxDisplay=topVariableCount,
    )
    saveHeatmapPlot(shapExplanation, plotsDir / "shap_heatmap_all_features.svg")
    topVariables = variableImportance["variable"].head(topVariableCount).tolist()
    saveLoessPlots(
        rawFeatureFrame=bundle.testFeatures,
        variableNames=bundle.featureColumns,
        aggregatedShapValues=shapValues,
        topVariables=topVariables,
        outputDir=plotsDir,
        randomSeed=randomSeed,
    )
    saveInteractionScatterPlots(
        shapExplanation,
        topVariables=variableImportance["variable"].head(5).tolist(),
        outputDir=plotsDir / "interaction_scatter",
    )
    saveWaterfallPlots(shapExplanation, selectedRecords, plotsDir)

    variableImportance.to_excel(tablesAndTextsDir / "shap_importance_variables.xlsx", index=False)
    variableImportance.rename(columns={"variable": "feature"}).to_excel(
        tablesAndTextsDir / "shap_importance_transformed_features.xlsx",
        index=False,
    )
    selectedRecords.to_excel(tablesAndTextsDir / "selected_waterfall_patients.xlsx", index=False)

    shapValueFrame = pd.DataFrame(shapValues, columns=bundle.featureColumns)
    shapValueFrame.insert(0, "patient_record_idx", bundle.patientRecordIds)
    shapValueFrame.insert(1, "true_target", bundle.testLabels.astype(int))
    shapValueFrame.insert(
        2,
        "predicted_test_probability",
        alignedPredictions["predicted_test_probability"],
    )
    shapValueFrame.to_excel(tablesAndTextsDir / "shap_values.xlsx", index=False)
    shapValueFrame.to_excel(tablesAndTextsDir / "shap_values_transformed_features.xlsx", index=False)

    encodedFeatureFrame = shapInput.encodedTestFrame.copy()
    encodedFeatureFrame.insert(0, "patient_record_idx", bundle.patientRecordIds)
    encodedFeatureFrame.insert(1, "true_target", bundle.testLabels.astype(int))
    encodedFeatureFrame.to_excel(tablesAndTextsDir / "native_shap_encoded_feature_matrix.xlsx", index=False)
    backgroundMatrixPath = tablesAndTextsDir / "native_shap_encoded_background_matrix.xlsx"
    encodedBackgroundFrame.to_excel(backgroundMatrixPath, index=False)

    writeFoundationXaiSummary(
        outputPath=tablesAndTextsDir / "xai_summary.txt",
        modelType=modelType,
        predictionPath=predictionPath,
        nativeShapProvider=nativeShapProvider,
        topVariableImportance=variableImportance.head(topVariableCount),
        selectedRecords=selectedRecords,
        alignedPredictions=alignedPredictions,
        featureCount=len(bundle.featureColumns),
        categoricalColumns=shapInput.categoricalColumns,
        omittedFeatureColumns=bundle.omittedFeatureColumns,
        randomSeed=randomSeed,
        args=args,
        backgroundMatrixPath=backgroundMatrixPath,
        backgroundRowCount=len(encodedBackgroundFrame),
        backgroundUsedByProvider=backgroundUsedByProvider,
    )
    print(f"Foundation XAI outputs written to: {outputDir.resolve()}")


def main() -> None:
    args = parseArgs()
    runFoundationXai(args)


if __name__ == "__main__":
    main()
