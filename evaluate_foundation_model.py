#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluation.evaluate_pretrained_model import (
    calculateBinaryEvaluationMetrics,
    calculateCalibrationInterceptAndSlope,
    computeCalibrationCurveData,
    computeDecisionCurveData,
    computePrecisionRecallCurveData,
    createBootstrapHistogramPlot,
    createCalibrationCurvePlot,
    createDecisionCurvePlot,
    createPrecisionRecallCurvePlot,
    createRocCurvePlot,
    runStratifiedBootstrapEvaluationMetrics,
)
from models._utils import calculatePercentileConfidenceInterval
from models.foundation_adapters import (
    FoundationDatasetBundle,
    buildFoundationModelAdapter,
    loadFoundationDatasets,
    normalizeFoundationModelType,
)
from preprocessing.model_preprocessing import FIXED_RANDOM_SEED, resolveRandomSeed

DEFAULT_INFO_PATH = Path("info.json")
DEFAULT_OUTPUT_ROOT = Path("evaluation")
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_MODEL_TYPE = "tabiclv2"
DEFAULT_BOOTSTRAP_REPETITIONS = 1000


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a tabular foundation model on held-out raw test data.")
    parser.add_argument("--info", type=Path, default=DEFAULT_INFO_PATH, help="Path to info.json.")
    parser.add_argument("--outputRoot", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Root directory for evaluation outputs.")
    parser.add_argument("--resultsRoot", type=Path, default=DEFAULT_RESULTS_ROOT, help="Root directory for metadata outputs.")
    parser.add_argument(
        "--modelType",
        type=str,
        default=DEFAULT_MODEL_TYPE,
        help="Foundation model type: real_tabpfn, tabpfn_wide, or tabiclv2.",
    )
    parser.add_argument(
        "--bootstrapRepetitions",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPETITIONS,
        help="Number of stratified bootstrap repetitions for test AUC, AUPRC, and Brier score CIs.",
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


def makeJsonSafe(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): makeJsonSafe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [makeJsonSafe(item) for item in value]
    return value


def saveFoundationShapFeatureMatrix(
    outputDir: Path,
    bundle: FoundationDatasetBundle,
    testProbabilities: np.ndarray,
) -> None:
    featureMatrix = bundle.testFeatures.copy()
    featureMatrix.insert(0, "patient_record_idx", bundle.patientRecordIds)
    featureMatrix.insert(1, "true_target", bundle.testLabels.astype(int))
    featureMatrix.insert(2, "predicted_test_probability", np.asarray(testProbabilities, dtype=float))
    featureMatrix.to_csv(outputDir / "shap_feature_matrix.csv", index=False)
    featureMatrix.to_excel(outputDir / "shap_feature_matrix.xlsx", index=False)
    (outputDir / "shap_feature_names.txt").write_text("\n".join(bundle.featureColumns), encoding="utf-8")


def writeFoundationMetadata(
    metadataPath: Path,
    modelType: str,
    modelFamily: str,
    bundle: FoundationDatasetBundle,
    settings: Dict[str, object],
    randomSeed: int,
    bootstrapRepetitions: int,
) -> None:
    payload = {
        "modelType": modelType,
        "modelFamily": modelFamily,
        "foundationModel": True,
        "trainingMode": "in_context_only_no_finetuning",
        "preprocessing": "none_project_preprocessing_or_imputation",
        "targetColumn": bundle.targetColumn,
        "featureColumns": bundle.featureColumns,
        "categoricalColumns": bundle.categoricalColumns,
        "omittedConfiguredFeatureColumns": bundle.omittedFeatureColumns,
        "trainingDataPath": str(bundle.trainingPath),
        "testDataPath": str(bundle.testPath),
        "sourceNote": bundle.sourceNote,
        "trainingRows": int(len(bundle.trainingLabels)),
        "testRows": int(len(bundle.testLabels)),
        "settings": makeJsonSafe(settings),
        "seed": int(randomSeed),
        "bootstrapRepetitions": int(bootstrapRepetitions),
    }
    metadataPath.parent.mkdir(parents=True, exist_ok=True)
    metadataPath.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def writeFoundationEvaluationSummary(
    outputPath: Path,
    modelType: str,
    metadataPath: Path,
    bundle: FoundationDatasetBundle,
    testAuc: float,
    testAuprc: float,
    testBrierScore: float,
    calibrationSummary: Dict[str, float | int | str],
    bootstrapMetricFrame: pd.DataFrame,
    randomSeed: int,
) -> None:
    aucCiLower, aucCiUpper = calculatePercentileConfidenceInterval(bootstrapMetricFrame["test_auc"].to_numpy(dtype=float))
    auprcCiLower, auprcCiUpper = calculatePercentileConfidenceInterval(bootstrapMetricFrame["test_auprc"].to_numpy(dtype=float))
    brierCiLower, brierCiUpper = calculatePercentileConfidenceInterval(bootstrapMetricFrame["test_brier_score"].to_numpy(dtype=float))
    calibrationInterceptValues = bootstrapMetricFrame["calibration_intercept"].to_numpy(dtype=float)
    calibrationSlopeValues = bootstrapMetricFrame["calibration_slope"].to_numpy(dtype=float)
    calibrationInterceptCiLower, calibrationInterceptCiUpper = calculatePercentileConfidenceInterval(calibrationInterceptValues)
    calibrationSlopeCiLower, calibrationSlopeCiUpper = calculatePercentileConfidenceInterval(calibrationSlopeValues)
    finiteCalibrationInterceptCount = int(np.isfinite(calibrationInterceptValues).sum())
    finiteCalibrationSlopeCount = int(np.isfinite(calibrationSlopeValues).sum())
    lines: List[str] = [
        "Foundation Model Test Evaluation",
        "================================",
        "",
        f"Model type: {modelType}",
        f"Model metadata: {metadataPath}",
        f"Training data: {bundle.trainingPath}",
        f"Test data: {bundle.testPath}",
        f"Data source note: {bundle.sourceNote}",
        f"Seed: {randomSeed}",
        "",
        "Foundation model handling: no project preprocessing, no project imputation, no finetuning.",
        "The model backend handles supported missing values, categorical values, and scaling internally.",
        "",
        f"Target column: {bundle.targetColumn}",
        f"Feature count: {len(bundle.featureColumns)}",
        f"Omitted configured feature count: {len(bundle.omittedFeatureColumns)}",
        f"Rows evaluated: {len(bundle.testLabels)}",
        f"Positives: {int((bundle.testLabels == 1).sum())}",
        f"Negatives: {int((bundle.testLabels == 0).sum())}",
        "",
        f"Test AUC (point estimate): {testAuc:.6f}",
        f"Test AUC 95% CI (stratified bootstrap): [{float(aucCiLower):.6f}, {float(aucCiUpper):.6f}]",
        f"Test AUPRC (point estimate): {testAuprc:.6f}",
        f"Test AUPRC 95% CI (stratified bootstrap): [{float(auprcCiLower):.6f}, {float(auprcCiUpper):.6f}]",
        f"Test Brier score (point estimate): {testBrierScore:.6f}",
        f"Test Brier score 95% CI (stratified bootstrap): [{float(brierCiLower):.6f}, {float(brierCiUpper):.6f}]",
        f"Calibration intercept: {float(calibrationSummary['calibration_intercept']):.6f}",
        f"Calibration intercept 95% CI (stratified bootstrap): [{float(calibrationInterceptCiLower):.6f}, {float(calibrationInterceptCiUpper):.6f}]",
        f"Calibration slope: {float(calibrationSummary['calibration_slope']):.6f}",
        f"Calibration slope 95% CI (stratified bootstrap): [{float(calibrationSlopeCiLower):.6f}, {float(calibrationSlopeCiUpper):.6f}]",
        f"Calibration model method: {calibrationSummary['calibration_method']}",
        f"Calibration model status: {calibrationSummary['calibration_status']}",
        "",
        f"Bootstrap repetitions: {len(bootstrapMetricFrame)}",
        f"Bootstrap finite calibration intercept estimates: {finiteCalibrationInterceptCount}/{len(bootstrapMetricFrame)}",
        f"Bootstrap finite calibration slope estimates: {finiteCalibrationSlopeCount}/{len(bootstrapMetricFrame)}",
        f"Bootstrap mean test AUC: {float(bootstrapMetricFrame['test_auc'].mean()):.6f}",
        f"Bootstrap mean test AUPRC: {float(bootstrapMetricFrame['test_auprc'].mean()):.6f}",
        f"Bootstrap mean test Brier score: {float(bootstrapMetricFrame['test_brier_score'].mean()):.6f}",
    ]
    if bundle.omittedFeatureColumns:
        lines.extend(["", "Configured variables omitted because they were absent from the raw split files:"])
        lines.extend([f"- {column}" for column in bundle.omittedFeatureColumns])
    lines.extend(["", "Individual bootstrap metric values:"])
    for _, row in bootstrapMetricFrame.iterrows():
        lines.append(
            f"- {int(row['bootstrap_iteration'])}: "
            f"AUC={float(row['test_auc']):.6f}, "
            f"AUPRC={float(row['test_auprc']):.6f}, "
            f"Brier={float(row['test_brier_score']):.6f}, "
            f"CalibrationIntercept={float(row['calibration_intercept']):.6f}, "
            f"CalibrationSlope={float(row['calibration_slope']):.6f}, "
            f"CalibrationStatus={row['calibration_status']}"
        )
    outputPath.write_text("\n".join(lines), encoding="utf-8")


def runFoundationEvaluation(args: argparse.Namespace) -> None:
    randomSeed = resolveRandomSeed(args.seed)
    modelType = normalizeFoundationModelType(args.modelType)
    bootstrapRepetitions = int(args.bootstrapRepetitions)
    if bootstrapRepetitions < 1:
        raise ValueError("`bootstrapRepetitions` must be at least 1.")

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
    testProbabilities = foundationModel.predictProba(bundle.testFeatures)

    metricValues = calculateBinaryEvaluationMetrics(bundle.testLabels, testProbabilities)
    testAuc = metricValues["test_auc"]
    testAuprc = metricValues["test_auprc"]
    testBrierScore = metricValues["test_brier_score"]
    bootstrapMetricFrame = runStratifiedBootstrapEvaluationMetrics(
        trueLabels=bundle.testLabels,
        scoreValues=testProbabilities,
        repetitionCount=bootstrapRepetitions,
        randomSeed=randomSeed,
    )

    outputDir = Path(args.outputRoot) / modelType
    outputDir.mkdir(parents=True, exist_ok=True)
    resultsDir = Path(args.resultsRoot) / modelType
    resultsDir.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame(
        {
            "patient_record_idx": bundle.patientRecordIds,
            "predicted_test_probability": np.asarray(testProbabilities, dtype=float),
            "true_target": bundle.testLabels.astype(int),
        }
    )
    predictions.to_csv(outputDir / "test_predictions.csv", index=False)
    predictions.to_excel(outputDir / "test_predictions.xlsx", index=False)

    bootstrapAucValues = bootstrapMetricFrame["test_auc"].to_numpy(dtype=float)
    bootstrapFrame = bootstrapMetricFrame.loc[:, ["bootstrap_iteration", "test_auc"]].copy()
    bootstrapFrame.to_csv(outputDir / "test_auc_bootstrap_values.csv", index=False)
    bootstrapFrame.to_excel(outputDir / "test_auc_bootstrap_values.xlsx", index=False)
    bootstrapMetricFrame.to_csv(outputDir / "test_metric_bootstrap_values.csv", index=False)
    bootstrapMetricFrame.to_excel(outputDir / "test_metric_bootstrap_values.xlsx", index=False)

    decisionCurveData = computeDecisionCurveData(bundle.testLabels, testProbabilities)
    decisionCurveData.to_csv(outputDir / "decision_curve_data.csv", index=False)
    decisionCurveData.to_excel(outputDir / "decision_curve_data.xlsx", index=False)
    precisionRecallCurveData = computePrecisionRecallCurveData(bundle.testLabels, testProbabilities)
    precisionRecallCurveData.to_csv(outputDir / "precision_recall_curve_data.csv", index=False)
    precisionRecallCurveData.to_excel(outputDir / "precision_recall_curve_data.xlsx", index=False)
    calibrationCurveData = computeCalibrationCurveData(bundle.testLabels, testProbabilities)
    calibrationCurveData.to_csv(outputDir / "calibration_curve_data.csv", index=False)
    calibrationCurveData.to_excel(outputDir / "calibration_curve_data.xlsx", index=False)
    calibrationSummary = calculateCalibrationInterceptAndSlope(bundle.testLabels, testProbabilities)
    calibrationInterceptCiLower, calibrationInterceptCiUpper = calculatePercentileConfidenceInterval(
        bootstrapMetricFrame["calibration_intercept"].to_numpy(dtype=float)
    )
    calibrationSlopeCiLower, calibrationSlopeCiUpper = calculatePercentileConfidenceInterval(
        bootstrapMetricFrame["calibration_slope"].to_numpy(dtype=float)
    )
    calibrationSummaryFrame = pd.DataFrame(
        [
            {
                **calibrationSummary,
                "calibration_intercept_ci_lower": calibrationInterceptCiLower,
                "calibration_intercept_ci_upper": calibrationInterceptCiUpper,
                "calibration_slope_ci_lower": calibrationSlopeCiLower,
                "calibration_slope_ci_upper": calibrationSlopeCiUpper,
            }
        ]
    )
    calibrationSummaryFrame.to_csv(outputDir / "calibration_model_summary.csv", index=False)
    calibrationSummaryFrame.to_excel(outputDir / "calibration_model_summary.xlsx", index=False)

    createRocCurvePlot(bundle.testLabels, testProbabilities, testAuc, outputDir / "test_roc_curve.svg")
    createBootstrapHistogramPlot(bootstrapAucValues, outputDir / "test_auc_bootstrap_histogram.svg")
    createDecisionCurvePlot(decisionCurveData, outputDir / "test_decision_curve.svg")
    createPrecisionRecallCurvePlot(
        precisionRecallCurveData=precisionRecallCurveData,
        positiveClassPrevalence=float(np.mean(bundle.testLabels.astype(int))),
        auprcValue=testAuprc,
        outputPath=outputDir / "test_precision_recall_curve.svg",
    )
    createCalibrationCurvePlot(calibrationCurveData, outputDir / "test_calibration_curve.svg")

    saveFoundationShapFeatureMatrix(outputDir, bundle, testProbabilities)
    metadataPath = outputDir / "foundation_model_metadata.json"
    writeFoundationMetadata(
        metadataPath=metadataPath,
        modelType=modelType,
        modelFamily=foundationModel.modelFamily,
        bundle=bundle,
        settings=foundationModel.settings,
        randomSeed=randomSeed,
        bootstrapRepetitions=bootstrapRepetitions,
    )
    writeFoundationMetadata(
        metadataPath=resultsDir / "foundation_model_metadata.json",
        modelType=modelType,
        modelFamily=foundationModel.modelFamily,
        bundle=bundle,
        settings=foundationModel.settings,
        randomSeed=randomSeed,
        bootstrapRepetitions=bootstrapRepetitions,
    )
    writeFoundationEvaluationSummary(
        outputPath=outputDir / "test_auc_summary.txt",
        modelType=modelType,
        metadataPath=metadataPath,
        bundle=bundle,
        testAuc=float(testAuc),
        testAuprc=float(testAuprc),
        testBrierScore=float(testBrierScore),
        calibrationSummary=calibrationSummary,
        bootstrapMetricFrame=bootstrapMetricFrame,
        randomSeed=randomSeed,
    )
    print(f"Foundation evaluation outputs written to: {outputDir.resolve()}")


def main() -> None:
    args = parseArgs()
    runFoundationEvaluation(args)


if __name__ == "__main__":
    main()
