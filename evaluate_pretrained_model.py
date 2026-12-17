#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_curve

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models._utils import calculatePercentileConfidenceInterval, calculateRocAuc
from models.train_mlp import MlpClassifier, createHyperParameterConfigFromDict
from preprocessing.model_preprocessing import (
    DEFAULT_TARGET,
    FIXED_RANDOM_SEED,
    loadPreprocessedDatasetForModel,
    loadInfoConfig,
    resolveRandomSeed,
)

DEFAULT_INFO_PATH = Path("info.json")
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_OUTPUT_ROOT = Path("evaluation")
DEFAULT_MODEL_TYPE = "mlp"
DEFAULT_BOOTSTRAP_REPETITIONS = 1000
DEFAULT_DECISION_CURVE_THRESHOLD_COUNT = 99
DEFAULT_CALIBRATION_BIN_COUNT = 10
CALIBRATION_LOGIT_EPSILON = 1e-6


class XgboostProbabilityModel:
    def __init__(self, rawModel: object, inputSize: int) -> None:
        self.rawModel = rawModel
        self.inputSize = int(inputSize)
        self.modelFamily = "xgboost"

    def predictProba(self, featureMatrix: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(self.rawModel.predict_proba(featureMatrix), dtype=float)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
        return probabilities.reshape(-1)


class LogisticRegressionProbabilityModel:
    def __init__(self, rawModel: object, inputSize: int, modelFamily: str) -> None:
        self.rawModel = rawModel
        self.inputSize = int(inputSize)
        self.modelFamily = str(modelFamily)

    def predictProba(self, featureMatrix: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(self.rawModel.predict_proba(featureMatrix), dtype=float)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
        return probabilities.reshape(-1)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a pretrained model on held-out test data.")
    parser.add_argument("--info", type=Path, default=DEFAULT_INFO_PATH, help="Path to info.json.")
    parser.add_argument("--resultsRoot", type=Path, default=DEFAULT_RESULTS_ROOT, help="Root directory for model outputs.")
    parser.add_argument("--outputRoot", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Root directory for evaluation outputs.")
    parser.add_argument(
        "--modelType",
        type=str,
        default=DEFAULT_MODEL_TYPE,
        help="Model type subfolder name under results/ to evaluate (for example: mlp, xgboost).",
    )
    parser.add_argument(
        "--bootstrapRepetitions",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPETITIONS,
        help="Number of stratified bootstrap repetitions for test AUC, AUPRC, and Brier score CIs.",
    )
    parser.add_argument(
        "--recalibration",
        action="store_true",
        help="Apply prior-prevalence recalibration to held-out test probabilities and write recalibrated outputs.",
    )
    parser.add_argument(
        "--trainPrevalence",
        type=float,
        default=None,
        help="Endpoint prevalence that the original model probabilities are calibrated to; required with --recalibration.",
    )
    parser.add_argument(
        "--testPrevalence",
        type=float,
        default=None,
        help="Endpoint prevalence to recalibrate predictions to; required with --recalibration.",
    )
    parser.add_argument("--useXai", action="store_true", help="Enable explainable AI outputs (permutation importance).")
    parser.add_argument(
        "--seed",
        type=int,
        default=FIXED_RANDOM_SEED,
        help=f"Random seed (fixed by project rules to {FIXED_RANDOM_SEED}).",
    )
    return parser.parse_args()


def resolveModelDirectory(resultsRoot: Path, modelType: str) -> Path:
    modelDir = resultsRoot / modelType
    if not modelDir.exists():
        raise FileNotFoundError(
            f"Could not find model directory `{modelDir}`. "
            f"Check --modelType or train the model first."
        )
    return modelDir


def resolveModelArtifactPaths(modelDir: Path) -> Tuple[Path, Path]:
    metadataCandidates = sorted(modelDir.glob("*_metadata.json"))
    if not metadataCandidates:
        raise FileNotFoundError(
            f"Could not find metadata in `{modelDir}`. Expected a file like `*_metadata.json`."
        )

    preferredMetadataNames = [
        "mlp_metadata.json",
        "xgboost_metadata.json",
        "unregularised_logistic_regression_metadata.json",
        "unregularized_logistic_regression_metadata.json",
        "regularised_logistic_regression_metadata.json",
        "regularized_logistic_regression_metadata.json",
    ]
    metadataPath = metadataCandidates[0]
    for preferredName in preferredMetadataNames:
        preferredPath = modelDir / preferredName
        if preferredPath.exists():
            metadataPath = preferredPath
            break

    metadata = json.loads(metadataPath.read_text(encoding="utf-8"))
    modelArtifactFile = metadata.get("modelArtifactFile")
    if isinstance(modelArtifactFile, str) and modelArtifactFile.strip():
        artifactPath = modelDir / modelArtifactFile.strip()
        if artifactPath.exists():
            return metadataPath, artifactPath

    metadataPrefix = metadataPath.stem.replace("_metadata", "")
    preferredCandidates = [
        modelDir / f"{metadataPrefix}_weights.npz",
        modelDir / f"{metadataPrefix}_model.json",
        modelDir / f"{metadataPrefix}_model.ubj",
        modelDir / f"{metadataPrefix}_model.pkl",
        modelDir / f"{metadataPrefix}_model.pickle",
    ]
    for candidate in preferredCandidates:
        if candidate.exists():
            return metadataPath, candidate

    fallbackCandidates = (
        sorted(modelDir.glob("*_weights.npz"))
        + sorted(modelDir.glob("*_model.json"))
        + sorted(modelDir.glob("*_model.ubj"))
        + sorted(modelDir.glob("*_model.pkl"))
        + sorted(modelDir.glob("*_model.pickle"))
    )
    if fallbackCandidates:
        return metadataPath, fallbackCandidates[0]

    raise FileNotFoundError(
        "Could not find model artifact in "
        f"`{modelDir}`. Expected `*_weights.npz`, `*_model.json`, `*_model.ubj`, `*_model.pkl`, or `*_model.pickle`."
    )


def buildCompleteMlpHyperParameterDict(rawParameters: Dict[str, object]) -> Dict[str, object]:
    defaults: Dict[str, object] = {
        "hiddenLayerCount": 1,
        "hiddenUnits": 16,
        "activationFunction": "relu",
        "learningRate": 1e-3,
        "batchSize": 32,
        "dropoutRate": 0.0,
        "l2Penalty": 0.0,
    }
    merged = defaults.copy()
    for key in defaults:
        if key in rawParameters:
            merged[key] = rawParameters[key]
    return merged


def sortLayerKeys(payloadKeys: List[str], prefix: str) -> List[str]:
    matching = [key for key in payloadKeys if key.startswith(prefix)]
    return sorted(matching, key=lambda value: int(value.split("_")[-1]))


def inferModelFamily(metadata: Dict[str, object], modelArtifactPath: Path) -> str:
    metadataFamily = metadata.get("modelFamily")
    if isinstance(metadataFamily, str) and metadataFamily.strip():
        return metadataFamily.strip().lower()

    suffix = modelArtifactPath.suffix.lower()
    if suffix == ".npz":
        return "mlp"
    if suffix in {".json", ".ubj"}:
        return "xgboost"
    if suffix in {".pkl", ".pickle"}:
        return "unregularised_logistic_regression"
    return "mlp"


def loadPretrainedModel(
    metadata: Dict[str, object],
    modelArtifactPath: Path,
    randomSeed: int,
    expectedInputSize: int,
) -> object:
    modelFamily = inferModelFamily(metadata, modelArtifactPath)

    if modelFamily == "mlp":
        rawHyperParameters = metadata.get("bestHyperParameters", {})
        if not isinstance(rawHyperParameters, dict):
            rawHyperParameters = {}
        completeHyperParameters = buildCompleteMlpHyperParameterDict(rawHyperParameters)
        hyperParameterConfig = createHyperParameterConfigFromDict(completeHyperParameters)

        with np.load(modelArtifactPath) as weightPayload:
            payloadKeys = list(weightPayload.keys())
            weightKeys = sortLayerKeys(payloadKeys, "weightMatrix_")
            biasKeys = sortLayerKeys(payloadKeys, "biasVector_")

            if not weightKeys or not biasKeys:
                raise ValueError(f"Weights file `{modelArtifactPath}` is missing required layer tensors.")
            if len(weightKeys) != len(biasKeys):
                raise ValueError(f"Weights file `{modelArtifactPath}` has mismatched weight/bias layers.")

            weightMatrices = [weightPayload[key] for key in weightKeys]
            biasVectors = [weightPayload[key] for key in biasKeys]

        inputSize = int(weightMatrices[0].shape[0])
        model = MlpClassifier(
            inputSize=inputSize,
            hyperParameterConfig=hyperParameterConfig,
            maxEpochs=1,
            patience=1,
            randomSeed=randomSeed,
        )
        model.loadWeights({"weightMatrices": weightMatrices, "biasVectors": biasVectors})
        setattr(model, "modelFamily", "mlp")
        return model

    if modelFamily == "xgboost":
        try:
            import xgboost as xgb  # type: ignore
        except ImportError as error:
            raise ImportError(
                "xgboost is required to evaluate this model type but is not installed."
            ) from error

        rawModel = xgb.XGBClassifier(objective="binary:logistic")
        rawModel.load_model(str(modelArtifactPath))

        if expectedInputSize > 0:
            inputSize = int(expectedInputSize)
        elif hasattr(rawModel, "n_features_in_"):
            inputSize = int(rawModel.n_features_in_)
        else:
            raise ValueError("Could not determine expected feature count for loaded XGBoost model.")

        return XgboostProbabilityModel(rawModel=rawModel, inputSize=inputSize)

    if modelFamily in {
        "unregularised_logistic_regression",
        "unregularized_logistic_regression",
        "regularised_logistic_regression",
        "regularized_logistic_regression",
    }:
        with modelArtifactPath.open("rb") as artifactFile:
            rawModel = pickle.load(artifactFile)

        if not hasattr(rawModel, "predict_proba"):
            raise ValueError(
                "Loaded logistic regression artifact does not expose `predict_proba`."
            )

        if expectedInputSize > 0:
            inputSize = int(expectedInputSize)
        elif hasattr(rawModel, "n_features_in_"):
            inputSize = int(rawModel.n_features_in_)
        elif hasattr(rawModel, "coef_"):
            inputSize = int(np.asarray(rawModel.coef_).shape[-1])
        else:
            raise ValueError("Could not determine expected feature count for loaded logistic regression model.")

        return LogisticRegressionProbabilityModel(
            rawModel=rawModel,
            inputSize=inputSize,
            modelFamily=modelFamily,
        )

    raise ValueError(f"Unsupported model family `{modelFamily}`.")


def saveFigureWithPdf(fig, outputPath: Path, **savefigKwargs) -> None:
    outputPath = Path(outputPath)
    fig.savefig(outputPath, **savefigKwargs)

    axisTitles = []
    for axis in fig.axes:
        titlesByLocation = {location: axis.get_title(loc=location) for location in ("left", "center", "right")}
        axisTitles.append((axis, titlesByLocation))
        for location in titlesByLocation:
            axis.set_title("", loc=location)

    figureTitle = getattr(fig, "_suptitle", None)
    figureTitleText = figureTitle.get_text() if figureTitle is not None else None
    if figureTitle is not None:
        figureTitle.set_text("")

    pdfKwargs = dict(savefigKwargs)
    pdfKwargs["format"] = "pdf"
    try:
        fig.savefig(outputPath.with_suffix(".pdf"), **pdfKwargs)
    finally:
        for axis, titlesByLocation in axisTitles:
            for location, titleText in titlesByLocation.items():
                axis.set_title(titleText, loc=location)
        if figureTitle is not None:
            figureTitle.set_text(figureTitleText)


def createRocCurvePlot(trueLabels: np.ndarray, scoreValues: np.ndarray, aucValue: float, outputPath: Path) -> None:
    fpr, tpr, _ = roc_curve(trueLabels.astype(int), scoreValues.astype(float))

    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    axis.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {aucValue:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color="#777777", label="Chance")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Held-out Test ROC Curve")
    axis.grid(alpha=0.3)
    axis.legend(loc="lower right")
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def createBootstrapHistogramPlot(bootstrapAucValues: np.ndarray, outputPath: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    axis.hist(bootstrapAucValues, bins=20, alpha=0.85, color="#4c78a8", edgecolor="white")
    axis.set_xlabel("Bootstrap test AUC")
    axis.set_ylabel("Count")
    axis.set_title("Bootstrap Distribution of Held-out Test AUC")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def calculateBinaryEvaluationMetrics(trueLabels: np.ndarray, scoreValues: np.ndarray) -> Dict[str, float]:
    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)
    return {
        "test_auc": float(calculateRocAuc(labels, scores)),
        "test_auprc": float(average_precision_score(labels, scores)),
        "test_brier_score": float(brier_score_loss(labels, scores)),
    }


def runStratifiedBootstrapEvaluationMetrics(
    trueLabels: np.ndarray,
    scoreValues: np.ndarray,
    repetitionCount: int,
    randomSeed: int,
) -> pd.DataFrame:
    if int(repetitionCount) < 1:
        raise ValueError("`repetitionCount` must be at least 1.")

    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("Label and score arrays must have the same length for bootstrap evaluation.")

    positiveIndices = np.where(labels == 1)[0]
    negativeIndices = np.where(labels == 0)[0]
    if len(positiveIndices) == 0 or len(negativeIndices) == 0:
        raise ValueError("Stratified bootstrap requires both outcome classes.")

    rng = np.random.default_rng(resolveRandomSeed(randomSeed))
    rows: List[Dict[str, float | int | str]] = []
    for bootstrapIteration in range(1, int(repetitionCount) + 1):
        sampledPositive = rng.choice(positiveIndices, size=len(positiveIndices), replace=True)
        sampledNegative = rng.choice(negativeIndices, size=len(negativeIndices), replace=True)
        sampledIndices = np.concatenate([sampledPositive, sampledNegative])
        rng.shuffle(sampledIndices)

        metricValues = calculateBinaryEvaluationMetrics(
            trueLabels=labels[sampledIndices],
            scoreValues=scores[sampledIndices],
        )
        calibrationValues = calculateCalibrationInterceptAndSlope(
            trueLabels=labels[sampledIndices],
            scoreValues=scores[sampledIndices],
        )
        rows.append(
            {
                "bootstrap_iteration": int(bootstrapIteration),
                **metricValues,
                **calibrationValues,
            }
        )

    return pd.DataFrame(rows)


def validatePrevalenceValue(rawValue: object, argumentName: str) -> float:
    if rawValue is None:
        raise ValueError(f"`{argumentName}` is required when `--recalibration` is used.")
    prevalence = float(rawValue)
    if not np.isfinite(prevalence) or prevalence <= 0.0 or prevalence >= 1.0:
        raise ValueError(f"`{argumentName}` must be a finite value strictly between 0 and 1.")
    return prevalence


def resolveRecalibrationConfig(args: argparse.Namespace) -> Tuple[bool, float, float]:
    if not bool(args.recalibration):
        if args.trainPrevalence is not None or args.testPrevalence is not None:
            raise ValueError("`--trainPrevalence` and `--testPrevalence` can only be used together with `--recalibration`.")
        return False, float("nan"), float("nan")

    trainPrevalence = validatePrevalenceValue(args.trainPrevalence, "trainPrevalence")
    testPrevalence = validatePrevalenceValue(args.testPrevalence, "testPrevalence")
    return True, trainPrevalence, testPrevalence


def recalibratePredictionsToPrior(
    scoreValues: np.ndarray,
    trainPrevalence: float,
    testPrevalence: float,
) -> np.ndarray:
    sourcePrevalence = validatePrevalenceValue(trainPrevalence, "trainPrevalence")
    targetPrevalence = validatePrevalenceValue(testPrevalence, "testPrevalence")
    scores = np.asarray(scoreValues, dtype=float)
    if np.any(~np.isfinite(scores)):
        raise ValueError("Cannot recalibrate predictions because non-finite probabilities were found.")

    clippedScores = np.clip(scores, 0.0, 1.0)
    alpha = clippedScores * targetPrevalence / sourcePrevalence
    beta = (1.0 - clippedScores) * (1.0 - targetPrevalence) / (1.0 - sourcePrevalence)
    denominator = alpha + beta
    if np.any(denominator <= 0.0) or np.any(~np.isfinite(denominator)):
        raise ValueError("Prior recalibration produced invalid probability denominators.")
    return np.asarray(alpha / denominator, dtype=float)


def computePrecisionRecallCurveData(trueLabels: np.ndarray, scoreValues: np.ndarray) -> pd.DataFrame:
    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)
    precisionValues, recallValues, thresholdValues = precision_recall_curve(labels, scores)

    thresholdSeries = np.full(shape=precisionValues.shape, fill_value=np.nan, dtype=float)
    thresholdSeries[: len(thresholdValues)] = thresholdValues

    return pd.DataFrame(
        {
            "threshold": thresholdSeries,
            "precision": precisionValues,
            "recall": recallValues,
        }
    )


def createPrecisionRecallCurvePlot(
    precisionRecallCurveData: pd.DataFrame,
    positiveClassPrevalence: float,
    auprcValue: float,
    outputPath: Path,
) -> None:
    if precisionRecallCurveData.empty:
        raise ValueError("Precision-recall curve data is empty.")

    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    axis.plot(
        precisionRecallCurveData["recall"],
        precisionRecallCurveData["precision"],
        linewidth=2,
        label=f"PR (AUPRC = {auprcValue:.3f})",
    )
    axis.axhline(
        y=float(positiveClassPrevalence),
        linestyle="--",
        linewidth=1.2,
        color="#777777",
        label=f"Prevalence = {positiveClassPrevalence:.3f}",
    )
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Held-out Test Precision-Recall Curve")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def computeCalibrationCurveData(
    trueLabels: np.ndarray,
    scoreValues: np.ndarray,
    binCount: int = DEFAULT_CALIBRATION_BIN_COUNT,
) -> pd.DataFrame:
    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("Label and score arrays must have the same length for calibration analysis.")

    validMask = np.isfinite(scores)
    labels = labels[validMask]
    scores = np.clip(scores[validMask], 0.0, 1.0)
    if len(labels) == 0:
        raise ValueError("Calibration analysis requires at least one finite prediction.")

    sortedIndices = np.argsort(scores, kind="mergesort")
    splitCount = min(max(1, int(binCount)), len(sortedIndices))
    rows: List[Dict[str, float | int]] = []
    for binIndex, binIndices in enumerate(np.array_split(sortedIndices, splitCount), start=1):
        if len(binIndices) == 0:
            continue
        binLabels = labels[binIndices]
        binScores = scores[binIndices]
        positiveCount = int((binLabels == 1).sum())
        sampleCount = int(len(binLabels))
        rows.append(
            {
                "bin_index": int(binIndex),
                "bin_lower_probability": float(np.min(binScores)),
                "bin_upper_probability": float(np.max(binScores)),
                "mean_predicted_probability": float(np.mean(binScores)),
                "observed_event_rate": float(positiveCount / sampleCount),
                "sample_count": sampleCount,
                "positive_count": positiveCount,
                "negative_count": int(sampleCount - positiveCount),
            }
        )

    return pd.DataFrame(rows)


def createCalibrationCurvePlot(calibrationCurveData: pd.DataFrame, outputPath: Path) -> None:
    if calibrationCurveData.empty:
        raise ValueError("Calibration curve data is empty.")

    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1.2, color="#777777", label="Perfect calibration")
    axis.plot(
        calibrationCurveData["mean_predicted_probability"],
        calibrationCurveData["observed_event_rate"],
        marker="o",
        linewidth=2.0,
        label="Model",
    )
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed true sepsis proportion")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Held-out Test Calibration Curve")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def calculateCalibrationInterceptAndSlope(
    trueLabels: np.ndarray,
    scoreValues: np.ndarray,
    epsilon: float = CALIBRATION_LOGIT_EPSILON,
) -> Dict[str, float | int | str]:
    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("Label and score arrays must have the same length for calibration analysis.")

    validMask = np.isfinite(scores)
    labels = labels[validMask]
    scores = scores[validMask]
    if len(labels) == 0:
        return {
            "calibration_intercept": float("nan"),
            "calibration_slope": float("nan"),
            "calibration_status": "failed_no_finite_predictions",
            "calibration_method": "none",
            "calibration_sample_count": 0,
            "calibration_logit_epsilon": float(epsilon),
        }
    if len(np.unique(labels)) < 2:
        return {
            "calibration_intercept": float("nan"),
            "calibration_slope": float("nan"),
            "calibration_status": "failed_single_outcome_class",
            "calibration_method": "none",
            "calibration_sample_count": int(len(labels)),
            "calibration_logit_epsilon": float(epsilon),
        }

    clippedScores = np.clip(scores, float(epsilon), 1.0 - float(epsilon))
    logitScores = np.log(clippedScores / (1.0 - clippedScores))
    if len(np.unique(logitScores)) < 2:
        return {
            "calibration_intercept": float("nan"),
            "calibration_slope": float("nan"),
            "calibration_status": "failed_constant_predictions",
            "calibration_method": "none",
            "calibration_sample_count": int(len(labels)),
            "calibration_logit_epsilon": float(epsilon),
        }

    designMatrix = np.column_stack([np.ones(len(logitScores), dtype=float), logitScores])

    def stableSigmoid(linearPredictor: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(linearPredictor, -709.0, 709.0)))

    def fitFirthCalibration(statusReason: str) -> Dict[str, float | int | str]:
        def firthObjective(parameters: np.ndarray) -> float:
            linearPredictor = designMatrix @ parameters
            fittedProbabilities = stableSigmoid(linearPredictor)
            logLikelihood = float(np.sum(labels * linearPredictor - np.logaddexp(0.0, linearPredictor)))
            weights = fittedProbabilities * (1.0 - fittedProbabilities)
            informationMatrix = designMatrix.T @ (weights[:, None] * designMatrix)
            determinantSign, logDeterminant = np.linalg.slogdet(informationMatrix)
            if determinantSign <= 0 or not np.isfinite(logDeterminant):
                return 1e100
            return float(-(logLikelihood + 0.5 * logDeterminant))

        prevalence = float(np.mean(labels))
        initialIntercept = float(
            np.log(
                np.clip(prevalence, epsilon, 1.0 - epsilon)
                / np.clip(1.0 - prevalence, epsilon, 1.0 - epsilon)
            )
        )
        result = minimize(
            fun=firthObjective,
            x0=np.asarray([initialIntercept, 1.0], dtype=float),
            method="Nelder-Mead",
            options={"maxiter": 10000},
        )
        parameters = np.asarray(result.x, dtype=float)
        status = (
            f"firth_bias_reduced_{statusReason}"
            if bool(result.success) and np.all(np.isfinite(parameters))
            else f"not_converged_firth_bias_reduced_{statusReason}_{str(result.message)}"
        )
        return {
            "calibration_intercept": float(parameters[0]) if parameters.size > 0 else float("nan"),
            "calibration_slope": float(parameters[1]) if parameters.size > 1 else float("nan"),
            "calibration_status": status,
            "calibration_method": "firth_bias_reduced_logistic",
            "calibration_sample_count": int(len(labels)),
            "calibration_logit_epsilon": float(epsilon),
        }

    positiveLogits = logitScores[labels == 1]
    negativeLogits = logitScores[labels == 0]
    completeSeparation = (
        float(np.max(negativeLogits)) < float(np.min(positiveLogits))
        or float(np.max(positiveLogits)) < float(np.min(negativeLogits))
    )
    if completeSeparation:
        return fitFirthCalibration("complete_separation")

    def logisticLossAndGradient(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        intercept, slope = parameters
        linearPredictor = intercept + slope * logitScores
        loss = float(np.sum(np.logaddexp(0.0, linearPredictor) - labels * linearPredictor))
        fittedProbabilities = stableSigmoid(linearPredictor)
        residuals = fittedProbabilities - labels
        gradient = np.asarray(
            [
                float(np.sum(residuals)),
                float(np.sum(residuals * logitScores)),
            ],
            dtype=float,
        )
        return loss, gradient

    prevalence = float(np.mean(labels))
    initialIntercept = float(np.log(np.clip(prevalence, epsilon, 1.0 - epsilon) / np.clip(1.0 - prevalence, epsilon, 1.0 - epsilon)))
    result = minimize(
        fun=lambda parameters: logisticLossAndGradient(parameters)[0],
        x0=np.asarray([initialIntercept, 1.0], dtype=float),
        jac=lambda parameters: logisticLossAndGradient(parameters)[1],
        method="L-BFGS-B",
        options={"maxiter": 1000},
    )
    parameters = np.asarray(result.x, dtype=float)
    if not bool(result.success) or not np.all(np.isfinite(parameters)):
        return fitFirthCalibration("maximum_likelihood_failed")
    if float(np.max(np.abs(parameters))) > 100.0:
        return fitFirthCalibration("unstable_maximum_likelihood")
    return {
        "calibration_intercept": float(parameters[0]) if parameters.size > 0 else float("nan"),
        "calibration_slope": float(parameters[1]) if parameters.size > 1 else float("nan"),
        "calibration_status": "maximum_likelihood_converged",
        "calibration_method": "maximum_likelihood_logistic",
        "calibration_sample_count": int(len(labels)),
        "calibration_logit_epsilon": float(epsilon),
    }


def computeDecisionCurveData(
    trueLabels: np.ndarray,
    scoreValues: np.ndarray,
    thresholdCount: int = DEFAULT_DECISION_CURVE_THRESHOLD_COUNT,
) -> pd.DataFrame:
    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)
    if len(labels) == 0:
        raise ValueError("Decision curve analysis requires at least one test sample.")

    thresholdCount = max(3, int(thresholdCount))
    thresholdValues = np.linspace(0.01, 0.99, thresholdCount)
    sampleCount = float(len(labels))
    prevalence = float((labels == 1).sum()) / sampleCount

    rows: List[Dict[str, float]] = []
    for threshold in thresholdValues:
        odds = float(threshold / (1.0 - threshold))
        predictedPositive = scores >= threshold
        truePositiveCount = float(((predictedPositive) & (labels == 1)).sum())
        falsePositiveCount = float(((predictedPositive) & (labels == 0)).sum())

        netBenefitModel = (truePositiveCount / sampleCount) - (falsePositiveCount / sampleCount) * odds
        netBenefitTreatAll = prevalence - (1.0 - prevalence) * odds
        rows.append(
            {
                "thresholdProbability": float(threshold),
                "netBenefitModel": float(netBenefitModel),
                "netBenefitTreatAll": float(netBenefitTreatAll),
                "netBenefitTreatNone": 0.0,
                "truePositiveCount": float(truePositiveCount),
                "falsePositiveCount": float(falsePositiveCount),
            }
        )

    return pd.DataFrame(rows)


def createDecisionCurvePlot(decisionCurveData: pd.DataFrame, outputPath: Path) -> None:
    if decisionCurveData.empty:
        return

    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    axis.plot(
        decisionCurveData["thresholdProbability"],
        decisionCurveData["netBenefitModel"],
        linewidth=2.0,
        label="Model",
    )
    axis.plot(
        decisionCurveData["thresholdProbability"],
        decisionCurveData["netBenefitTreatAll"],
        linewidth=1.8,
        linestyle="--",
        label="Treat all",
    )
    axis.plot(
        decisionCurveData["thresholdProbability"],
        decisionCurveData["netBenefitTreatNone"],
        linewidth=1.8,
        linestyle=":",
        label="Treat none",
    )
    axis.axhline(0.0, color="#888888", linewidth=0.8, alpha=0.5)
    axis.set_xlabel("Threshold probability")
    axis.set_ylabel("Net benefit")
    axis.set_ylim(-0.15, 1.15)
    axis.set_title("Decision Curve Analysis on Held-out Test Data")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def computePermutationImportance(
    model: object,
    featureMatrix: np.ndarray,
    trueLabels: np.ndarray,
    transformedFeatureNames: List[str],
    baselineAuc: float,
    randomSeed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(randomSeed)

    rows: List[Dict[str, float | str]] = []
    for featureIndex, featureName in enumerate(transformedFeatureNames):
        permutedMatrix = featureMatrix.copy()
        permutedMatrix[:, featureIndex] = rng.permutation(permutedMatrix[:, featureIndex])
        permutedAuc = calculateRocAuc(trueLabels, model.predictProba(permutedMatrix))
        rows.append(
            {
                "feature": featureName,
                "permutedAuc": float(permutedAuc),
                "aucDrop": float(baselineAuc - permutedAuc),
            }
        )

    return pd.DataFrame(rows).sort_values("aucDrop", ascending=False).reset_index(drop=True)


def createPermutationImportancePlot(permutationImportance: pd.DataFrame, outputPath: Path, topCount: int = 20) -> None:
    if permutationImportance.empty:
        return

    topFrame = permutationImportance.head(int(topCount)).iloc[::-1]

    fig, axis = plt.subplots(figsize=(9, max(4, 0.4 * len(topFrame))))
    axis.barh(topFrame["feature"], topFrame["aucDrop"], color="#f58518")
    axis.set_xlabel("AUC drop after permutation")
    axis.set_ylabel("Feature")
    axis.set_title("Permutation Importance on Held-out Test Data")
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def writeEvaluationSummary(
    outputPath: Path,
    modelType: str,
    metadataPath: Path,
    modelArtifactPath: Path,
    testDataPath: Path,
    dataSourceNote: str,
    targetColumn: str,
    sampleCount: int,
    positiveCount: int,
    negativeCount: int,
    testAuc: float,
    testAuprc: float,
    testBrierScore: float,
    calibrationSummary: Dict[str, float | int | str],
    bootstrapMetricFrame: pd.DataFrame,
    seed: int,
    useXai: bool,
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
        "Pretrained Model Test Evaluation",
        "===============================",
        "",
        f"Model type: {modelType}",
        f"Model metadata: {metadataPath}",
        f"Model artifact: {modelArtifactPath}",
        f"Test data: {testDataPath}",
        f"Test data source note: {dataSourceNote}",
        f"Seed: {seed}",
        f"XAI enabled: {useXai}",
        "",
        f"Target column: {targetColumn}",
        f"Rows evaluated: {sampleCount}",
        f"Positives: {positiveCount}",
        f"Negatives: {negativeCount}",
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
        "",
        "Individual bootstrap metric values:",
    ]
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


def writeRecalibratedEvaluationSummary(
    outputPath: Path,
    trainPrevalence: float,
    testPrevalence: float,
    trueLabels: np.ndarray,
    originalMetricValues: Dict[str, float],
    recalibratedMetricValues: Dict[str, float],
    calibrationSummary: Dict[str, float | int | str],
    bootstrapMetricFrame: pd.DataFrame,
) -> None:
    labels = np.asarray(trueLabels).astype(int)
    recalibratedBrierCiLower, recalibratedBrierCiUpper = calculatePercentileConfidenceInterval(
        bootstrapMetricFrame["test_brier_score"].to_numpy(dtype=float)
    )
    calibrationInterceptValues = bootstrapMetricFrame["calibration_intercept"].to_numpy(dtype=float)
    calibrationSlopeValues = bootstrapMetricFrame["calibration_slope"].to_numpy(dtype=float)
    calibrationInterceptCiLower, calibrationInterceptCiUpper = calculatePercentileConfidenceInterval(calibrationInterceptValues)
    calibrationSlopeCiLower, calibrationSlopeCiUpper = calculatePercentileConfidenceInterval(calibrationSlopeValues)
    finiteCalibrationInterceptCount = int(np.isfinite(calibrationInterceptValues).sum())
    finiteCalibrationSlopeCount = int(np.isfinite(calibrationSlopeValues).sum())
    lines: List[str] = [
        "Prior-Recalibrated Test Evaluation",
        "==================================",
        "",
        f"Train/source prevalence: {float(trainPrevalence):.11f}",
        f"Target/test prevalence: {float(testPrevalence):.11f}",
        (
            "Recalibration formula: p_new = "
            "(p * target_prevalence / source_prevalence) / "
            "((p * target_prevalence / source_prevalence) + "
            "((1 - p) * (1 - target_prevalence) / (1 - source_prevalence)))"
        ),
        "",
        f"Rows evaluated: {len(labels)}",
        f"Positives: {int((labels == 1).sum())}",
        f"Negatives: {int((labels == 0).sum())}",
        f"Observed test prevalence in evaluated rows: {float(np.mean(labels)):.6f}",
        "",
        f"Original test AUC: {float(originalMetricValues['test_auc']):.6f}",
        f"Recalibrated test AUC: {float(recalibratedMetricValues['test_auc']):.6f}",
        f"Original test AUPRC: {float(originalMetricValues['test_auprc']):.6f}",
        f"Recalibrated test AUPRC: {float(recalibratedMetricValues['test_auprc']):.6f}",
        f"Original test Brier score: {float(originalMetricValues['test_brier_score']):.6f}",
        f"Recalibrated test Brier score: {float(recalibratedMetricValues['test_brier_score']):.6f}",
        f"Recalibrated test Brier score 95% CI (stratified bootstrap): [{float(recalibratedBrierCiLower):.6f}, {float(recalibratedBrierCiUpper):.6f}]",
        "",
        f"Recalibrated calibration intercept: {float(calibrationSummary['calibration_intercept']):.6f}",
        f"Recalibrated calibration intercept 95% CI (stratified bootstrap): [{float(calibrationInterceptCiLower):.6f}, {float(calibrationInterceptCiUpper):.6f}]",
        f"Recalibrated calibration slope: {float(calibrationSummary['calibration_slope']):.6f}",
        f"Recalibrated calibration slope 95% CI (stratified bootstrap): [{float(calibrationSlopeCiLower):.6f}, {float(calibrationSlopeCiUpper):.6f}]",
        f"Recalibrated calibration model method: {calibrationSummary['calibration_method']}",
        f"Recalibrated calibration model status: {calibrationSummary['calibration_status']}",
        f"Bootstrap repetitions: {len(bootstrapMetricFrame)}",
        f"Bootstrap finite recalibrated calibration intercept estimates: {finiteCalibrationInterceptCount}/{len(bootstrapMetricFrame)}",
        f"Bootstrap finite recalibrated calibration slope estimates: {finiteCalibrationSlopeCount}/{len(bootstrapMetricFrame)}",
        "",
        "The recalibration is monotonic, so ranking-based ROC/AUC and AUPRC should not materially change.",
        "Decision-curve analysis, Brier score, and calibration outputs are recomputed from the recalibrated probabilities.",
    ]
    outputPath.write_text("\n".join(lines), encoding="utf-8")


def saveRecalibratedEvaluationOutputs(
    outputDir: Path,
    patientRecordIdx: np.ndarray,
    trueLabels: np.ndarray,
    originalProbabilities: np.ndarray,
    originalMetricValues: Dict[str, float],
    trainPrevalence: float,
    testPrevalence: float,
    bootstrapRepetitions: int,
    randomSeed: int,
) -> None:
    recalibratedDir = outputDir / "recalibrated"
    recalibratedDir.mkdir(parents=True, exist_ok=True)
    recalibratedProbabilities = recalibratePredictionsToPrior(
        scoreValues=originalProbabilities,
        trainPrevalence=trainPrevalence,
        testPrevalence=testPrevalence,
    )

    predictions = pd.DataFrame(
        {
            "patient_record_idx": patientRecordIdx,
            "predicted_test_probability": np.asarray(originalProbabilities, dtype=float),
            "recalibrated_test_probability": recalibratedProbabilities,
            "true_target": np.asarray(trueLabels).astype(int),
            "train_prevalence": float(trainPrevalence),
            "test_prevalence": float(testPrevalence),
        }
    )
    predictions.to_csv(recalibratedDir / "test_predictions.csv", index=False)
    predictions.to_excel(recalibratedDir / "test_predictions.xlsx", index=False)

    recalibratedMetricValues = calculateBinaryEvaluationMetrics(trueLabels, recalibratedProbabilities)
    bootstrapMetricFrame = runStratifiedBootstrapEvaluationMetrics(
        trueLabels=trueLabels,
        scoreValues=recalibratedProbabilities,
        repetitionCount=int(bootstrapRepetitions),
        randomSeed=randomSeed,
    )
    recalibratedBrierCiLower, recalibratedBrierCiUpper = calculatePercentileConfidenceInterval(
        bootstrapMetricFrame["test_brier_score"].to_numpy(dtype=float)
    )
    calibrationInterceptCiLower, calibrationInterceptCiUpper = calculatePercentileConfidenceInterval(
        bootstrapMetricFrame["calibration_intercept"].to_numpy(dtype=float)
    )
    calibrationSlopeCiLower, calibrationSlopeCiUpper = calculatePercentileConfidenceInterval(
        bootstrapMetricFrame["calibration_slope"].to_numpy(dtype=float)
    )
    bootstrapMetricFrame.to_csv(recalibratedDir / "recalibrated_metric_bootstrap_values.csv", index=False)
    bootstrapMetricFrame.to_excel(recalibratedDir / "recalibrated_metric_bootstrap_values.xlsx", index=False)
    calibrationSummary = calculateCalibrationInterceptAndSlope(trueLabels=trueLabels, scoreValues=recalibratedProbabilities)
    metricSummaryFrame = pd.DataFrame(
        [
            {
                "metric": "test_auc",
                "original_value": originalMetricValues["test_auc"],
                "recalibrated_value": recalibratedMetricValues["test_auc"],
                "recalibrated_ci_lower": np.nan,
                "recalibrated_ci_upper": np.nan,
            },
            {
                "metric": "test_auprc",
                "original_value": originalMetricValues["test_auprc"],
                "recalibrated_value": recalibratedMetricValues["test_auprc"],
                "recalibrated_ci_lower": np.nan,
                "recalibrated_ci_upper": np.nan,
            },
            {
                "metric": "test_brier_score",
                "original_value": originalMetricValues["test_brier_score"],
                "recalibrated_value": recalibratedMetricValues["test_brier_score"],
                "recalibrated_ci_lower": recalibratedBrierCiLower,
                "recalibrated_ci_upper": recalibratedBrierCiUpper,
            },
            {
                "metric": "calibration_intercept",
                "original_value": np.nan,
                "recalibrated_value": calibrationSummary["calibration_intercept"],
                "recalibrated_ci_lower": calibrationInterceptCiLower,
                "recalibrated_ci_upper": calibrationInterceptCiUpper,
            },
            {
                "metric": "calibration_slope",
                "original_value": np.nan,
                "recalibrated_value": calibrationSummary["calibration_slope"],
                "recalibrated_ci_lower": calibrationSlopeCiLower,
                "recalibrated_ci_upper": calibrationSlopeCiUpper,
            },
        ]
    )
    metricSummaryFrame.to_csv(recalibratedDir / "recalibrated_metric_summary.csv", index=False)
    metricSummaryFrame.to_excel(recalibratedDir / "recalibrated_metric_summary.xlsx", index=False)

    decisionCurveData = computeDecisionCurveData(trueLabels=trueLabels, scoreValues=recalibratedProbabilities)
    decisionCurveData.to_csv(recalibratedDir / "decision_curve_data.csv", index=False)
    decisionCurveData.to_excel(recalibratedDir / "decision_curve_data.xlsx", index=False)
    createDecisionCurvePlot(decisionCurveData, recalibratedDir / "test_decision_curve.svg")

    calibrationCurveData = computeCalibrationCurveData(trueLabels=trueLabels, scoreValues=recalibratedProbabilities)
    calibrationCurveData.to_csv(recalibratedDir / "calibration_curve_data.csv", index=False)
    calibrationCurveData.to_excel(recalibratedDir / "calibration_curve_data.xlsx", index=False)
    createCalibrationCurvePlot(calibrationCurveData, recalibratedDir / "test_calibration_curve.svg")

    calibrationSummaryWithCi = {
        **calibrationSummary,
        "calibration_intercept_ci_lower": calibrationInterceptCiLower,
        "calibration_intercept_ci_upper": calibrationInterceptCiUpper,
        "calibration_slope_ci_lower": calibrationSlopeCiLower,
        "calibration_slope_ci_upper": calibrationSlopeCiUpper,
    }
    calibrationSummaryFrame = pd.DataFrame([calibrationSummaryWithCi])
    calibrationSummaryFrame.to_csv(recalibratedDir / "calibration_model_summary.csv", index=False)
    calibrationSummaryFrame.to_excel(recalibratedDir / "calibration_model_summary.xlsx", index=False)

    writeRecalibratedEvaluationSummary(
        outputPath=recalibratedDir / "recalibration_summary.txt",
        trainPrevalence=trainPrevalence,
        testPrevalence=testPrevalence,
        trueLabels=trueLabels,
        originalMetricValues=originalMetricValues,
        recalibratedMetricValues=recalibratedMetricValues,
        calibrationSummary=calibrationSummary,
        bootstrapMetricFrame=bootstrapMetricFrame,
    )


def persistShapArtifacts(
    outputDir: Path,
    metadataPath: Path,
    modelArtifactPath: Path,
    transformedFeatureMatrix: np.ndarray,
    transformedFeatureNames: List[str],
) -> None:
    copiedMetadataPath = outputDir / "shap_model_metadata.json"
    shutil.copy2(metadataPath, copiedMetadataPath)

    artifactSuffix = modelArtifactPath.suffix.lower()
    copiedArtifactPath = outputDir / f"shap_model_artifact{artifactSuffix}"
    shutil.copy2(modelArtifactPath, copiedArtifactPath)

    np.save(outputDir / "shap_feature_matrix.npy", transformedFeatureMatrix)

    featureMatrixFrame = pd.DataFrame(transformedFeatureMatrix, columns=transformedFeatureNames)
    featureMatrixFrame.to_excel(outputDir / "shap_feature_matrix.xlsx", index=False)

    (outputDir / "shap_feature_names.txt").write_text("\n".join(transformedFeatureNames), encoding="utf-8")


def runEvaluation(args: argparse.Namespace) -> None:
    randomSeed = resolveRandomSeed(args.seed)
    recalibrationEnabled, trainPrevalence, testPrevalence = resolveRecalibrationConfig(args)
    modelType = str(args.modelType).strip()
    if not modelType:
        raise ValueError("`modelType` cannot be empty.")

    resultsRoot = Path(args.resultsRoot)
    outputRoot = Path(args.outputRoot)
    modelDir = resolveModelDirectory(resultsRoot, modelType)

    metadataPath, modelArtifactPath = resolveModelArtifactPaths(modelDir)
    metadata = json.loads(metadataPath.read_text(encoding="utf-8"))

    preprocessingParameters = metadata.get("preprocessingParameters")
    if not isinstance(preprocessingParameters, dict):
        raise ValueError("Model metadata does not contain `preprocessingParameters`.")

    targetColumn = str(metadata.get("targetColumn", DEFAULT_TARGET))
    expectedFeatureNames = [
        value for value in metadata.get("transformedFeatureNames", []) if isinstance(value, str)
    ]

    infoConfig = loadInfoConfig(args.info)
    if "target" in infoConfig:
        targetColumn = str(infoConfig.get("target") or targetColumn).strip() or targetColumn
    transformedTestFeatures, transformedFeatureNames, testLabels, patientRecordIdx, testDataPath = loadPreprocessedDatasetForModel(
        modelType=modelType,
        datasetRole="test",
        targetColumn=targetColumn,
        preprocessingRoot=ROOT_DIR / "preprocessing",
    )
    dataSourceNote = (
        "Loaded preprocessed and imputed held-out test dataset from "
        f"`{testDataPath}`."
    )
    if expectedFeatureNames and transformedFeatureNames != expectedFeatureNames:
        raise ValueError(
            "Persisted preprocessed test feature layout does not match saved model metadata. "
            "Regenerate preprocessing and retrain the model."
        )

    model = loadPretrainedModel(
        metadata=metadata,
        modelArtifactPath=modelArtifactPath,
        randomSeed=randomSeed,
        expectedInputSize=len(expectedFeatureNames),
    )
    if transformedTestFeatures.shape[1] != int(model.inputSize):
        raise ValueError(
            f"Input feature count mismatch. Model expects {model.inputSize}, "
            f"but transformed test data has {transformedTestFeatures.shape[1]}."
        )

    testProbabilities = model.predictProba(transformedTestFeatures)
    metricValues = calculateBinaryEvaluationMetrics(testLabels, testProbabilities)
    testAuc = metricValues["test_auc"]
    testAuprc = metricValues["test_auprc"]
    testBrierScore = metricValues["test_brier_score"]

    bootstrapMetricFrame = runStratifiedBootstrapEvaluationMetrics(
        trueLabels=testLabels,
        scoreValues=testProbabilities,
        repetitionCount=int(args.bootstrapRepetitions),
        randomSeed=randomSeed,
    )

    outputDir = outputRoot / modelType
    outputDir.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame(
        {
            "patient_record_idx": patientRecordIdx,
            "predicted_test_probability": testProbabilities,
            "true_target": testLabels,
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

    decisionCurveData = computeDecisionCurveData(
        trueLabels=testLabels,
        scoreValues=testProbabilities,
    )
    decisionCurveData.to_csv(outputDir / "decision_curve_data.csv", index=False)
    decisionCurveData.to_excel(outputDir / "decision_curve_data.xlsx", index=False)
    precisionRecallCurveData = computePrecisionRecallCurveData(
        trueLabels=testLabels,
        scoreValues=testProbabilities,
    )
    precisionRecallCurveData.to_csv(outputDir / "precision_recall_curve_data.csv", index=False)
    precisionRecallCurveData.to_excel(outputDir / "precision_recall_curve_data.xlsx", index=False)
    calibrationCurveData = computeCalibrationCurveData(
        trueLabels=testLabels,
        scoreValues=testProbabilities,
    )
    calibrationCurveData.to_csv(outputDir / "calibration_curve_data.csv", index=False)
    calibrationCurveData.to_excel(outputDir / "calibration_curve_data.xlsx", index=False)
    calibrationSummary = calculateCalibrationInterceptAndSlope(
        trueLabels=testLabels,
        scoreValues=testProbabilities,
    )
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

    createRocCurvePlot(testLabels, testProbabilities, testAuc, outputDir / "test_roc_curve.svg")
    createBootstrapHistogramPlot(bootstrapAucValues, outputDir / "test_auc_bootstrap_histogram.svg")
    createDecisionCurvePlot(decisionCurveData, outputDir / "test_decision_curve.svg")
    createPrecisionRecallCurvePlot(
        precisionRecallCurveData=precisionRecallCurveData,
        positiveClassPrevalence=float(np.mean(testLabels.astype(int))),
        auprcValue=testAuprc,
        outputPath=outputDir / "test_precision_recall_curve.svg",
    )
    createCalibrationCurvePlot(calibrationCurveData, outputDir / "test_calibration_curve.svg")

    if recalibrationEnabled:
        saveRecalibratedEvaluationOutputs(
            outputDir=outputDir,
            patientRecordIdx=patientRecordIdx,
            trueLabels=testLabels,
            originalProbabilities=testProbabilities,
            originalMetricValues=metricValues,
            trainPrevalence=trainPrevalence,
            testPrevalence=testPrevalence,
            bootstrapRepetitions=int(args.bootstrapRepetitions),
            randomSeed=randomSeed,
        )

    persistShapArtifacts(
        outputDir=outputDir,
        metadataPath=metadataPath,
        modelArtifactPath=modelArtifactPath,
        transformedFeatureMatrix=transformedTestFeatures,
        transformedFeatureNames=transformedFeatureNames,
    )

    if args.useXai:
        permutationImportance = computePermutationImportance(
            model=model,
            featureMatrix=transformedTestFeatures,
            trueLabels=testLabels,
            transformedFeatureNames=transformedFeatureNames,
            baselineAuc=float(testAuc),
            randomSeed=randomSeed,
        )
        xaiDir = outputDir / "xai"
        xaiDir.mkdir(parents=True, exist_ok=True)
        permutationImportance.to_csv(xaiDir / "permutation_importance.csv", index=False)
        permutationImportance.to_excel(xaiDir / "permutation_importance.xlsx", index=False)
        createPermutationImportancePlot(
            permutationImportance=permutationImportance,
            outputPath=xaiDir / "permutation_importance.svg",
        )

    writeEvaluationSummary(
        outputPath=outputDir / "test_auc_summary.txt",
        modelType=modelType,
        metadataPath=metadataPath,
        modelArtifactPath=modelArtifactPath,
        testDataPath=testDataPath,
        dataSourceNote=dataSourceNote,
        targetColumn=targetColumn,
        sampleCount=len(testLabels),
        positiveCount=int((testLabels == 1).sum()),
        negativeCount=int((testLabels == 0).sum()),
        testAuc=float(testAuc),
        testAuprc=float(testAuprc),
        testBrierScore=float(testBrierScore),
        calibrationSummary=calibrationSummary,
        bootstrapMetricFrame=bootstrapMetricFrame,
        seed=randomSeed,
        useXai=bool(args.useXai),
    )

    print(f"Evaluation outputs written to: {outputDir.resolve()}")


def main() -> None:
    args = parseArgs()
    runEvaluation(args)


if __name__ == "__main__":
    main()
