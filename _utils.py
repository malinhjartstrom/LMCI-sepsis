#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from preprocessing.model_preprocessing import (
    loadValidatedTrainingAndTestData,
    parseTargetSeries,
    resolveRandomSeed,
    resolveTrainingAndTestPaths,
)

MIN_CLASS_LABELS = (0, 1)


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


def calculateRocAuc(trueLabels: np.ndarray, scoreValues: np.ndarray) -> float:
    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)
    uniqueLabels = np.unique(labels)
    if len(uniqueLabels) < 2:
        return float("nan")

    ranks = stats.rankdata(scores)
    positiveMask = labels == 1
    negativeMask = labels == 0
    positiveCount = int(positiveMask.sum())
    negativeCount = int(negativeMask.sum())
    if positiveCount == 0 or negativeCount == 0:
        return float("nan")

    sumPositiveRanks = float(ranks[positiveMask].sum())
    aucValue = (sumPositiveRanks - positiveCount * (positiveCount + 1) / 2.0) / (positiveCount * negativeCount)
    return float(aucValue)


def runStratifiedBootstrapAuc(
    trueLabels: np.ndarray,
    scoreValues: np.ndarray,
    repetitionCount: int,
    randomSeed: int,
) -> np.ndarray:
    if int(repetitionCount) < 1:
        raise ValueError("`repetitionCount` must be at least 1.")

    labels = np.asarray(trueLabels).astype(int)
    scores = np.asarray(scoreValues).astype(float)

    positiveIndices = np.where(labels == 1)[0]
    negativeIndices = np.where(labels == 0)[0]
    if len(positiveIndices) == 0 or len(negativeIndices) == 0:
        raise ValueError("Stratified bootstrap requires both outcome classes.")

    randomSeed = resolveRandomSeed(randomSeed)
    rng = np.random.default_rng(randomSeed)
    aucValues: List[float] = []

    for _ in range(int(repetitionCount)):
        sampledPositive = rng.choice(positiveIndices, size=len(positiveIndices), replace=True)
        sampledNegative = rng.choice(negativeIndices, size=len(negativeIndices), replace=True)
        sampledIndices = np.concatenate([sampledPositive, sampledNegative])
        rng.shuffle(sampledIndices)
        aucValues.append(float(calculateRocAuc(labels[sampledIndices], scores[sampledIndices])))

    return np.asarray(aucValues, dtype=float)


def runStratifiedBootstrapMeanAucFromFolds(
    foldTrueLabels: List[np.ndarray],
    foldScoreValues: List[np.ndarray],
    repetitionCount: int,
    randomSeed: int,
) -> np.ndarray:
    if int(repetitionCount) < 1:
        raise ValueError("`repetitionCount` must be at least 1.")
    if len(foldTrueLabels) == 0 or len(foldScoreValues) == 0:
        raise ValueError("At least one fold is required for bootstrap CI of mean CV AUC.")
    if len(foldTrueLabels) != len(foldScoreValues):
        raise ValueError("Fold labels and score lists must have the same length.")

    randomSeed = resolveRandomSeed(randomSeed)
    rng = np.random.default_rng(randomSeed)
    aucValues: List[float] = []

    normalizedLabels = [np.asarray(values).astype(int) for values in foldTrueLabels]
    normalizedScores = [np.asarray(values).astype(float) for values in foldScoreValues]

    for foldIndex, (labels, scores) in enumerate(zip(normalizedLabels, normalizedScores)):
        if labels.shape[0] != scores.shape[0]:
            raise ValueError(f"Fold {foldIndex + 1} has mismatched label and score lengths.")
        if int((labels == 1).sum()) == 0 or int((labels == 0).sum()) == 0:
            raise ValueError(f"Fold {foldIndex + 1} lacks one of the outcome classes.")

    for _ in range(int(repetitionCount)):
        foldAucValues: List[float] = []
        for labels, scores in zip(normalizedLabels, normalizedScores):
            positiveIndices = np.where(labels == 1)[0]
            negativeIndices = np.where(labels == 0)[0]
            sampledPositive = rng.choice(positiveIndices, size=len(positiveIndices), replace=True)
            sampledNegative = rng.choice(negativeIndices, size=len(negativeIndices), replace=True)
            sampledIndices = np.concatenate([sampledPositive, sampledNegative])
            rng.shuffle(sampledIndices)
            foldAucValues.append(float(calculateRocAuc(labels[sampledIndices], scores[sampledIndices])))
        aucValues.append(float(np.nanmean(foldAucValues)))

    return np.asarray(aucValues, dtype=float)


def calculatePercentileConfidenceInterval(
    values: np.ndarray,
    lowerPercentile: float = 2.5,
    upperPercentile: float = 97.5,
) -> Tuple[float, float]:
    valueArray = np.asarray(values, dtype=float)
    finiteValues = valueArray[np.isfinite(valueArray)]
    if len(finiteValues) == 0:
        return float("nan"), float("nan")
    lower, upper = np.percentile(finiteValues, [float(lowerPercentile), float(upperPercentile)])
    return float(lower), float(upper)


def chooseStratifiedSubsetIndices(
    labels: np.ndarray,
    sampleFraction: float,
    randomSeed: int,
) -> np.ndarray:
    randomSeed = resolveRandomSeed(randomSeed)
    rng = np.random.default_rng(randomSeed)
    labels = np.asarray(labels).astype(int)

    selectedByClass: List[np.ndarray] = []
    for classLabel in MIN_CLASS_LABELS:
        classIndices = np.where(labels == classLabel)[0]
        if len(classIndices) == 0:
            continue
        shuffled = classIndices.copy()
        rng.shuffle(shuffled)

        requested = int(round(len(classIndices) * float(sampleFraction)))
        requested = max(1, requested)
        if requested >= len(classIndices):
            requested = max(1, len(classIndices) - 1)
        selectedByClass.append(np.sort(shuffled[:requested]))

    if not selectedByClass:
        return np.array([], dtype=int)
    return np.sort(np.concatenate(selectedByClass))


def createRepeatedStratifiedFolds(
    labels: np.ndarray,
    foldCount: int,
    repeatCount: int,
    randomSeed: int,
) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    randomSeed = resolveRandomSeed(randomSeed)
    labels = np.asarray(labels).astype(int)
    rng = np.random.default_rng(randomSeed)

    folds: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    allIndices = np.arange(len(labels))

    for repeatIndex in range(repeatCount):
        foldBuckets: List[List[int]] = [[] for _ in range(foldCount)]
        for classLabel in MIN_CLASS_LABELS:
            classIndices = allIndices[labels == classLabel]
            shuffled = classIndices.copy()
            rng.shuffle(shuffled)
            for idx, sampleIndex in enumerate(shuffled):
                foldBuckets[idx % foldCount].append(int(sampleIndex))

        for foldIndex in range(foldCount):
            validationIndices = np.array(sorted(foldBuckets[foldIndex]), dtype=int)
            trainingMask = np.ones(len(labels), dtype=bool)
            trainingMask[validationIndices] = False
            trainingIndices = np.where(trainingMask)[0]
            folds.append((repeatIndex + 1, foldIndex + 1, trainingIndices, validationIndices))

    return folds


def resolveFoldCount(labels: np.ndarray, requestedFolds: int) -> int:
    labels = np.asarray(labels).astype(int)
    classCounts = [int((labels == classLabel).sum()) for classLabel in MIN_CLASS_LABELS]
    minorityCount = min(classCounts)
    if minorityCount < 2:
        raise ValueError("Need at least two samples in each class for internal validation.")
    return max(2, min(int(requestedFolds), minorityCount))


def prepareTrainingAndHeldOutDatasets(
    infoConfig: Dict[str, object],
    randomSeed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    _ = resolveRandomSeed(randomSeed)
    trainingPath, heldOutTestPath, sourceNote = resolveTrainingAndTestPaths(
        infoConfig,
        randomSeed=randomSeed,
    )
    trainingFrame, heldOutTestFrame = loadValidatedTrainingAndTestData(trainingPath, heldOutTestPath, infoConfig)
    return trainingFrame, heldOutTestFrame, sourceNote, f"training={trainingPath}, test={heldOutTestPath}"


def prepareFeatureAndTargetData(
    dataFrame: pd.DataFrame,
    featureColumns: List[str],
    targetColumn: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    missingColumns = [column for column in featureColumns + [targetColumn] if column not in dataFrame.columns]
    if missingColumns:
        raise ValueError(f"Missing required columns in data: {', '.join(missingColumns)}")

    targetSeries = parseTargetSeries(dataFrame[targetColumn], targetColumn)
    validMask = targetSeries.isin([0.0, 1.0])

    filteredFeatures = dataFrame.loc[validMask, featureColumns].reset_index(drop=True)
    filteredTarget = targetSeries.loc[validMask].astype(int).to_numpy(dtype=int)

    if len(filteredFeatures) == 0:
        raise ValueError("No rows remain after filtering to binary outcome labels.")

    return filteredFeatures, filteredTarget


def createInternalValidationPlot(trialSummary: pd.DataFrame, outputPath: Path) -> None:
    if trialSummary.empty:
        return

    trialNumbers = trialSummary.sort_values("trialNumber")["trialNumber"].to_numpy(dtype=float)
    validationAuc = trialSummary.sort_values("trialNumber")["meanValidationAuc"].to_numpy(dtype=float)
    bestSoFar = np.maximum.accumulate(validationAuc)

    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(trialNumbers, validationAuc, marker="o", linestyle="-", linewidth=1.4, label="Trial mean validation AUC")
    axis.plot(trialNumbers, bestSoFar, linestyle="--", linewidth=2.0, label="Best so far")
    axis.set_xlabel("Optuna trial")
    axis.set_ylabel("Validation AUC")
    axis.set_title("Internal Validation AUC Across Optuna Trials")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def createTrainingValidationPlot(trainingHistory: Dict[str, List[float]], outputPath: Path) -> None:
    epochs = np.asarray(trainingHistory.get("epoch", []), dtype=float)
    trainingAuc = np.asarray(trainingHistory.get("trainingAuc", []), dtype=float)
    validationAuc = np.asarray(trainingHistory.get("validationAuc", []), dtype=float)

    if len(epochs) == 0:
        return

    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(epochs, trainingAuc, label="Training AUC", linewidth=2)
    axis.plot(epochs, validationAuc, label="Validation AUC", linewidth=2)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("AUC")
    axis.set_title("Monitoring Split: Training and Validation AUC")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def createFinalTrainingPlot(trainingHistory: Dict[str, List[float]], outputPath: Path) -> None:
    epochs = np.asarray(trainingHistory.get("epoch", []), dtype=float)
    trainingAuc = np.asarray(trainingHistory.get("trainingAuc", []), dtype=float)
    if len(epochs) == 0:
        return

    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(epochs, trainingAuc, label="Training AUC", linewidth=2)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("AUC")
    axis.set_title("Final Model Training AUC on All Training Data")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg")
    plt.close(fig)


def saveDataFrameAsCsvAndXlsx(dataFrame: pd.DataFrame, outputDir: Path, baseName: str) -> None:
    dataFrame.to_csv(outputDir / f"{baseName}.csv", index=False)
    dataFrame.to_excel(outputDir / f"{baseName}.xlsx", index=False)


def saveLogisticRegressionWeightArtifact(model: object, outputPath: Path) -> None:
    if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
        raise ValueError("Logistic regression model must expose `coef_` and `intercept_` before saving weights.")

    coefficients = np.asarray(getattr(model, "coef_"), dtype=float)
    intercept = np.asarray(getattr(model, "intercept_"), dtype=float)
    if coefficients.ndim != 2 or coefficients.shape[0] < 1:
        raise ValueError("Logistic regression coefficients must be a 2D array with at least one class row.")
    if intercept.ndim == 0:
        intercept = intercept.reshape(1)
    if intercept.size < 1:
        raise ValueError("Logistic regression intercept cannot be empty.")

    classes = np.asarray(getattr(model, "classes_", np.asarray([0, 1], dtype=int)))
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        outputPath,
        coefficients=coefficients,
        intercept=intercept,
        weightVector=coefficients.reshape(-1),
        biasScalar=np.asarray([float(intercept.reshape(-1)[0])], dtype=float),
        classes=classes,
    )


def convertTrainingHistoryToDataFrame(trainingHistory: Dict[str, List[float]]) -> pd.DataFrame:
    baseColumns = ["epoch", "trainingLoss", "validationLoss", "trainingAuc", "validationAuc"]
    rowCount = len(trainingHistory.get("epoch", []))

    data: Dict[str, List[float]] = {}
    for column in baseColumns:
        values = [float(value) for value in trainingHistory.get(column, [])]
        if len(values) < rowCount:
            values = values + [float("nan")] * (rowCount - len(values))
        elif len(values) > rowCount:
            values = values[:rowCount]
        data[column] = values

    historyFrame = pd.DataFrame(data)
    historyFrame["bestValidationAuc"] = float(trainingHistory.get("bestValidationAuc", [float("nan")])[0])
    historyFrame["bestEpoch"] = float(trainingHistory.get("bestEpoch", [float("nan")])[0])
    return historyFrame


def persistSplitDatasets(
    trainingFrame: pd.DataFrame,
    heldOutTestFrame: pd.DataFrame,
    outputDir: Path,
) -> None:
    splitDir = outputDir / "data_splits"
    splitDir.mkdir(parents=True, exist_ok=True)
    trainingFrame.to_csv(splitDir / "training_dataset.csv", index=False)
    heldOutTestFrame.to_csv(splitDir / "held_out_test_dataset_fullcase.csv", index=False)

    with pd.ExcelWriter(splitDir / "dataset_splits.xlsx") as writer:
        trainingFrame.to_excel(writer, sheet_name="training", index=False)
        heldOutTestFrame.to_excel(writer, sheet_name="held_out_test", index=False)
