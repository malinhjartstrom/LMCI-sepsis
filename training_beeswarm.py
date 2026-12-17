#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from preprocessing.model_preprocessing import FIXED_RANDOM_SEED
from xai.shap_common import (
    aggregateShapByVariable,
    buildGroupedShapExplanation,
    computeShapExplanation,
    saveBeeswarmPlot,
)

DEFAULT_TRAINING_SHAP_BACKGROUND_SIZE = 100
DEFAULT_TRAINING_SHAP_KERNEL_SAMPLES = 200
DEFAULT_TRAINING_SHAP_TOP_VARIABLE_COUNT = 20
DEFAULT_TRAINING_XAI_OUTPUT_ROOT = Path("xai")


class ProbabilityModelAdapter:
    def __init__(self, rawModel: object, inputSize: int, modelFamily: str) -> None:
        self.rawModel = rawModel
        self.inputSize = int(inputSize)
        self.modelFamily = str(modelFamily)

    def predictProba(self, featureMatrix: np.ndarray) -> np.ndarray:
        if hasattr(self.rawModel, "predict_proba"):
            probabilities = np.asarray(self.rawModel.predict_proba(featureMatrix), dtype=float)
        elif hasattr(self.rawModel, "predictProba"):
            probabilities = np.asarray(self.rawModel.predictProba(featureMatrix), dtype=float)
        else:
            raise ValueError("Training model does not expose `predict_proba` or `predictProba`.")

        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
        return probabilities.reshape(-1)


def buildTrainingProbabilityModel(rawModel: object, inputSize: int, modelFamily: str) -> object:
    normalizedFamily = str(modelFamily).strip().lower()
    if hasattr(rawModel, "predictProba"):
        setattr(rawModel, "inputSize", int(inputSize))
        setattr(rawModel, "modelFamily", normalizedFamily)
        return rawModel

    return ProbabilityModelAdapter(
        rawModel=rawModel,
        inputSize=int(inputSize),
        modelFamily=normalizedFamily,
    )


def saveTrainingShapBeeswarm(
    model: object,
    modelType: str,
    modelFamily: str,
    rawFeatureFrame: pd.DataFrame,
    transformedFeatures: np.ndarray,
    transformedFeatureNames: List[str],
    trainingLabels: np.ndarray,
    outputRoot: Path = DEFAULT_TRAINING_XAI_OUTPUT_ROOT,
    backgroundSize: int = DEFAULT_TRAINING_SHAP_BACKGROUND_SIZE,
    kernelSamples: int = DEFAULT_TRAINING_SHAP_KERNEL_SAMPLES,
    topVariableCount: int = DEFAULT_TRAINING_SHAP_TOP_VARIABLE_COUNT,
    randomSeed: int = FIXED_RANDOM_SEED,
) -> Path:
    resolvedModelType = str(modelType).strip()
    if not resolvedModelType:
        raise ValueError("`modelType` cannot be empty for training SHAP output.")

    transformedFeatureArray = np.asarray(transformedFeatures, dtype=float)
    if transformedFeatureArray.ndim != 2:
        raise ValueError("Training SHAP expects a 2D transformed feature matrix.")
    if transformedFeatureArray.shape[1] != len(transformedFeatureNames):
        raise ValueError(
            "Training SHAP feature-name count does not match transformed feature columns. "
            f"Received {len(transformedFeatureNames)} names for {transformedFeatureArray.shape[1]} columns."
        )
    if len(rawFeatureFrame) != transformedFeatureArray.shape[0]:
        raise ValueError("Training SHAP row count mismatch between imputed and transformed training data.")
    trainingLabelArray = np.asarray(trainingLabels).reshape(-1)
    if trainingLabelArray.shape[0] != transformedFeatureArray.shape[0]:
        raise ValueError("Training SHAP label count does not match transformed training rows.")

    shapModel = buildTrainingProbabilityModel(
        rawModel=model,
        inputSize=transformedFeatureArray.shape[1],
        modelFamily=modelFamily,
    )
    shapValues, shapExplanation = computeShapExplanation(
        model=shapModel,
        transformedFeatures=transformedFeatureArray,
        transformedFeatureNames=[str(value) for value in transformedFeatureNames],
        backgroundSize=int(backgroundSize),
        kernelSamples=int(kernelSamples),
        randomSeed=int(randomSeed),
        backgroundFeatures=transformedFeatureArray,
        backgroundLabels=trainingLabelArray,
    )
    aggregatedShapValues, variableNames, variableToIndices = aggregateShapByVariable(
        shapValues=shapValues,
        transformedFeatureNames=[str(value) for value in transformedFeatureNames],
    )
    groupedShapExplanation = buildGroupedShapExplanation(
        shapExplanation=shapExplanation,
        rawFeatureFrame=rawFeatureFrame,
        transformedFeatures=transformedFeatureArray,
        transformedFeatureNames=[str(value) for value in transformedFeatureNames],
        aggregatedShapValues=aggregatedShapValues,
        variableNames=variableNames,
        variableToIndices=variableToIndices,
    )

    outputDir = Path(outputRoot) / resolvedModelType / "train"
    outputDir.mkdir(parents=True, exist_ok=True)
    outputPath = outputDir / "shap_beeswarm_all_features.svg"
    saveBeeswarmPlot(groupedShapExplanation, outputPath, maxDisplay=int(topVariableCount))
    return outputPath
