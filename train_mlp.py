#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models._utils import (
    calculatePercentileConfidenceInterval,
    calculateRocAuc,
    chooseStratifiedSubsetIndices,
    convertTrainingHistoryToDataFrame,
    createFinalTrainingPlot,
    createInternalValidationPlot,
    createRepeatedStratifiedFolds,
    createTrainingValidationPlot,
    persistSplitDatasets,
    prepareFeatureAndTargetData,
    prepareTrainingAndHeldOutDatasets,
    resolveFoldCount,
    runStratifiedBootstrapAuc,
    runStratifiedBootstrapMeanAucFromFolds,
    saveDataFrameAsCsvAndXlsx,
)
from preprocessing.model_preprocessing import (
    DEFAULT_IMPUTATION_STRATEGY,
    FIXED_RANDOM_SEED,
    SUPPORTED_IMPUTATION_STRATEGIES,
    fitAndTransformTrainingData,
    getSerializablePreprocessingParameters,
    loadPreprocessedDatasetForModel,
    loadInfoConfig,
    resolveCategoricalColumnsForImputation,
    resolveImputationStrategyFromArgs,
    loadVariableAndTargetConfig,
    savePreparedDatasetsForModel,
    resolveRandomSeed,
    transformDataWithParameters,
)
from xai.training_beeswarm import saveTrainingShapBeeswarm

DEFAULT_BOOTSTRAP_REPETITIONS = 1000


@dataclass
class HyperParameterConfig:
    hiddenLayerCount: int
    hiddenUnits: int
    activationFunction: str
    learningRate: float
    batchSize: int
    dropoutRate: float
    l2Penalty: float

    def getHiddenLayerSizes(self) -> List[int]:
        return [int(self.hiddenUnits)] * int(self.hiddenLayerCount)

    def toDict(self) -> Dict[str, object]:
        return {
            "hiddenLayerCount": int(self.hiddenLayerCount),
            "hiddenUnits": int(self.hiddenUnits),
            "activationFunction": str(self.activationFunction),
            "learningRate": float(self.learningRate),
            "batchSize": int(self.batchSize),
            "dropoutRate": float(self.dropoutRate),
            "l2Penalty": float(self.l2Penalty),
        }


class MlpClassifier:
    def __init__(
        self,
        inputSize: int,
        hyperParameterConfig: HyperParameterConfig,
        maxEpochs: int,
        patience: int,
        randomSeed: int,
    ) -> None:
        self.inputSize = int(inputSize)
        self.hiddenLayerSizes = hyperParameterConfig.getHiddenLayerSizes()
        self.activationFunction = str(hyperParameterConfig.activationFunction).lower()
        self.learningRate = float(hyperParameterConfig.learningRate)
        self.batchSize = int(hyperParameterConfig.batchSize)
        self.dropoutRate = float(hyperParameterConfig.dropoutRate)
        self.l2Penalty = float(hyperParameterConfig.l2Penalty)
        self.maxEpochs = int(maxEpochs)
        self.patience = int(patience)
        self.randomSeed = int(randomSeed)

        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

        self.rng = np.random.default_rng(self.randomSeed)
        self.optimizationStep = 0

        self.weightMatrices: List[np.ndarray] = []
        self.biasVectors: List[np.ndarray] = []
        self.mWeightMatrices: List[np.ndarray] = []
        self.vWeightMatrices: List[np.ndarray] = []
        self.mBiasVectors: List[np.ndarray] = []
        self.vBiasVectors: List[np.ndarray] = []

        self.initializeParameters()

    def initializeParameters(self) -> None:
        layerSizes = [self.inputSize, *self.hiddenLayerSizes, 1]
        self.weightMatrices = []
        self.biasVectors = []

        for layerIndex in range(len(layerSizes) - 1):
            inputDim = int(layerSizes[layerIndex])
            outputDim = int(layerSizes[layerIndex + 1])
            if layerIndex < len(layerSizes) - 2:
                scale = np.sqrt(2.0 / max(1, inputDim))
            else:
                scale = np.sqrt(1.0 / max(1, inputDim))
            weights = self.rng.normal(0.0, scale, size=(inputDim, outputDim))
            bias = np.zeros((1, outputDim), dtype=float)
            self.weightMatrices.append(weights.astype(float))
            self.biasVectors.append(bias)

        self.mWeightMatrices = [np.zeros_like(matrix) for matrix in self.weightMatrices]
        self.vWeightMatrices = [np.zeros_like(matrix) for matrix in self.weightMatrices]
        self.mBiasVectors = [np.zeros_like(vector) for vector in self.biasVectors]
        self.vBiasVectors = [np.zeros_like(vector) for vector in self.biasVectors]

    def activateSigmoid(self, values: np.ndarray) -> np.ndarray:
        clipped = np.clip(values, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def activateHidden(self, values: np.ndarray) -> np.ndarray:
        if self.activationFunction == "tanh":
            return np.tanh(values)
        return np.maximum(values, 0.0)

    def hiddenDerivative(self, values: np.ndarray) -> np.ndarray:
        if self.activationFunction == "tanh":
            tanhValues = np.tanh(values)
            return 1.0 - tanhValues**2
        return (values > 0.0).astype(float)

    def runForwardPass(
        self,
        inputMatrix: np.ndarray,
        trainingMode: bool,
    ) -> Tuple[np.ndarray, Dict[str, List[np.ndarray]]]:
        activations: List[np.ndarray] = [inputMatrix]
        preActivations: List[np.ndarray] = []
        dropoutMasks: List[np.ndarray] = []

        currentActivation = inputMatrix
        hiddenLayerCount = len(self.hiddenLayerSizes)

        for layerIndex in range(hiddenLayerCount):
            zHidden = currentActivation @ self.weightMatrices[layerIndex] + self.biasVectors[layerIndex]
            preActivations.append(zHidden)
            currentActivation = self.activateHidden(zHidden)

            if trainingMode and self.dropoutRate > 0.0:
                keepProbability = max(1e-6, 1.0 - self.dropoutRate)
                dropoutMask = (self.rng.random(size=currentActivation.shape) < keepProbability).astype(float)
                dropoutMask /= keepProbability
                currentActivation = currentActivation * dropoutMask
            else:
                dropoutMask = np.ones_like(currentActivation)
            dropoutMasks.append(dropoutMask)
            activations.append(currentActivation)

        zOutput = currentActivation @ self.weightMatrices[-1] + self.biasVectors[-1]
        probabilities = self.activateSigmoid(zOutput).reshape(-1)

        cache = {
            "activations": activations,
            "preActivations": preActivations,
            "dropoutMasks": dropoutMasks,
        }
        return probabilities, cache

    def calculateLoss(self, trueLabels: np.ndarray, probabilities: np.ndarray) -> float:
        clipped = np.clip(probabilities, 1e-8, 1.0 - 1e-8)
        crossEntropy = -np.mean(trueLabels * np.log(clipped) + (1.0 - trueLabels) * np.log(1.0 - clipped))
        l2Term = 0.5 * self.l2Penalty * float(sum(np.sum(matrix**2) for matrix in self.weightMatrices))
        return float(crossEntropy + l2Term)

    def exportWeights(self) -> Dict[str, List[np.ndarray]]:
        return {
            "weightMatrices": [matrix.copy() for matrix in self.weightMatrices],
            "biasVectors": [vector.copy() for vector in self.biasVectors],
        }

    def loadWeights(self, weightState: Dict[str, List[np.ndarray]]) -> None:
        self.weightMatrices = [matrix.copy() for matrix in weightState["weightMatrices"]]
        self.biasVectors = [vector.copy() for vector in weightState["biasVectors"]]

    def trainOnBatch(self, batchFeatures: np.ndarray, batchLabels: np.ndarray) -> None:
        probabilities, cache = self.runForwardPass(batchFeatures, trainingMode=True)
        activations = cache["activations"]
        preActivations = cache["preActivations"]
        dropoutMasks = cache["dropoutMasks"]

        batchSize = float(len(batchLabels))
        outputError = probabilities.reshape(-1, 1) - batchLabels.reshape(-1, 1)

        gradientWeightMatrices: List[np.ndarray] = [np.zeros_like(matrix) for matrix in self.weightMatrices]
        gradientBiasVectors: List[np.ndarray] = [np.zeros_like(vector) for vector in self.biasVectors]

        lastLayerIndex = len(self.weightMatrices) - 1
        gradientWeightMatrices[lastLayerIndex] = (
            activations[-1].T @ outputError
        ) / batchSize + self.l2Penalty * self.weightMatrices[lastLayerIndex]
        gradientBiasVectors[lastLayerIndex] = np.mean(outputError, axis=0, keepdims=True)

        hiddenDelta = outputError @ self.weightMatrices[lastLayerIndex].T
        for hiddenIndex in reversed(range(len(self.hiddenLayerSizes))):
            derivative = self.hiddenDerivative(preActivations[hiddenIndex])
            hiddenDelta = hiddenDelta * derivative * dropoutMasks[hiddenIndex]

            gradientWeightMatrices[hiddenIndex] = (
                activations[hiddenIndex].T @ hiddenDelta
            ) / batchSize + self.l2Penalty * self.weightMatrices[hiddenIndex]
            gradientBiasVectors[hiddenIndex] = np.mean(hiddenDelta, axis=0, keepdims=True)

            if hiddenIndex > 0:
                hiddenDelta = hiddenDelta @ self.weightMatrices[hiddenIndex].T

        self.optimizationStep += 1
        for layerIndex in range(len(self.weightMatrices)):
            self.mWeightMatrices[layerIndex] = (
                self.beta1 * self.mWeightMatrices[layerIndex]
                + (1.0 - self.beta1) * gradientWeightMatrices[layerIndex]
            )
            self.vWeightMatrices[layerIndex] = (
                self.beta2 * self.vWeightMatrices[layerIndex]
                + (1.0 - self.beta2) * (gradientWeightMatrices[layerIndex] ** 2)
            )

            correctedMw = self.mWeightMatrices[layerIndex] / (1.0 - self.beta1**self.optimizationStep)
            correctedVw = self.vWeightMatrices[layerIndex] / (1.0 - self.beta2**self.optimizationStep)
            self.weightMatrices[layerIndex] -= self.learningRate * correctedMw / (np.sqrt(correctedVw) + self.epsilon)

            self.mBiasVectors[layerIndex] = (
                self.beta1 * self.mBiasVectors[layerIndex]
                + (1.0 - self.beta1) * gradientBiasVectors[layerIndex]
            )
            self.vBiasVectors[layerIndex] = (
                self.beta2 * self.vBiasVectors[layerIndex]
                + (1.0 - self.beta2) * (gradientBiasVectors[layerIndex] ** 2)
            )

            correctedMb = self.mBiasVectors[layerIndex] / (1.0 - self.beta1**self.optimizationStep)
            correctedVb = self.vBiasVectors[layerIndex] / (1.0 - self.beta2**self.optimizationStep)
            self.biasVectors[layerIndex] -= self.learningRate * correctedMb / (np.sqrt(correctedVb) + self.epsilon)

    def fit(
        self,
        trainingFeatures: np.ndarray,
        trainingLabels: np.ndarray,
        validationFeatures: Optional[np.ndarray] = None,
        validationLabels: Optional[np.ndarray] = None,
        maxEpochOverride: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {
            "epoch": [],
            "trainingLoss": [],
            "validationLoss": [],
            "trainingAuc": [],
            "validationAuc": [],
        }

        epochLimit = int(maxEpochOverride) if maxEpochOverride is not None else self.maxEpochs
        hasValidation = (
            validationFeatures is not None
            and validationLabels is not None
            and len(validationFeatures) > 0
            and len(validationLabels) > 0
        )

        bestValidationAuc = -np.inf
        bestEpoch = epochLimit
        bestWeights: Optional[Dict[str, List[np.ndarray]]] = None
        epochsWithoutImprovement = 0

        sampleCount = len(trainingLabels)
        for epoch in range(1, epochLimit + 1):
            permutation = self.rng.permutation(sampleCount)
            shuffledFeatures = trainingFeatures[permutation]
            shuffledLabels = trainingLabels[permutation]

            for startIndex in range(0, sampleCount, self.batchSize):
                stopIndex = min(startIndex + self.batchSize, sampleCount)
                self.trainOnBatch(
                    batchFeatures=shuffledFeatures[startIndex:stopIndex],
                    batchLabels=shuffledLabels[startIndex:stopIndex],
                )

            trainingProbabilities = self.predictProba(trainingFeatures)
            trainingLoss = self.calculateLoss(trainingLabels, trainingProbabilities)
            trainingAuc = calculateRocAuc(trainingLabels, trainingProbabilities)

            if hasValidation:
                validationProbabilities = self.predictProba(validationFeatures)
                validationLoss = self.calculateLoss(validationLabels, validationProbabilities)
                validationAuc = calculateRocAuc(validationLabels, validationProbabilities)
            else:
                validationLoss = float("nan")
                validationAuc = float("nan")

            history["epoch"].append(float(epoch))
            history["trainingLoss"].append(float(trainingLoss))
            history["validationLoss"].append(float(validationLoss))
            history["trainingAuc"].append(float(trainingAuc))
            history["validationAuc"].append(float(validationAuc))

            if hasValidation:
                score = validationAuc if np.isfinite(validationAuc) else -np.inf
                if score > bestValidationAuc + 1e-6:
                    bestValidationAuc = score
                    bestWeights = self.exportWeights()
                    bestEpoch = epoch
                    epochsWithoutImprovement = 0
                else:
                    epochsWithoutImprovement += 1

                if epochsWithoutImprovement >= self.patience:
                    break

        if hasValidation and bestWeights is not None:
            self.loadWeights(bestWeights)

        history["bestValidationAuc"] = [float(bestValidationAuc if hasValidation else float("nan"))]
        history["bestEpoch"] = [float(bestEpoch)]
        return history

    def predictProba(self, featureMatrix: np.ndarray) -> np.ndarray:
        probabilities, _ = self.runForwardPass(featureMatrix, trainingMode=False)
        return probabilities


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and internally validate an MLP model.")
    parser.add_argument("--info", type=Path, default=Path("info.json"), help="Path to info.json.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results") / "mlp",
        help="Output directory for model artifacts and reports.",
    )
    parser.add_argument("--folds", type=int, default=5, help="Number of stratified folds per repeat.")
    parser.add_argument("--repeats", type=int, default=1, help="Number of repeated cross-validation rounds.")
    parser.add_argument(
        "--seed",
        type=int,
        default=FIXED_RANDOM_SEED,
        help=f"Random seed (fixed by project rules to {FIXED_RANDOM_SEED}).",
    )
    parser.add_argument("--maxEpochs", type=int, default=200, help="Maximum epochs for each fit.")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience during tuning.")
    parser.add_argument("--optunaTrials", type=int, default=20, help="Number of Optuna trials for hyperparameter search.")
    parser.add_argument(
        "--bootstrapRepetitions",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPETITIONS,
        help="Number of stratified bootstrap repetitions for training-side AUC confidence intervals.",
    )
    parser.add_argument(
        "--monitorFraction",
        type=float,
        default=0.15,
        help="Fraction of training data used for monitoring train/validation AUC curves.",
    )
    parser.add_argument(
        "--imputationStrategy",
        type=str,
        choices=SUPPORTED_IMPUTATION_STRATEGIES,
        default=DEFAULT_IMPUTATION_STRATEGY,
        help="Missing-data imputation strategy.",
    )
    parser.add_argument(
        "--missforest-r",
        action="store_true",
        dest="missforestR",
        help="Use R missForest imputation via missforest_r_wrapper.py (default).",
    )
    args = parser.parse_args()
    args.imputationStrategy = resolveImputationStrategyFromArgs(args.imputationStrategy, bool(args.missforestR))
    return args


def importOptunaModule():
    try:
        import optuna  # type: ignore
    except ImportError as error:
        raise ImportError(
            "Optuna is required for MLP hyperparameter search but is not installed. "
            "Install it in the project environment before running model training."
        ) from error
    return optuna


def createHyperParameterConfigFromTrial(trial) -> HyperParameterConfig:
    hiddenLayerCount = int(trial.suggest_int("hiddenLayerCount", 1, 3))
    hiddenUnits = int(trial.suggest_int("hiddenUnits", 8, 64, step=8))
    activationFunction = str(trial.suggest_categorical("activationFunction", ["relu", "tanh"]))
    learningRate = float(trial.suggest_float("learningRate", 1e-4, 5e-2, log=True))
    batchSize = int(trial.suggest_categorical("batchSize", [16, 32, 64]))
    dropoutRate = float(trial.suggest_float("dropoutRate", 0.0, 0.5, step=0.1))
    l2Penalty = float(trial.suggest_float("l2Penalty", 1e-6, 1e-2, log=True))

    return HyperParameterConfig(
        hiddenLayerCount=hiddenLayerCount,
        hiddenUnits=hiddenUnits,
        activationFunction=activationFunction,
        learningRate=learningRate,
        batchSize=batchSize,
        dropoutRate=dropoutRate,
        l2Penalty=l2Penalty,
    )


def createHyperParameterConfigFromDict(paramDict: Dict[str, object]) -> HyperParameterConfig:
    return HyperParameterConfig(
        hiddenLayerCount=int(paramDict["hiddenLayerCount"]),
        hiddenUnits=int(paramDict["hiddenUnits"]),
        activationFunction=str(paramDict["activationFunction"]),
        learningRate=float(paramDict["learningRate"]),
        batchSize=int(paramDict["batchSize"]),
        dropoutRate=float(paramDict["dropoutRate"]),
        l2Penalty=float(paramDict["l2Penalty"]),
    )


def evaluateHyperParametersWithInternalValidation(
    featureFrame: pd.DataFrame,
    targetArray: np.ndarray,
    featureColumns: List[str],
    categoricalColumns: Optional[List[str]],
    foldCount: int,
    repeatCount: int,
    maxEpochs: int,
    patience: int,
    optunaTrials: int,
    imputationStrategy: str,
    randomSeed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, HyperParameterConfig, float]:
    randomSeed = resolveRandomSeed(randomSeed)
    optuna = importOptunaModule()

    folds = createRepeatedStratifiedFolds(targetArray, foldCount, repeatCount, randomSeed)
    foldRows: List[Dict[str, object]] = []
    trialRows: List[Dict[str, object]] = []

    def objective(trial) -> float:
        config = createHyperParameterConfigFromTrial(trial)

        validationAucValues: List[float] = []
        trainingAucValues: List[float] = []

        for repeatIndex, foldIndex, trainingIndices, validationIndices in folds:
            foldTrainingFeatures = featureFrame.iloc[trainingIndices].reset_index(drop=True)
            foldValidationFeatures = featureFrame.iloc[validationIndices].reset_index(drop=True)
            foldTrainingLabels = targetArray[trainingIndices].astype(float)
            foldValidationLabels = targetArray[validationIndices].astype(float)
            foldSeed = randomSeed

            transformedTraining, _, preprocessingParameters, _, _ = fitAndTransformTrainingData(
                trainingFrame=foldTrainingFeatures,
                featureColumns=featureColumns,
                outputDir=None,
                imputationStrategy=imputationStrategy,
                categoricalColumns=categoricalColumns,
                randomSeed=foldSeed,
            )
            transformedValidation, _, _, _ = transformDataWithParameters(
                dataFrame=foldValidationFeatures,
                preprocessingParameters=preprocessingParameters,
                allowImputation=True,
                datasetRole="validation",
                outputDir=None,
            )

            model = MlpClassifier(
                inputSize=transformedTraining.shape[1],
                hyperParameterConfig=config,
                maxEpochs=maxEpochs,
                patience=patience,
                randomSeed=foldSeed,
            )
            model.fit(
                trainingFeatures=transformedTraining,
                trainingLabels=foldTrainingLabels,
                validationFeatures=transformedValidation,
                validationLabels=foldValidationLabels,
            )

            trainingAuc = calculateRocAuc(foldTrainingLabels, model.predictProba(transformedTraining))
            validationAuc = calculateRocAuc(foldValidationLabels, model.predictProba(transformedValidation))
            trainingAucValues.append(float(trainingAuc))
            validationAucValues.append(float(validationAuc))

            foldRows.append(
                {
                    "trialNumber": int(trial.number),
                    "repeat": int(repeatIndex),
                    "fold": int(foldIndex),
                    "hiddenLayerCount": config.hiddenLayerCount,
                    "hiddenUnits": config.hiddenUnits,
                    "activationFunction": config.activationFunction,
                    "learningRate": config.learningRate,
                    "batchSize": config.batchSize,
                    "dropoutRate": config.dropoutRate,
                    "l2Penalty": config.l2Penalty,
                    "trainingAuc": float(trainingAuc),
                    "validationAuc": float(validationAuc),
                }
            )

        meanValidationAuc = float(np.nanmean(validationAucValues))
        meanTrainingAuc = float(np.nanmean(trainingAucValues))
        stdValidationAuc = float(np.nanstd(validationAucValues))
        stdTrainingAuc = float(np.nanstd(trainingAucValues))

        trialRows.append(
            {
                "trialNumber": int(trial.number),
                "hiddenLayerCount": config.hiddenLayerCount,
                "hiddenUnits": config.hiddenUnits,
                "activationFunction": config.activationFunction,
                "learningRate": config.learningRate,
                "batchSize": config.batchSize,
                "dropoutRate": config.dropoutRate,
                "l2Penalty": config.l2Penalty,
                "meanTrainingAuc": meanTrainingAuc,
                "stdTrainingAuc": stdTrainingAuc,
                "meanValidationAuc": meanValidationAuc,
                "stdValidationAuc": stdValidationAuc,
            }
        )

        if not np.isfinite(meanValidationAuc):
            return -1.0
        return meanValidationAuc

    sampler = optuna.samplers.TPESampler(seed=randomSeed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=int(optunaTrials), show_progress_bar=False)

    foldResults = pd.DataFrame(foldRows).sort_values(["trialNumber", "repeat", "fold"]).reset_index(drop=True)
    trialSummary = pd.DataFrame(trialRows).sort_values("meanValidationAuc", ascending=False).reset_index(drop=True)
    studyTrials = study.trials_dataframe().sort_values("value", ascending=False).reset_index(drop=True)

    bestConfig = createHyperParameterConfigFromDict(study.best_trial.params)
    bestScore = float(study.best_value)
    return foldResults, trialSummary, studyTrials, bestConfig, bestScore


def trainMonitoringModel(
    transformedTrainingFeatures: np.ndarray,
    trainingLabels: np.ndarray,
    bestConfig: HyperParameterConfig,
    maxEpochs: int,
    patience: int,
    monitorFraction: float,
    randomSeed: int,
) -> Tuple[Dict[str, List[float]], int, float]:
    randomSeed = resolveRandomSeed(randomSeed)
    monitorIndices = chooseStratifiedSubsetIndices(trainingLabels, monitorFraction, randomSeed)
    trainingMask = np.ones(len(trainingLabels), dtype=bool)
    trainingMask[monitorIndices] = False

    developmentFeatures = transformedTrainingFeatures[trainingMask]
    developmentLabels = trainingLabels[trainingMask].astype(float)
    monitorFeatures = transformedTrainingFeatures[monitorIndices]
    monitorLabels = trainingLabels[monitorIndices].astype(float)

    model = MlpClassifier(
        inputSize=transformedTrainingFeatures.shape[1],
        hyperParameterConfig=bestConfig,
        maxEpochs=maxEpochs,
        patience=patience,
        randomSeed=randomSeed,
    )
    history = model.fit(
        trainingFeatures=developmentFeatures,
        trainingLabels=developmentLabels,
        validationFeatures=monitorFeatures,
        validationLabels=monitorLabels,
    )

    monitorAuc = calculateRocAuc(monitorLabels, model.predictProba(monitorFeatures))
    bestEpoch = int(history.get("bestEpoch", [maxEpochs])[0])
    if bestEpoch < 1:
        bestEpoch = maxEpochs
    return history, bestEpoch, float(monitorAuc)


def trainFinalModelOnAllTrainingData(
    transformedTrainingFeatures: np.ndarray,
    trainingLabels: np.ndarray,
    bestConfig: HyperParameterConfig,
    bestEpochCount: int,
    randomSeed: int,
) -> Tuple[MlpClassifier, Dict[str, List[float]]]:
    randomSeed = resolveRandomSeed(randomSeed)
    finalModel = MlpClassifier(
        inputSize=transformedTrainingFeatures.shape[1],
        hyperParameterConfig=bestConfig,
        maxEpochs=max(1, int(bestEpochCount)),
        patience=max(1, int(bestEpochCount)),
        randomSeed=randomSeed,
    )
    history = finalModel.fit(
        trainingFeatures=transformedTrainingFeatures,
        trainingLabels=trainingLabels.astype(float),
        validationFeatures=None,
        validationLabels=None,
        maxEpochOverride=max(1, int(bestEpochCount)),
    )
    return finalModel, history


def collectBestConfigValidationPredictionsForCv(
    featureFrame: pd.DataFrame,
    targetArray: np.ndarray,
    featureColumns: List[str],
    categoricalColumns: Optional[List[str]],
    bestConfig: HyperParameterConfig,
    foldCount: int,
    repeatCount: int,
    maxEpochs: int,
    patience: int,
    imputationStrategy: str,
    randomSeed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    randomSeed = resolveRandomSeed(randomSeed)
    folds = createRepeatedStratifiedFolds(targetArray, foldCount, repeatCount, randomSeed)

    foldValidationLabels: List[np.ndarray] = []
    foldValidationProbabilities: List[np.ndarray] = []

    for _, _, trainingIndices, validationIndices in folds:
        foldTrainingFeatures = featureFrame.iloc[trainingIndices].reset_index(drop=True)
        foldValidationFeatures = featureFrame.iloc[validationIndices].reset_index(drop=True)
        foldTrainingLabels = targetArray[trainingIndices].astype(float)
        foldValidationLabelsCurrent = targetArray[validationIndices].astype(int)
        foldSeed = randomSeed

        transformedTraining, _, preprocessingParameters, _, _ = fitAndTransformTrainingData(
            trainingFrame=foldTrainingFeatures,
            featureColumns=featureColumns,
            outputDir=None,
            imputationStrategy=imputationStrategy,
            categoricalColumns=categoricalColumns,
            randomSeed=foldSeed,
        )
        transformedValidation, _, _, _ = transformDataWithParameters(
            dataFrame=foldValidationFeatures,
            preprocessingParameters=preprocessingParameters,
            allowImputation=True,
            datasetRole="validation",
            outputDir=None,
        )

        model = MlpClassifier(
            inputSize=transformedTraining.shape[1],
            hyperParameterConfig=bestConfig,
            maxEpochs=maxEpochs,
            patience=patience,
            randomSeed=foldSeed,
        )
        model.fit(
            trainingFeatures=transformedTraining,
            trainingLabels=foldTrainingLabels,
            validationFeatures=transformedValidation,
            validationLabels=foldValidationLabelsCurrent.astype(float),
        )
        foldValidationLabels.append(foldValidationLabelsCurrent)
        foldValidationProbabilities.append(np.asarray(model.predictProba(transformedValidation), dtype=float))

    return foldValidationLabels, foldValidationProbabilities


def saveBestHyperParameters(
    outputDir: Path,
    bestConfig: HyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    bestEpochCount: int,
) -> pd.DataFrame:
    row = {
        **bestConfig.toDict(),
        "bestMeanValidationAuc": float(bestCvAuc),
        "bestMeanValidationAucCiLower95": float(bestCvAucCiLower),
        "bestMeanValidationAucCiUpper95": float(bestCvAucCiUpper),
        "finalTrainingAuc": float(finalTrainingAuc),
        "finalTrainingAucCiLower95": float(finalTrainingAucCiLower),
        "finalTrainingAucCiUpper95": float(finalTrainingAucCiUpper),
        "aucCiBootstrapRepetitions": int(bootstrapRepetitions),
        "selectedEpochsForFinalTraining": int(bestEpochCount),
    }
    bestHyperParameters = pd.DataFrame([row])
    saveDataFrameAsCsvAndXlsx(bestHyperParameters, outputDir, "best_hyperparameters")

    lines = [
        "Best Hyperparameters (Optuna)",
        "============================",
        "",
        f"hiddenLayerCount: {bestConfig.hiddenLayerCount}",
        f"hiddenUnits: {bestConfig.hiddenUnits}",
        f"activationFunction: {bestConfig.activationFunction}",
        f"learningRate: {bestConfig.learningRate:.6f}",
        f"batchSize: {bestConfig.batchSize}",
        f"dropoutRate: {bestConfig.dropoutRate:.2f}",
        f"l2Penalty: {bestConfig.l2Penalty:.6e}",
        f"bestMeanValidationAuc: {bestCvAuc:.4f}",
        f"bestMeanValidationAuc95Ci: [{bestCvAucCiLower:.4f}, {bestCvAucCiUpper:.4f}]",
        f"finalTrainingAuc: {finalTrainingAuc:.4f}",
        f"finalTrainingAuc95Ci: [{finalTrainingAucCiLower:.4f}, {finalTrainingAucCiUpper:.4f}]",
        f"aucCiBootstrapRepetitions: {int(bootstrapRepetitions)}",
        f"selectedEpochsForFinalTraining: {bestEpochCount}",
    ]
    (outputDir / "best_hyperparameters.txt").write_text("\n".join(lines), encoding="utf-8")
    return bestHyperParameters


def saveModelArtifact(
    model: MlpClassifier,
    preprocessingParameters: Dict[str, object],
    transformedFeatureNames: List[str],
    outputDir: Path,
    targetColumn: str,
    bestConfig: HyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    bestEpochCount: int,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    monitoringValidationAuc: float,
) -> None:
    outputDir.mkdir(parents=True, exist_ok=True)
    serializablePreprocessingParameters = getSerializablePreprocessingParameters(preprocessingParameters)

    if hasattr(model, "exportWeights"):
        weightState = model.exportWeights()
        weightMatrices = weightState["weightMatrices"]
        biasVectors = weightState["biasVectors"]
    else:
        weightMatrices = model.weightMatrices
        biasVectors = model.biasVectors

    artifactFileName = "mlp_weights.npz"
    weightPayload = {f"weightMatrix_{index}": matrix for index, matrix in enumerate(weightMatrices)}
    biasPayload = {f"biasVector_{index}": vector for index, vector in enumerate(biasVectors)}
    np.savez(outputDir / artifactFileName, **weightPayload, **biasPayload)

    metadata = {
        "modelFamily": "mlp",
        "objective": "binary logistic",
        "targetColumn": targetColumn,
        "transformedFeatureNames": transformedFeatureNames,
        "bestHyperParameters": bestConfig.toDict(),
        "bestMeanValidationAuc": bestCvAuc,
        "bestMeanValidationAuc95Ci": [float(bestCvAucCiLower), float(bestCvAucCiUpper)],
        "selectedEpochsForFinalTraining": int(bestEpochCount),
        "finalTrainingAuc": float(finalTrainingAuc),
        "finalTrainingAuc95Ci": [float(finalTrainingAucCiLower), float(finalTrainingAucCiUpper)],
        "aucCiBootstrapRepetitions": int(bootstrapRepetitions),
        "monitoringValidationAuc": monitoringValidationAuc,
        "imputationStrategy": serializablePreprocessingParameters["imputationStrategy"],
        "preprocessingParameters": serializablePreprocessingParameters,
        "modelArtifactFile": artifactFileName,
        "modelWeightsFile": artifactFileName,
        "modelArtifactType": "numpy_weight_archive",
    }
    (outputDir / "mlp_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")


def writeTrainingSummary(
    outputPath: Path,
    dataSourceDescription: str,
    sourceNote: str,
    randomSeed: int,
    imputationStrategy: str,
    featureColumns: List[str],
    targetColumn: str,
    trainingLabels: np.ndarray,
    heldOutLabels: np.ndarray,
    foldCount: int,
    repeatCount: int,
    optunaTrials: int,
    bestConfig: HyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    bestEpochCount: int,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    monitoringValidationAuc: float,
) -> None:
    lines = [
        "MLP Training Report",
        "===================",
        "",
        f"Data source: {dataSourceDescription}",
        f"Source handling note: {sourceNote}",
        f"Seed: {randomSeed}",
        f"Imputation strategy: {imputationStrategy}",
        "",
        f"Feature columns used: {len(featureColumns)}",
        f"Target column: {targetColumn}",
        f"Training rows: {len(trainingLabels)}",
        f"Held-out test rows (set aside only): {len(heldOutLabels)}",
        f"Training positives: {int((trainingLabels == 1).sum())}",
        f"Training negatives: {int((trainingLabels == 0).sum())}",
        f"Held-out positives: {int((heldOutLabels == 1).sum())}",
        f"Held-out negatives: {int((heldOutLabels == 0).sum())}",
        "",
        f"Internal validation strategy: repeated stratified CV ({foldCount} folds x {repeatCount} repeats)",
        f"Optuna trials: {optunaTrials}",
        f"Best mean CV validation AUC: {bestCvAuc:.4f}",
        f"Best mean CV validation AUC 95% CI (stratified bootstrap): [{bestCvAucCiLower:.4f}, {bestCvAucCiUpper:.4f}]",
        f"Best hyperparameters: {bestConfig.toDict()}",
        f"Monitoring validation AUC: {monitoringValidationAuc:.4f}",
        f"Final training AUC: {finalTrainingAuc:.4f}",
        f"Final training AUC 95% CI (stratified bootstrap): [{finalTrainingAucCiLower:.4f}, {finalTrainingAucCiUpper:.4f}]",
        f"Bootstrap repetitions for all AUC CIs: {int(bootstrapRepetitions)}",
        f"Final training epochs on all training data: {bestEpochCount}",
        "",
        "Held-out test data was preprocessed and imputed using training-derived parameters and was not used for model fitting or evaluation.",
    ]
    outputPath.write_text("\n".join(lines), encoding="utf-8")


def runModelTraining(args: argparse.Namespace) -> None:
    outputDir = args.output
    outputDir.mkdir(parents=True, exist_ok=True)
    modelType = outputDir.name

    infoConfig = loadInfoConfig(args.info)
    imputationStrategy = resolveImputationStrategyFromArgs(args.imputationStrategy, bool(getattr(args, "missforestR", False)))
    randomSeed = resolveRandomSeed(args.seed)

    trainingFrameRaw, heldOutTestFrameRaw, sourceNote, dataSourceDescription = prepareTrainingAndHeldOutDatasets(
        infoConfig=infoConfig,
        randomSeed=randomSeed,
    )

    referenceColumns = trainingFrameRaw.columns.tolist()
    featureColumns, targetColumn = loadVariableAndTargetConfig(infoConfig, referenceColumns)
    categoricalColumns = resolveCategoricalColumnsForImputation(
        config=infoConfig,
        featureColumns=featureColumns,
        imputationStrategy=imputationStrategy,
    )

    trainingFeatures, trainingLabels = prepareFeatureAndTargetData(
        dataFrame=trainingFrameRaw,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
    )
    heldOutFeatures, heldOutLabels = prepareFeatureAndTargetData(
        dataFrame=heldOutTestFrameRaw,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
    )

    foldCount = resolveFoldCount(trainingLabels, args.folds)
    repeatCount = max(1, int(args.repeats))
    bootstrapRepetitions = max(1, int(args.bootstrapRepetitions))

    cvFoldResults, cvTrialSummary, optunaTrialsData, bestConfig, bestCvAuc = evaluateHyperParametersWithInternalValidation(
        featureFrame=trainingFeatures,
        targetArray=trainingLabels,
        featureColumns=featureColumns,
        categoricalColumns=categoricalColumns,
        foldCount=foldCount,
        repeatCount=repeatCount,
        maxEpochs=args.maxEpochs,
        patience=args.patience,
        optunaTrials=args.optunaTrials,
        imputationStrategy=imputationStrategy,
        randomSeed=randomSeed,
    )
    bestCvFoldValidationLabels, bestCvFoldValidationProbabilities = collectBestConfigValidationPredictionsForCv(
        featureFrame=trainingFeatures,
        targetArray=trainingLabels,
        featureColumns=featureColumns,
        categoricalColumns=categoricalColumns,
        bestConfig=bestConfig,
        foldCount=foldCount,
        repeatCount=repeatCount,
        maxEpochs=args.maxEpochs,
        patience=args.patience,
        imputationStrategy=imputationStrategy,
        randomSeed=randomSeed,
    )
    bestCvBootstrapAucValues = runStratifiedBootstrapMeanAucFromFolds(
        foldTrueLabels=bestCvFoldValidationLabels,
        foldScoreValues=bestCvFoldValidationProbabilities,
        repetitionCount=bootstrapRepetitions,
        randomSeed=randomSeed,
    )
    bestCvAucCiLower, bestCvAucCiUpper = calculatePercentileConfidenceInterval(bestCvBootstrapAucValues)

    preprocessingOutputDir = ROOT_DIR / "preprocessing" / modelType
    transformedTrainingFeatures, transformedFeatureNames, preprocessingParameters, imputedTrainingFeatures, _ = fitAndTransformTrainingData(
        trainingFrame=trainingFeatures,
        featureColumns=featureColumns,
        outputDir=preprocessingOutputDir,
        imputationStrategy=imputationStrategy,
        categoricalColumns=categoricalColumns,
        randomSeed=randomSeed,
    )

    transformedHeldOutFeatures, _, imputedHeldOutFeatures, heldOutImputationSummary = transformDataWithParameters(
        dataFrame=heldOutFeatures,
        preprocessingParameters=preprocessingParameters,
        allowImputation=True,
        datasetRole="test",
        outputDir=preprocessingOutputDir,
    )
    savePreparedDatasetsForModel(
        modelType=modelType,
        trainingReferenceFrame=trainingFrameRaw,
        testReferenceFrame=heldOutTestFrameRaw,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
        imputedTrainingFeatures=imputedTrainingFeatures,
        imputedTestFeatures=imputedHeldOutFeatures,
        transformedTrainingMatrix=transformedTrainingFeatures,
        transformedTestMatrix=transformedHeldOutFeatures,
        transformedFeatureNames=transformedFeatureNames,
        preprocessingRoot=ROOT_DIR / "preprocessing",
    )

    transformedTrainingFeatures, loadedTrainingFeatureNames, trainingLabels, _, persistedTrainingPath = loadPreprocessedDatasetForModel(
        modelType=modelType,
        datasetRole="train",
        targetColumn=targetColumn,
        preprocessingRoot=ROOT_DIR / "preprocessing",
    )
    transformedHeldOutFeatures, loadedTestFeatureNames, heldOutLabels, _, persistedTestPath = loadPreprocessedDatasetForModel(
        modelType=modelType,
        datasetRole="test",
        targetColumn=targetColumn,
        preprocessingRoot=ROOT_DIR / "preprocessing",
    )
    if loadedTrainingFeatureNames != transformedFeatureNames or loadedTestFeatureNames != transformedFeatureNames:
        raise ValueError("Persisted preprocessed feature layout does not match in-memory preprocessing feature layout.")
    transformedFeatureNames = [str(value) for value in loadedTrainingFeatureNames]
    if transformedHeldOutFeatures.shape[0] != len(heldOutLabels):
        raise ValueError("Mismatch while loading persisted held-out test data.")

    monitoringHistory, bestEpochCount, monitoringValidationAuc = trainMonitoringModel(
        transformedTrainingFeatures=transformedTrainingFeatures,
        trainingLabels=trainingLabels,
        bestConfig=bestConfig,
        maxEpochs=args.maxEpochs,
        patience=args.patience,
        monitorFraction=float(args.monitorFraction),
        randomSeed=randomSeed,
    )

    finalModel, finalTrainingHistory = trainFinalModelOnAllTrainingData(
        transformedTrainingFeatures=transformedTrainingFeatures,
        trainingLabels=trainingLabels,
        bestConfig=bestConfig,
        bestEpochCount=bestEpochCount,
        randomSeed=randomSeed,
    )
    finalTrainingProbabilities = np.asarray(finalModel.predictProba(transformedTrainingFeatures), dtype=float)
    finalTrainingAuc = float(calculateRocAuc(trainingLabels.astype(int), finalTrainingProbabilities))
    finalTrainingBootstrapAucValues = runStratifiedBootstrapAuc(
        trueLabels=trainingLabels.astype(int),
        scoreValues=finalTrainingProbabilities,
        repetitionCount=bootstrapRepetitions,
        randomSeed=randomSeed,
    )
    finalTrainingAucCiLower, finalTrainingAucCiUpper = calculatePercentileConfidenceInterval(
        finalTrainingBootstrapAucValues
    )

    saveDataFrameAsCsvAndXlsx(cvFoldResults, outputDir, "internal_validation_fold_results")
    saveDataFrameAsCsvAndXlsx(cvTrialSummary, outputDir, "internal_validation_trial_summary")
    saveDataFrameAsCsvAndXlsx(optunaTrialsData, outputDir, "optuna_trials")

    monitoringHistoryFrame = convertTrainingHistoryToDataFrame(monitoringHistory)
    finalTrainingHistoryFrame = convertTrainingHistoryToDataFrame(finalTrainingHistory)
    saveDataFrameAsCsvAndXlsx(monitoringHistoryFrame, outputDir, "monitoring_training_history")
    saveDataFrameAsCsvAndXlsx(finalTrainingHistoryFrame, outputDir, "final_training_history")

    bestHyperParameterFrame = saveBestHyperParameters(
        outputDir=outputDir,
        bestConfig=bestConfig,
        bestCvAuc=bestCvAuc,
        bestCvAucCiLower=bestCvAucCiLower,
        bestCvAucCiUpper=bestCvAucCiUpper,
        finalTrainingAuc=finalTrainingAuc,
        finalTrainingAucCiLower=finalTrainingAucCiLower,
        finalTrainingAucCiUpper=finalTrainingAucCiUpper,
        bootstrapRepetitions=bootstrapRepetitions,
        bestEpochCount=bestEpochCount,
    )

    createInternalValidationPlot(cvTrialSummary, outputDir / "internal_validation_auc.svg")
    createTrainingValidationPlot(monitoringHistory, outputDir / "training_validation_auc.svg")
    createFinalTrainingPlot(finalTrainingHistory, outputDir / "final_training_auc.svg")

    saveModelArtifact(
        model=finalModel,
        preprocessingParameters=preprocessingParameters,
        transformedFeatureNames=transformedFeatureNames,
        outputDir=outputDir,
        targetColumn=targetColumn,
        bestConfig=bestConfig,
        bestCvAuc=bestCvAuc,
        bestCvAucCiLower=bestCvAucCiLower,
        bestCvAucCiUpper=bestCvAucCiUpper,
        bestEpochCount=bestEpochCount,
        finalTrainingAuc=finalTrainingAuc,
        finalTrainingAucCiLower=finalTrainingAucCiLower,
        finalTrainingAucCiUpper=finalTrainingAucCiUpper,
        bootstrapRepetitions=bootstrapRepetitions,
        monitoringValidationAuc=monitoringValidationAuc,
    )
    trainingShapPath = saveTrainingShapBeeswarm(
        model=finalModel,
        modelType=modelType,
        modelFamily="mlp",
        rawFeatureFrame=imputedTrainingFeatures,
        transformedFeatures=transformedTrainingFeatures,
        transformedFeatureNames=transformedFeatureNames,
        trainingLabels=trainingLabels,
        outputRoot=ROOT_DIR / "xai",
        randomSeed=randomSeed,
    )

    writeTrainingSummary(
        outputPath=outputDir / "mlp_training_report.txt",
        dataSourceDescription=dataSourceDescription,
        sourceNote=sourceNote,
        randomSeed=randomSeed,
        imputationStrategy=imputationStrategy,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
        trainingLabels=trainingLabels,
        heldOutLabels=heldOutLabels,
        foldCount=foldCount,
        repeatCount=repeatCount,
        optunaTrials=int(args.optunaTrials),
        bestConfig=bestConfig,
        bestCvAuc=bestCvAuc,
        bestCvAucCiLower=bestCvAucCiLower,
        bestCvAucCiUpper=bestCvAucCiUpper,
        bestEpochCount=bestEpochCount,
        finalTrainingAuc=finalTrainingAuc,
        finalTrainingAucCiLower=finalTrainingAucCiLower,
        finalTrainingAucCiUpper=finalTrainingAucCiUpper,
        bootstrapRepetitions=bootstrapRepetitions,
        monitoringValidationAuc=monitoringValidationAuc,
    )

    testPreprocessingText = [
        "Held-out Test Preprocessing Summary",
        "===============================",
        "",
        f"Rows: {len(heldOutLabels)}",
        f"Imputation strategy selected for training data: {imputationStrategy}",
        f"Transformed feature count: {len(transformedFeatureNames)}",
        f"Preprocessed training dataset loaded from: {persistedTrainingPath}",
        f"Preprocessed test dataset loaded from: {persistedTestPath}",
        "Imputation in test data uses preprocessing parameters fitted on training data.",
        f"Columns with missing values in held-out test set: {int((heldOutImputationSummary['MissingCount'] > 0).sum())}",
    ]
    (outputDir / "held_out_test_preprocessing.txt").write_text("\n".join(testPreprocessingText), encoding="utf-8")

    with pd.ExcelWriter(outputDir / "mlp_results.xlsx") as writer:
        cvFoldResults.to_excel(writer, sheet_name="cv_fold_results", index=False)
        cvTrialSummary.to_excel(writer, sheet_name="cv_trial_summary", index=False)
        optunaTrialsData.to_excel(writer, sheet_name="optuna_trials", index=False)
        bestHyperParameterFrame.to_excel(writer, sheet_name="best_hyperparameters", index=False)
        monitoringHistoryFrame.to_excel(writer, sheet_name="monitoring_history", index=False)
        finalTrainingHistoryFrame.to_excel(writer, sheet_name="final_training_history", index=False)

    persistSplitDatasets(
        trainingFrame=trainingFrameRaw,
        heldOutTestFrame=heldOutTestFrameRaw,
        outputDir=outputDir,
    )

    print(f"Outputs written to: {outputDir.resolve()}")
    print(f"Training SHAP beeswarm written to: {trainingShapPath.resolve()}")


def main() -> None:
    args = parseArgs()
    try:
        runModelTraining(args)
    except ImportError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
