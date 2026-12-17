#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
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
    saveLogisticRegressionWeightArtifact,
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

DEFAULT_OUTPUT_DIR = Path("results") / "regularised_logistic_regression"
DEFAULT_MAX_ITER = 1000
DEFAULT_BOOTSTRAP_REPETITIONS = 1000


@dataclass
class RegularisedLogisticRegressionHyperParameterConfig:
    solver: str
    classWeightMode: str
    inverseRegularizationStrength: float
    l1Ratio: float

    def getClassWeight(self) -> str | None:
        return "balanced" if str(self.classWeightMode) == "balanced" else None

    def getPenalty(self) -> str:
        return "elasticnet" if str(self.solver) == "saga" else "l2"

    def getL1Ratio(self) -> float | None:
        if self.getPenalty() == "elasticnet":
            return float(self.l1Ratio)
        return None

    def toDict(self) -> Dict[str, object]:
        return {
            "solver": str(self.solver),
            "class_weight": self.getClassWeight(),
            "class_weight_mode": str(self.classWeightMode),
            "penalty": self.getPenalty(),
            "C": float(self.inverseRegularizationStrength),
            "l1_ratio": self.getL1Ratio(),
            "raw_l1_ratio": float(self.l1Ratio),
        }


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and internally validate a regularised logistic regression model.")
    parser.add_argument("--info", type=Path, default=Path("info.json"), help="Path to info.json.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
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
        "--maxIter",
        type=int,
        default=DEFAULT_MAX_ITER,
        help="Maximum iterations used by sklearn LogisticRegression.",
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
            "Optuna is required for regularised logistic regression hyperparameter search but is not installed. "
            "Install it in the project environment before running model training."
        ) from error
    return optuna


def importLogisticRegressionClass():
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as error:
        raise ImportError(
            "scikit-learn LogisticRegression is required for this script but is not installed. "
            "Install it in the project environment before running model training."
        ) from error
    return LogisticRegression


def createHyperParameterConfigFromTrial(trial) -> RegularisedLogisticRegressionHyperParameterConfig:
    return RegularisedLogisticRegressionHyperParameterConfig(
        solver=str(trial.suggest_categorical("solver", ["lbfgs", "newton-cg", "saga"])),
        classWeightMode=str(trial.suggest_categorical("class_weight_mode", ["none", "balanced"])),
        inverseRegularizationStrength=float(trial.suggest_float("C", 1e-3, 1e2, log=True)),
        l1Ratio=float(trial.suggest_float("l1_ratio", 0.0, 1.0)),
    )


def createHyperParameterConfigFromDict(paramDict: Dict[str, object]) -> RegularisedLogisticRegressionHyperParameterConfig:
    if "class_weight_mode" in paramDict:
        classWeightMode = str(paramDict.get("class_weight_mode", "none"))
    else:
        classWeightRaw = paramDict.get("class_weight", None)
        classWeightMode = "balanced" if str(classWeightRaw) == "balanced" else "none"

    inverseRegularizationStrength = float(paramDict.get("C", 1.0))
    l1Ratio = float(paramDict.get("l1_ratio", paramDict.get("raw_l1_ratio", 0.5)))

    return RegularisedLogisticRegressionHyperParameterConfig(
        solver=str(paramDict.get("solver", "lbfgs")),
        classWeightMode=classWeightMode,
        inverseRegularizationStrength=inverseRegularizationStrength,
        l1Ratio=l1Ratio,
    )


def createLogisticRegressionClassifier(
    config: RegularisedLogisticRegressionHyperParameterConfig,
    maxIter: int,
    randomSeed: int,
) -> object:
    LogisticRegression = importLogisticRegressionClass()
    penalty = config.getPenalty()
    return LogisticRegression(
        penalty=penalty,
        solver=str(config.solver),
        class_weight=config.getClassWeight(),
        C=float(config.inverseRegularizationStrength),
        l1_ratio=config.getL1Ratio(),
        max_iter=max(100, int(maxIter)),
        fit_intercept=True,
        random_state=int(randomSeed),
    )


def predictPositiveClassProbability(model: object, featureMatrix: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(featureMatrix), dtype=float)
    if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
        return probabilities[:, 1]
    return probabilities.reshape(-1)


def createSingleStepHistory(trainingAuc: float, validationAuc: float) -> Dict[str, List[float]]:
    return {
        "epoch": [1.0],
        "trainingLoss": [float("nan")],
        "validationLoss": [float("nan")],
        "trainingAuc": [float(trainingAuc)],
        "validationAuc": [float(validationAuc)],
        "bestValidationAuc": [float(validationAuc)],
        "bestEpoch": [1.0],
    }


def evaluateHyperParametersWithInternalValidation(
    featureFrame: pd.DataFrame,
    targetArray: np.ndarray,
    featureColumns: List[str],
    categoricalColumns: Optional[List[str]],
    foldCount: int,
    repeatCount: int,
    optunaTrials: int,
    imputationStrategy: str,
    maxIter: int,
    randomSeed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, RegularisedLogisticRegressionHyperParameterConfig, float]:
    randomSeed = resolveRandomSeed(randomSeed)
    optuna = importOptunaModule()

    folds = createRepeatedStratifiedFolds(targetArray, foldCount, repeatCount, randomSeed)
    foldRows: List[Dict[str, object]] = []
    trialRows: List[Dict[str, object]] = []

    def objective(trial) -> float:
        config = createHyperParameterConfigFromTrial(trial)
        configDict = config.toDict()
        validationAucValues: List[float] = []
        trainingAucValues: List[float] = []

        for repeatIndex, foldIndex, trainingIndices, validationIndices in folds:
            foldTrainingFeatures = featureFrame.iloc[trainingIndices].reset_index(drop=True)
            foldValidationFeatures = featureFrame.iloc[validationIndices].reset_index(drop=True)
            foldTrainingLabels = targetArray[trainingIndices].astype(int)
            foldValidationLabels = targetArray[validationIndices].astype(int)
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

            model = createLogisticRegressionClassifier(
                config=config,
                maxIter=maxIter,
                randomSeed=foldSeed,
            )
            model.fit(transformedTraining, foldTrainingLabels)

            trainingProbabilities = predictPositiveClassProbability(model, transformedTraining)
            validationProbabilities = predictPositiveClassProbability(model, transformedValidation)
            trainingAuc = calculateRocAuc(foldTrainingLabels, trainingProbabilities)
            validationAuc = calculateRocAuc(foldValidationLabels, validationProbabilities)

            trainingAucValues.append(float(trainingAuc))
            validationAucValues.append(float(validationAuc))
            foldRows.append(
                {
                    "trialNumber": int(trial.number),
                    "repeat": int(repeatIndex),
                    "fold": int(foldIndex),
                    **configDict,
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
                **configDict,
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
    bestConfig: RegularisedLogisticRegressionHyperParameterConfig,
    monitorFraction: float,
    maxIter: int,
    randomSeed: int,
) -> Tuple[object, Dict[str, List[float]], float]:
    randomSeed = resolveRandomSeed(randomSeed)
    monitorIndices = chooseStratifiedSubsetIndices(trainingLabels, monitorFraction, randomSeed)
    trainingMask = np.ones(len(trainingLabels), dtype=bool)
    trainingMask[monitorIndices] = False

    developmentFeatures = transformedTrainingFeatures[trainingMask]
    developmentLabels = trainingLabels[trainingMask].astype(int)
    monitorFeatures = transformedTrainingFeatures[monitorIndices]
    monitorLabels = trainingLabels[monitorIndices].astype(int)

    model = createLogisticRegressionClassifier(
        config=bestConfig,
        maxIter=maxIter,
        randomSeed=randomSeed,
    )
    model.fit(developmentFeatures, developmentLabels)

    trainingProbabilities = predictPositiveClassProbability(model, developmentFeatures)
    monitorProbabilities = predictPositiveClassProbability(model, monitorFeatures)
    trainingAuc = calculateRocAuc(developmentLabels, trainingProbabilities)
    monitorAuc = calculateRocAuc(monitorLabels, monitorProbabilities)
    history = createSingleStepHistory(trainingAuc=float(trainingAuc), validationAuc=float(monitorAuc))
    return model, history, float(monitorAuc)


def trainFinalModelOnAllTrainingData(
    transformedTrainingFeatures: np.ndarray,
    trainingLabels: np.ndarray,
    bestConfig: RegularisedLogisticRegressionHyperParameterConfig,
    maxIter: int,
    randomSeed: int,
) -> Tuple[object, Dict[str, List[float]]]:
    randomSeed = resolveRandomSeed(randomSeed)
    finalModel = createLogisticRegressionClassifier(
        config=bestConfig,
        maxIter=maxIter,
        randomSeed=randomSeed,
    )
    finalModel.fit(transformedTrainingFeatures, trainingLabels.astype(int))

    trainingProbabilities = predictPositiveClassProbability(finalModel, transformedTrainingFeatures)
    trainingAuc = calculateRocAuc(trainingLabels.astype(int), trainingProbabilities)
    history = createSingleStepHistory(trainingAuc=float(trainingAuc), validationAuc=float("nan"))
    history["bestValidationAuc"] = [float("nan")]
    history["bestEpoch"] = [1.0]
    return finalModel, history


def collectBestConfigValidationPredictionsForCv(
    featureFrame: pd.DataFrame,
    targetArray: np.ndarray,
    featureColumns: List[str],
    categoricalColumns: Optional[List[str]],
    bestConfig: RegularisedLogisticRegressionHyperParameterConfig,
    foldCount: int,
    repeatCount: int,
    imputationStrategy: str,
    maxIter: int,
    randomSeed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    randomSeed = resolveRandomSeed(randomSeed)
    folds = createRepeatedStratifiedFolds(targetArray, foldCount, repeatCount, randomSeed)

    foldValidationLabels: List[np.ndarray] = []
    foldValidationProbabilities: List[np.ndarray] = []

    for _, _, trainingIndices, validationIndices in folds:
        foldTrainingFeatures = featureFrame.iloc[trainingIndices].reset_index(drop=True)
        foldValidationFeatures = featureFrame.iloc[validationIndices].reset_index(drop=True)
        foldTrainingLabels = targetArray[trainingIndices].astype(int)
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

        model = createLogisticRegressionClassifier(
            config=bestConfig,
            maxIter=maxIter,
            randomSeed=foldSeed,
        )
        model.fit(transformedTraining, foldTrainingLabels)

        foldValidationLabels.append(foldValidationLabelsCurrent)
        foldValidationProbabilities.append(
            np.asarray(predictPositiveClassProbability(model, transformedValidation), dtype=float)
        )

    return foldValidationLabels, foldValidationProbabilities


def saveBestHyperParameters(
    outputDir: Path,
    bestConfig: RegularisedLogisticRegressionHyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    maxIter: int,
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
        "selectedIterationsForFinalTraining": 1,
        "maxIter": int(maxIter),
        "objective": "binary logistic",
    }
    bestHyperParameters = pd.DataFrame([row])
    saveDataFrameAsCsvAndXlsx(bestHyperParameters, outputDir, "best_hyperparameters")

    lines = [
        "Best Hyperparameters (Optuna) - Regularised Logistic Regression",
        "================================================================",
        "",
        f"solver: {bestConfig.solver}",
        f"class_weight: {bestConfig.getClassWeight()}",
        f"penalty: {bestConfig.getPenalty()}",
        f"C: {float(bestConfig.inverseRegularizationStrength):.6f}",
        f"l1_ratio (effective): {bestConfig.getL1Ratio()}",
        f"l1_ratio (sampled raw): {float(bestConfig.l1Ratio):.6f}",
        f"maxIter: {int(maxIter)}",
        f"bestMeanValidationAuc: {bestCvAuc:.4f}",
        f"bestMeanValidationAuc95Ci: [{bestCvAucCiLower:.4f}, {bestCvAucCiUpper:.4f}]",
        f"finalTrainingAuc: {finalTrainingAuc:.4f}",
        f"finalTrainingAuc95Ci: [{finalTrainingAucCiLower:.4f}, {finalTrainingAucCiUpper:.4f}]",
        f"aucCiBootstrapRepetitions: {int(bootstrapRepetitions)}",
        "selectedIterationsForFinalTraining: 1",
        "objective: binary logistic",
    ]
    (outputDir / "best_hyperparameters.txt").write_text("\n".join(lines), encoding="utf-8")
    return bestHyperParameters


def saveModelArtifact(
    model: object,
    preprocessingParameters: Dict[str, object],
    transformedFeatureNames: List[str],
    outputDir: Path,
    targetColumn: str,
    bestConfig: RegularisedLogisticRegressionHyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    monitoringValidationAuc: float,
    maxIter: int,
) -> None:
    outputDir.mkdir(parents=True, exist_ok=True)
    serializablePreprocessingParameters = getSerializablePreprocessingParameters(preprocessingParameters)

    artifactFileName = "regularised_logistic_regression_model.pkl"
    weightsFileName = "regularised_logistic_regression_weights.npz"
    saveLogisticRegressionWeightArtifact(model, outputDir / weightsFileName)
    with (outputDir / artifactFileName).open("wb") as artifactFile:
        pickle.dump(model, artifactFile)

    metadata = {
        "modelFamily": "regularised_logistic_regression",
        "objective": "binary logistic",
        "targetColumn": targetColumn,
        "transformedFeatureNames": transformedFeatureNames,
        "bestHyperParameters": bestConfig.toDict(),
        "bestMeanValidationAuc": bestCvAuc,
        "bestMeanValidationAuc95Ci": [float(bestCvAucCiLower), float(bestCvAucCiUpper)],
        "finalTrainingAuc": float(finalTrainingAuc),
        "finalTrainingAuc95Ci": [float(finalTrainingAucCiLower), float(finalTrainingAucCiUpper)],
        "aucCiBootstrapRepetitions": int(bootstrapRepetitions),
        "selectedIterationsForFinalTraining": 1,
        "maxIter": int(maxIter),
        "monitoringValidationAuc": monitoringValidationAuc,
        "imputationStrategy": serializablePreprocessingParameters["imputationStrategy"],
        "preprocessingParameters": serializablePreprocessingParameters,
        "modelArtifactFile": artifactFileName,
        "modelWeightsFile": weightsFileName,
        "modelArtifactType": "pickle_model",
        "modelWeightsArtifactType": "numpy_logistic_coefficients",
    }
    (outputDir / "regularised_logistic_regression_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )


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
    bestConfig: RegularisedLogisticRegressionHyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    monitoringValidationAuc: float,
    maxIter: int,
) -> None:
    lines = [
        "Regularised Logistic Regression Training Report",
        "==============================================",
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
        "Selected iterations for final model: 1",
        f"maxIter (solver convergence limit): {int(maxIter)}",
        f"Penalty (best config): {bestConfig.getPenalty()}",
        f"C (best config): {float(bestConfig.inverseRegularizationStrength):.6f}",
        f"l1_ratio (effective best config): {bestConfig.getL1Ratio()}",
        "Objective: binary logistic",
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
    maxIter = max(100, int(args.maxIter))
    bootstrapRepetitions = max(1, int(args.bootstrapRepetitions))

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

    cvFoldResults, cvTrialSummary, optunaTrialsData, bestConfig, bestCvAuc = evaluateHyperParametersWithInternalValidation(
        featureFrame=trainingFeatures,
        targetArray=trainingLabels,
        featureColumns=featureColumns,
        categoricalColumns=categoricalColumns,
        foldCount=foldCount,
        repeatCount=repeatCount,
        optunaTrials=int(args.optunaTrials),
        imputationStrategy=imputationStrategy,
        maxIter=maxIter,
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
        imputationStrategy=imputationStrategy,
        maxIter=maxIter,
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

    _, monitoringHistory, monitoringValidationAuc = trainMonitoringModel(
        transformedTrainingFeatures=transformedTrainingFeatures,
        trainingLabels=trainingLabels,
        bestConfig=bestConfig,
        monitorFraction=float(args.monitorFraction),
        maxIter=maxIter,
        randomSeed=randomSeed,
    )

    finalModel, finalTrainingHistory = trainFinalModelOnAllTrainingData(
        transformedTrainingFeatures=transformedTrainingFeatures,
        trainingLabels=trainingLabels,
        bestConfig=bestConfig,
        maxIter=maxIter,
        randomSeed=randomSeed,
    )
    finalTrainingProbabilities = np.asarray(
        predictPositiveClassProbability(finalModel, transformedTrainingFeatures),
        dtype=float,
    )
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
        maxIter=maxIter,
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
        finalTrainingAuc=finalTrainingAuc,
        finalTrainingAucCiLower=finalTrainingAucCiLower,
        finalTrainingAucCiUpper=finalTrainingAucCiUpper,
        bootstrapRepetitions=bootstrapRepetitions,
        monitoringValidationAuc=monitoringValidationAuc,
        maxIter=maxIter,
    )
    trainingShapPath = saveTrainingShapBeeswarm(
        model=finalModel,
        modelType=modelType,
        modelFamily="regularised_logistic_regression",
        rawFeatureFrame=imputedTrainingFeatures,
        transformedFeatures=transformedTrainingFeatures,
        transformedFeatureNames=transformedFeatureNames,
        trainingLabels=trainingLabels,
        outputRoot=ROOT_DIR / "xai",
        randomSeed=randomSeed,
    )

    writeTrainingSummary(
        outputPath=outputDir / "regularised_logistic_regression_training_report.txt",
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
        finalTrainingAuc=finalTrainingAuc,
        finalTrainingAucCiLower=finalTrainingAucCiLower,
        finalTrainingAucCiUpper=finalTrainingAucCiUpper,
        bootstrapRepetitions=bootstrapRepetitions,
        monitoringValidationAuc=monitoringValidationAuc,
        maxIter=maxIter,
    )

    testPreprocessingText = [
        "Held-out Test Preprocessing Summary",
        "===============================",
        "",
        f"Rows: {len(heldOutLabels)}",
        f"Imputation strategy selected for training data: {imputationStrategy}",
        "Numeric scaling enabled for regularised logistic regression.",
        f"Transformed feature count: {len(transformedFeatureNames)}",
        f"Preprocessed training dataset loaded from: {persistedTrainingPath}",
        f"Preprocessed test dataset loaded from: {persistedTestPath}",
        "Imputation in test data uses preprocessing parameters fitted on training data.",
        f"Columns with missing values in held-out test set: {int((heldOutImputationSummary['MissingCount'] > 0).sum())}",
    ]
    (outputDir / "held_out_test_preprocessing.txt").write_text("\n".join(testPreprocessingText), encoding="utf-8")

    with pd.ExcelWriter(outputDir / "regularised_logistic_regression_results.xlsx") as writer:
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
