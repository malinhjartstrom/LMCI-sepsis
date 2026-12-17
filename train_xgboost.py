#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
    convertTrainingHistoryToDataFrame,
    createFinalTrainingPlot,
    createInternalValidationPlot,
    createRepeatedStratifiedFolds,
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

DEFAULT_OUTPUT_DIR = Path("results") / "xgboost"
DEFAULT_BOOSTING_ROUNDS = 200
DEFAULT_EARLY_STOPPING_ROUNDS = 20
DEFAULT_BOOTSTRAP_REPETITIONS = 1000


@dataclass
class XgboostHyperParameterConfig:
    maxDepth: int
    learningRate: float
    subsample: float
    minSplitLoss: float
    minChildWeight: float
    regLambda: float
    regAlpha: float
    scalePosWeight: float

    def toDict(self) -> Dict[str, object]:
        return {
            "max_depth": int(self.maxDepth),
            "learning_rate": float(self.learningRate),
            "subsample": float(self.subsample),
            "min_split_loss": float(self.minSplitLoss),
            "min_child_weight": float(self.minChildWeight),
            "reg_lambda": float(self.regLambda),
            "reg_alpha": float(self.regAlpha),
            "scale_pos_weight": float(self.scalePosWeight),
        }


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and internally validate an XGBoost model.")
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
        "--nEstimators",
        type=int,
        default=DEFAULT_BOOSTING_ROUNDS,
        help="Maximum number of boosting rounds.",
    )
    parser.add_argument(
        "--earlyStoppingRounds",
        type=int,
        default=DEFAULT_EARLY_STOPPING_ROUNDS,
        help="Early stopping rounds for monitoring/final fit.",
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
            "Optuna is required for XGBoost hyperparameter search but is not installed. "
            "Install it in the project environment before running model training."
        ) from error
    return optuna


def importXgboostModule():
    try:
        import xgboost as xgb  # type: ignore
    except ImportError as error:
        raise ImportError(
            "xgboost is required for this script but is not installed. "
            "Install it in the project environment before running model training."
        ) from error
    return xgb


def createHyperParameterConfigFromTrial(trial) -> XgboostHyperParameterConfig:
    return XgboostHyperParameterConfig(
        maxDepth=int(trial.suggest_int("max_depth", 2, 10)),
        learningRate=float(trial.suggest_float("learning_rate", 1e-3, 0.3, log=True)),
        subsample=float(trial.suggest_float("subsample", 0.5, 1.0)),
        minSplitLoss=float(trial.suggest_float("min_split_loss", 0.0, 10.0)),
        minChildWeight=float(trial.suggest_float("min_child_weight", 1e-2, 20.0, log=True)),
        regLambda=float(trial.suggest_float("reg_lambda", 1e-6, 1e2, log=True)),
        regAlpha=float(trial.suggest_float("reg_alpha", 1e-6, 1e1, log=True)),
        scalePosWeight=float(trial.suggest_float("scale_pos_weight", 0.2, 20.0, log=True)),
    )


def createHyperParameterConfigFromDict(paramDict: Dict[str, object]) -> XgboostHyperParameterConfig:
    return XgboostHyperParameterConfig(
        maxDepth=int(paramDict["max_depth"]),
        learningRate=float(paramDict["learning_rate"]),
        subsample=float(paramDict["subsample"]),
        minSplitLoss=float(paramDict["min_split_loss"]),
        minChildWeight=float(paramDict["min_child_weight"]),
        regLambda=float(paramDict["reg_lambda"]),
        regAlpha=float(paramDict["reg_alpha"]),
        scalePosWeight=float(paramDict["scale_pos_weight"]),
    )


def createXgboostClassifier(
    xgbModule,
    config: XgboostHyperParameterConfig,
    randomSeed: int,
    nEstimators: int,
    earlyStoppingRounds: Optional[int],
) -> object:
    classifierKwargs = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "n_estimators": max(1, int(nEstimators)),
        "max_depth": int(config.maxDepth),
        "learning_rate": float(config.learningRate),
        "subsample": float(config.subsample),
        "gamma": float(config.minSplitLoss),
        "min_child_weight": float(config.minChildWeight),
        "reg_lambda": float(config.regLambda),
        "reg_alpha": float(config.regAlpha),
        "scale_pos_weight": float(config.scalePosWeight),
        "random_state": int(randomSeed),
        "n_jobs": -1,
        "tree_method": "hist",
    }
    if earlyStoppingRounds is not None:
        classifierKwargs["early_stopping_rounds"] = max(1, int(earlyStoppingRounds))
    return xgbModule.XGBClassifier(**classifierKwargs)


def predictPositiveClassProbability(model: object, featureMatrix: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(featureMatrix), dtype=float)
    if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
        return probabilities[:, 1]
    return probabilities.reshape(-1)


def resolveBestBoostingRound(model: object, fallbackRounds: int) -> int:
    bestIteration = getattr(model, "best_iteration", None)
    if bestIteration is None:
        return max(1, int(fallbackRounds))
    return max(1, int(bestIteration) + 1)


def selectBoostingRoundsFromCv(foldBoostingRounds: List[int]) -> int:
    if not foldBoostingRounds:
        raise ValueError("No CV boosting-round values were collected.")
    rounds = np.asarray(foldBoostingRounds, dtype=float)
    finiteRounds = rounds[np.isfinite(rounds)]
    if finiteRounds.size == 0:
        raise ValueError("No finite CV boosting-round values were collected.")
    return max(1, int(round(float(np.median(finiteRounds)))))


def extractEvaluationHistory(model: object, hasValidation: bool) -> Dict[str, List[float]]:
    evalResults = model.evals_result()
    trainingAuc = [float(value) for value in evalResults.get("validation_0", {}).get("auc", [])]
    if hasValidation:
        validationAuc = [float(value) for value in evalResults.get("validation_1", {}).get("auc", [])]
    else:
        validationAuc = [float("nan")] * len(trainingAuc)

    if not trainingAuc:
        trainingAuc = [float("nan")]
        validationAuc = [float("nan")]

    epochValues = [float(index + 1) for index in range(len(trainingAuc))]
    finiteValidation = np.asarray(validationAuc, dtype=float)
    if np.isfinite(finiteValidation).any():
        bestEpoch = int(np.nanargmax(finiteValidation) + 1)
        bestValidationAuc = float(np.nanmax(finiteValidation))
    else:
        bestEpoch = int(len(trainingAuc))
        bestValidationAuc = float("nan")

    return {
        "epoch": epochValues,
        "trainingLoss": [float("nan")] * len(trainingAuc),
        "validationLoss": [float("nan")] * len(trainingAuc),
        "trainingAuc": trainingAuc,
        "validationAuc": validationAuc,
        "bestValidationAuc": [bestValidationAuc],
        "bestEpoch": [float(bestEpoch)],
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
    nEstimators: int,
    earlyStoppingRounds: int,
    randomSeed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, XgboostHyperParameterConfig, float]:
    randomSeed = resolveRandomSeed(randomSeed)
    optuna = importOptunaModule()
    xgb = importXgboostModule()

    folds = createRepeatedStratifiedFolds(targetArray, foldCount, repeatCount, randomSeed)
    foldRows: List[Dict[str, object]] = []
    trialRows: List[Dict[str, object]] = []

    def objective(trial) -> float:
        config = createHyperParameterConfigFromTrial(trial)
        validationAucValues: List[float] = []
        trainingAucValues: List[float] = []
        configDict = config.toDict()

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
                scaleNumeric=False,
            )
            transformedValidation, _, _, _ = transformDataWithParameters(
                dataFrame=foldValidationFeatures,
                preprocessingParameters=preprocessingParameters,
                allowImputation=True,
                datasetRole="validation",
                outputDir=None,
            )

            model = createXgboostClassifier(
                xgbModule=xgb,
                config=config,
                randomSeed=foldSeed,
                nEstimators=nEstimators,
                earlyStoppingRounds=earlyStoppingRounds,
            )
            model.fit(
                transformedTraining,
                foldTrainingLabels,
                eval_set=[(transformedTraining, foldTrainingLabels), (transformedValidation, foldValidationLabels)],
                verbose=False,
            )
            foldBestBoostingRounds = resolveBestBoostingRound(model, nEstimators)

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
                    "bestBoostingRounds": int(foldBestBoostingRounds),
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

def trainFinalModelOnAllTrainingData(
    transformedTrainingFeatures: np.ndarray,
    trainingLabels: np.ndarray,
    bestConfig: XgboostHyperParameterConfig,
    selectedBoostingRounds: int,
    randomSeed: int,
) -> Tuple[object, Dict[str, List[float]]]:
    randomSeed = resolveRandomSeed(randomSeed)
    xgb = importXgboostModule()

    rounds = max(1, int(selectedBoostingRounds))
    finalModel = createXgboostClassifier(
        xgbModule=xgb,
        config=bestConfig,
        randomSeed=randomSeed,
        nEstimators=rounds,
        earlyStoppingRounds=None,
    )
    finalModel.fit(
        transformedTrainingFeatures,
        trainingLabels.astype(int),
        eval_set=[(transformedTrainingFeatures, trainingLabels.astype(int))],
        verbose=False,
    )
    history = extractEvaluationHistory(finalModel, hasValidation=False)
    history["bestEpoch"] = [float(rounds)]
    history["bestValidationAuc"] = [float("nan")]
    return finalModel, history


def collectBestConfigValidationPredictionsForCv(
    featureFrame: pd.DataFrame,
    targetArray: np.ndarray,
    featureColumns: List[str],
    categoricalColumns: Optional[List[str]],
    bestConfig: XgboostHyperParameterConfig,
    foldCount: int,
    repeatCount: int,
    imputationStrategy: str,
    nEstimators: int,
    earlyStoppingRounds: int,
    randomSeed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], pd.DataFrame]:
    randomSeed = resolveRandomSeed(randomSeed)
    xgb = importXgboostModule()
    folds = createRepeatedStratifiedFolds(targetArray, foldCount, repeatCount, randomSeed)

    foldValidationLabels: List[np.ndarray] = []
    foldValidationProbabilities: List[np.ndarray] = []
    boostingRoundRows: List[Dict[str, object]] = []

    for repeatIndex, foldIndex, trainingIndices, validationIndices in folds:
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
            scaleNumeric=False,
        )
        transformedValidation, _, _, _ = transformDataWithParameters(
            dataFrame=foldValidationFeatures,
            preprocessingParameters=preprocessingParameters,
            allowImputation=True,
            datasetRole="validation",
            outputDir=None,
        )

        model = createXgboostClassifier(
            xgbModule=xgb,
            config=bestConfig,
            randomSeed=foldSeed,
            nEstimators=nEstimators,
            earlyStoppingRounds=earlyStoppingRounds,
        )
        model.fit(
            transformedTraining,
            foldTrainingLabels,
            eval_set=[(transformedTraining, foldTrainingLabels), (transformedValidation, foldValidationLabelsCurrent)],
            verbose=False,
        )
        bestBoostingRounds = resolveBestBoostingRound(model, nEstimators)
        boostingRoundRows.append(
            {
                "repeat": int(repeatIndex),
                "fold": int(foldIndex),
                "bestBoostingRounds": int(bestBoostingRounds),
                "maxBoostingRounds": int(nEstimators),
                "earlyStoppingRounds": int(earlyStoppingRounds),
            }
        )
        foldValidationLabels.append(foldValidationLabelsCurrent)
        foldValidationProbabilities.append(
            np.asarray(predictPositiveClassProbability(model, transformedValidation), dtype=float)
        )

    boostingRoundsFrame = pd.DataFrame(boostingRoundRows)
    return foldValidationLabels, foldValidationProbabilities, boostingRoundsFrame


def saveBestHyperParameters(
    outputDir: Path,
    bestConfig: XgboostHyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    selectedBoostingRounds: int,
    nEstimators: int,
    earlyStoppingRounds: int,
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
        "selectedBoostingRoundsForFinalTraining": int(selectedBoostingRounds),
        "boostingRoundSelection": "median_best_iteration_plus_one_across_best_config_cv_folds",
        "maxBoostingRounds": int(nEstimators),
        "earlyStoppingRounds": int(earlyStoppingRounds),
        "objective": "binary:logistic",
    }
    bestHyperParameters = pd.DataFrame([row])
    saveDataFrameAsCsvAndXlsx(bestHyperParameters, outputDir, "best_hyperparameters")

    lines = [
        "Best Hyperparameters (Optuna) - XGBoost",
        "=======================================",
        "",
        f"max_depth: {bestConfig.maxDepth}",
        f"learning_rate: {bestConfig.learningRate:.6f}",
        f"subsample: {bestConfig.subsample:.6f}",
        f"min_split_loss: {bestConfig.minSplitLoss:.6f}",
        f"min_child_weight: {bestConfig.minChildWeight:.6f}",
        f"reg_lambda: {bestConfig.regLambda:.6e}",
        f"reg_alpha: {bestConfig.regAlpha:.6e}",
        f"scale_pos_weight: {bestConfig.scalePosWeight:.6f}",
        f"bestMeanValidationAuc: {bestCvAuc:.4f}",
        f"bestMeanValidationAuc95Ci: [{bestCvAucCiLower:.4f}, {bestCvAucCiUpper:.4f}]",
        f"finalTrainingAuc: {finalTrainingAuc:.4f}",
        f"finalTrainingAuc95Ci: [{finalTrainingAucCiLower:.4f}, {finalTrainingAucCiUpper:.4f}]",
        f"aucCiBootstrapRepetitions: {int(bootstrapRepetitions)}",
        f"selectedBoostingRoundsForFinalTraining: {selectedBoostingRounds}",
        "boostingRoundSelection: median best_iteration+1 across CV folds for the best hyperparameter configuration",
        f"maxBoostingRounds: {nEstimators}",
        f"earlyStoppingRounds: {earlyStoppingRounds}",
        "objective: binary:logistic",
    ]
    (outputDir / "best_hyperparameters.txt").write_text("\n".join(lines), encoding="utf-8")
    return bestHyperParameters


def saveModelArtifact(
    model: object,
    preprocessingParameters: Dict[str, object],
    transformedFeatureNames: List[str],
    outputDir: Path,
    targetColumn: str,
    bestConfig: XgboostHyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    selectedBoostingRounds: int,
    nEstimators: int,
    earlyStoppingRounds: int,
) -> None:
    outputDir.mkdir(parents=True, exist_ok=True)
    serializablePreprocessingParameters = getSerializablePreprocessingParameters(preprocessingParameters)

    artifactFileName = "xgboost_model.json"
    model.save_model(outputDir / artifactFileName)

    metadata = {
        "modelFamily": "xgboost",
        "objective": "binary:logistic",
        "targetColumn": targetColumn,
        "transformedFeatureNames": transformedFeatureNames,
        "bestHyperParameters": bestConfig.toDict(),
        "bestMeanValidationAuc": bestCvAuc,
        "bestMeanValidationAuc95Ci": [float(bestCvAucCiLower), float(bestCvAucCiUpper)],
        "finalTrainingAuc": float(finalTrainingAuc),
        "finalTrainingAuc95Ci": [float(finalTrainingAucCiLower), float(finalTrainingAucCiUpper)],
        "aucCiBootstrapRepetitions": int(bootstrapRepetitions),
        "selectedBoostingRoundsForFinalTraining": int(selectedBoostingRounds),
        "boostingRoundSelection": "median_best_iteration_plus_one_across_best_config_cv_folds",
        "maxBoostingRounds": int(nEstimators),
        "earlyStoppingRounds": int(earlyStoppingRounds),
        "imputationStrategy": serializablePreprocessingParameters["imputationStrategy"],
        "preprocessingParameters": serializablePreprocessingParameters,
        "modelArtifactFile": artifactFileName,
        "modelWeightsFile": artifactFileName,
        "modelArtifactType": "xgboost_native_model",
    }
    (outputDir / "xgboost_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")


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
    bestConfig: XgboostHyperParameterConfig,
    bestCvAuc: float,
    bestCvAucCiLower: float,
    bestCvAucCiUpper: float,
    finalTrainingAuc: float,
    finalTrainingAucCiLower: float,
    finalTrainingAucCiUpper: float,
    bootstrapRepetitions: int,
    selectedBoostingRounds: int,
    nEstimators: int,
    earlyStoppingRounds: int,
) -> None:
    lines = [
        "XGBoost Training Report",
        "======================",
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
        "Boosting-round selection: median best_iteration+1 across CV folds for the best hyperparameter configuration",
        f"Final training AUC: {finalTrainingAuc:.4f}",
        f"Final training AUC 95% CI (stratified bootstrap): [{finalTrainingAucCiLower:.4f}, {finalTrainingAucCiUpper:.4f}]",
        f"Bootstrap repetitions for all AUC CIs: {int(bootstrapRepetitions)}",
        f"Selected boosting rounds for final model: {selectedBoostingRounds}",
        f"Maximum boosting rounds configured: {nEstimators}",
        f"Early stopping rounds: {earlyStoppingRounds}",
        "Objective: binary:logistic",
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
    nEstimators = max(1, int(args.nEstimators))
    earlyStoppingRounds = max(1, int(args.earlyStoppingRounds))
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
        nEstimators=nEstimators,
        earlyStoppingRounds=earlyStoppingRounds,
        randomSeed=randomSeed,
    )
    bestCvFoldValidationLabels, bestCvFoldValidationProbabilities, bestCvBoostingRoundsFrame = collectBestConfigValidationPredictionsForCv(
        featureFrame=trainingFeatures,
        targetArray=trainingLabels,
        featureColumns=featureColumns,
        categoricalColumns=categoricalColumns,
        bestConfig=bestConfig,
        foldCount=foldCount,
        repeatCount=repeatCount,
        imputationStrategy=imputationStrategy,
        nEstimators=nEstimators,
        earlyStoppingRounds=earlyStoppingRounds,
        randomSeed=randomSeed,
    )
    selectedBoostingRounds = selectBoostingRoundsFromCv(
        bestCvBoostingRoundsFrame["bestBoostingRounds"].astype(int).tolist()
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
        scaleNumeric=False,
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

    finalModel, finalTrainingHistory = trainFinalModelOnAllTrainingData(
        transformedTrainingFeatures=transformedTrainingFeatures,
        trainingLabels=trainingLabels,
        bestConfig=bestConfig,
        selectedBoostingRounds=selectedBoostingRounds,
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
    saveDataFrameAsCsvAndXlsx(bestCvBoostingRoundsFrame, outputDir, "cv_selected_boosting_rounds")

    finalTrainingHistoryFrame = convertTrainingHistoryToDataFrame(finalTrainingHistory)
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
        selectedBoostingRounds=selectedBoostingRounds,
        nEstimators=nEstimators,
        earlyStoppingRounds=earlyStoppingRounds,
    )

    createInternalValidationPlot(cvTrialSummary, outputDir / "internal_validation_auc.svg")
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
        selectedBoostingRounds=selectedBoostingRounds,
        nEstimators=nEstimators,
        earlyStoppingRounds=earlyStoppingRounds,
    )
    trainingShapPath = saveTrainingShapBeeswarm(
        model=finalModel,
        modelType=modelType,
        modelFamily="xgboost",
        rawFeatureFrame=imputedTrainingFeatures,
        transformedFeatures=transformedTrainingFeatures,
        transformedFeatureNames=transformedFeatureNames,
        trainingLabels=trainingLabels,
        outputRoot=ROOT_DIR / "xai",
        randomSeed=randomSeed,
    )

    writeTrainingSummary(
        outputPath=outputDir / "xgboost_training_report.txt",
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
        selectedBoostingRounds=selectedBoostingRounds,
        nEstimators=nEstimators,
        earlyStoppingRounds=earlyStoppingRounds,
    )

    testPreprocessingText = [
        "Held-out Test Preprocessing Summary",
        "===============================",
        "",
        f"Rows: {len(heldOutLabels)}",
        f"Imputation strategy selected for training data: {imputationStrategy}",
        "Numeric scaling disabled for XGBoost.",
        f"Transformed feature count: {len(transformedFeatureNames)}",
        f"Preprocessed training dataset loaded from: {persistedTrainingPath}",
        f"Preprocessed test dataset loaded from: {persistedTestPath}",
        "Imputation in test data uses preprocessing parameters fitted on training data.",
        f"Columns with missing values in held-out test set: {int((heldOutImputationSummary['MissingCount'] > 0).sum())}",
    ]
    (outputDir / "held_out_test_preprocessing.txt").write_text("\n".join(testPreprocessingText), encoding="utf-8")

    with pd.ExcelWriter(outputDir / "xgboost_results.xlsx") as writer:
        cvFoldResults.to_excel(writer, sheet_name="cv_fold_results", index=False)
        cvTrialSummary.to_excel(writer, sheet_name="cv_trial_summary", index=False)
        optunaTrialsData.to_excel(writer, sheet_name="optuna_trials", index=False)
        bestCvBoostingRoundsFrame.to_excel(writer, sheet_name="cv_selected_boosting_rounds", index=False)
        bestHyperParameterFrame.to_excel(writer, sheet_name="best_hyperparameters", index=False)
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
