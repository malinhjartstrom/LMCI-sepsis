#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from preprocessing.model_preprocessing import (
    DEFAULT_TARGET,
    FIXED_RANDOM_SEED,
    ID_COLUMNS,
    buildPatientRecordIndex,
    loadInfoConfig,
    loadValidatedTrainingAndTestData,
    parseTargetSeries,
    resolveRandomSeed,
    resolveTrainingAndTestPaths,
)

SUPPORTED_FOUNDATION_MODEL_TYPES = ("real_tabpfn", "tabpfn_wide", "tabiclv2")
FOUNDATION_MODEL_ALIASES = {
    "real_tabpfn": "real_tabpfn",
    "real-tabpfn": "real_tabpfn",
    "realtabpfn": "real_tabpfn",
    "real_tabpfn2": "real_tabpfn",
    "tabpfn_wide": "tabpfn_wide",
    "tabpfn-wide": "tabpfn_wide",
    "tabpfnwide": "tabpfn_wide",
    "tabicl_v2": "tabiclv2",
    "tabicl-v2": "tabiclv2",
    "tabiclv2": "tabiclv2",
}
FOUNDATION_CONFIG_KEYS = ("foundation_models", "foundationModels")
DEFAULT_TABICL_CHECKPOINT_VERSION = "tabicl-classifier-v2-20260212.ckpt"


@dataclass
class FoundationDatasetBundle:
    infoConfig: Dict[str, object]
    trainingFeatures: pd.DataFrame
    trainingLabels: np.ndarray
    testFeatures: pd.DataFrame
    testLabels: np.ndarray
    patientRecordIds: np.ndarray
    featureColumns: List[str]
    categoricalColumns: List[str]
    omittedFeatureColumns: List[str]
    targetColumn: str
    trainingPath: Path
    testPath: Path
    sourceNote: str


class FoundationProbabilityAdapter:
    def __init__(
        self,
        modelType: str,
        rawModel: object,
        modelFamily: str,
        featureColumns: List[str],
        settings: Dict[str, object],
    ) -> None:
        self.modelType = normalizeFoundationModelType(modelType)
        self.rawModel = rawModel
        self.modelFamily = str(modelFamily)
        self.featureColumns = [str(column) for column in featureColumns]
        self.inputSize = len(self.featureColumns)
        self.settings = settings.copy()

    def fitContext(self, trainingFeatures: pd.DataFrame, trainingLabels: np.ndarray) -> None:
        self.rawModel.fit(trainingFeatures.loc[:, self.featureColumns], np.asarray(trainingLabels).astype(int))

    def predictProba(self, featureFrame: pd.DataFrame) -> np.ndarray:
        probabilities = np.asarray(self.rawModel.predict_proba(featureFrame.loc[:, self.featureColumns]), dtype=float)
        return extractPositiveClassProbabilities(self.rawModel, probabilities)

    def predict_proba(self, featureFrame: pd.DataFrame) -> np.ndarray:
        positiveProbabilities = self.predictProba(featureFrame)
        return np.column_stack([1.0 - positiveProbabilities, positiveProbabilities])


def normalizeFoundationModelType(rawModelType: str) -> str:
    normalized = str(rawModelType).strip().lower().replace(" ", "_")
    normalized = FOUNDATION_MODEL_ALIASES.get(normalized, normalized)
    if normalized not in SUPPORTED_FOUNDATION_MODEL_TYPES:
        supportedText = ", ".join(SUPPORTED_FOUNDATION_MODEL_TYPES)
        raise ValueError(f"Unsupported foundation model type `{rawModelType}`. Choose from: {supportedText}.")
    return normalized


def resolveFoundationConfig(infoConfig: Dict[str, object]) -> Dict[str, object]:
    for key in FOUNDATION_CONFIG_KEYS:
        rawSection = infoConfig.get(key)
        if rawSection is None:
            continue
        if not isinstance(rawSection, dict):
            raise ValueError(f"`{key}` in info.json must be an object when provided.")
        return rawSection
    return {}


def resolveFoundationModelSettings(infoConfig: Dict[str, object], modelType: str) -> Dict[str, object]:
    canonicalModelType = normalizeFoundationModelType(modelType)
    section = resolveFoundationConfig(infoConfig)
    settings = {key: value for key, value in section.items() if key != "models"}

    rawModels = section.get("models", {})
    if rawModels is not None and not isinstance(rawModels, dict):
        raise ValueError("`foundation_models.models` in info.json must be an object when provided.")
    modelSettings: Dict[str, object] = {}
    for rawKey, rawValue in dict(rawModels).items():
        try:
            candidateModelType = normalizeFoundationModelType(str(rawKey))
        except ValueError:
            continue
        if candidateModelType == canonicalModelType:
            if not isinstance(rawValue, dict):
                raise ValueError(f"Foundation model settings for `{rawKey}` must be an object.")
            modelSettings = rawValue.copy()
            break

    settings.update(modelSettings)
    return settings


def getSettingValue(settings: Dict[str, object], names: List[str], defaultValue: object = None) -> object:
    for name in names:
        if name in settings:
            return settings[name]
    return defaultValue


def getBooleanSetting(settings: Dict[str, object], names: List[str], defaultValue: bool) -> bool:
    rawValue = getSettingValue(settings, names, defaultValue)
    if isinstance(rawValue, bool):
        return rawValue
    if isinstance(rawValue, str):
        return rawValue.strip().lower() in {"1", "true", "yes", "y"}
    return bool(rawValue)


def getIntegerSetting(settings: Dict[str, object], names: List[str], defaultValue: Optional[int] = None) -> Optional[int]:
    rawValue = getSettingValue(settings, names, defaultValue)
    if rawValue is None or rawValue == "":
        return defaultValue
    return int(rawValue)


def getFloatSetting(settings: Dict[str, object], names: List[str], defaultValue: Optional[float] = None) -> Optional[float]:
    rawValue = getSettingValue(settings, names, defaultValue)
    if rawValue is None or rawValue == "":
        return defaultValue
    return float(rawValue)


def getStringSetting(settings: Dict[str, object], names: List[str], defaultValue: Optional[str] = None) -> Optional[str]:
    rawValue = getSettingValue(settings, names, defaultValue)
    if rawValue is None:
        return defaultValue
    textValue = str(rawValue).strip()
    return textValue if textValue else defaultValue


def resolveConfiguredPath(rawValue: object, settingName: str) -> Optional[Path]:
    if rawValue is None:
        return None
    pathText = str(rawValue).strip()
    if not pathText:
        return None
    candidatePath = Path(pathText).expanduser()
    if not candidatePath.exists():
        raise FileNotFoundError(f"`{settingName}` does not exist: `{candidatePath}`.")
    return candidatePath


def resolveFoundationAllowAutoDownload(
    settings: Dict[str, object],
    allowAutoDownloadOverride: Optional[bool],
) -> bool:
    if allowAutoDownloadOverride is not None:
        return bool(allowAutoDownloadOverride)
    return getBooleanSetting(settings, ["allow_auto_download", "allowAutoDownload"], False)


def resolveFoundationDevice(settings: Dict[str, object], deviceOverride: Optional[str]) -> Optional[str]:
    if deviceOverride is not None and str(deviceOverride).strip():
        deviceText = str(deviceOverride).strip()
    else:
        deviceText = getStringSetting(settings, ["device"], None)
    if deviceText is None or deviceText.lower() == "auto":
        return None
    return deviceText


def resolveConfiguredCategoricalColumns(infoConfig: Dict[str, object], featureColumns: List[str]) -> List[str]:
    featureSet = set(featureColumns)
    rawCategorical = infoConfig.get("categorical", [])
    if rawCategorical is None:
        return []
    if not isinstance(rawCategorical, list):
        raise ValueError("`categorical` in info.json must be a list of column names when provided.")

    categoricalColumns: List[str] = []
    seen = set()
    for value in rawCategorical:
        if not isinstance(value, str):
            raise ValueError("`categorical` in info.json must only contain string column names.")
        column = value.strip()
        if column and column in featureSet and column not in seen:
            categoricalColumns.append(column)
            seen.add(column)
    return categoricalColumns


def detectNativeCategoricalColumns(featureFrame: pd.DataFrame, configuredCategoricalColumns: List[str]) -> List[str]:
    categoricalColumns: List[str] = []
    seen = set()
    for column in configuredCategoricalColumns:
        if column in featureFrame.columns and column not in seen:
            categoricalColumns.append(column)
            seen.add(column)
    for column in featureFrame.columns:
        series = featureFrame[column]
        if column in seen:
            continue
        if (
            pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            categoricalColumns.append(column)
            seen.add(column)
    return categoricalColumns


def applyCategoricalDtypes(featureFrame: pd.DataFrame, categoricalColumns: List[str]) -> pd.DataFrame:
    prepared = featureFrame.copy()
    for column in categoricalColumns:
        if column in prepared.columns:
            prepared[column] = prepared[column].astype("category")
    return prepared


def resolveFoundationVariableAndTargetConfig(
    infoConfig: Dict[str, object],
    trainingColumns: List[str],
    testColumns: List[str],
) -> tuple[List[str], str, List[str]]:
    targetColumn = str(infoConfig.get("target", DEFAULT_TARGET)).strip() or DEFAULT_TARGET
    if targetColumn not in trainingColumns:
        raise ValueError(f"Target column `{targetColumn}` was not found in the training dataset.")
    if targetColumn not in testColumns:
        raise ValueError(f"Target column `{targetColumn}` was not found in the test dataset.")

    variablesRaw = infoConfig.get("variables", [])
    featureColumns: List[str] = []
    if isinstance(variablesRaw, list) and variablesRaw:
        seen = set()
        for value in variablesRaw:
            if not isinstance(value, str):
                continue
            column = value.strip()
            if not column or column == targetColumn or column in ID_COLUMNS or column in seen:
                continue
            featureColumns.append(column)
            seen.add(column)

        omittedColumns = [
            column
            for column in featureColumns
            if column not in trainingColumns or column not in testColumns
        ]
        featureColumns = [
            column
            for column in featureColumns
            if column in trainingColumns and column in testColumns
        ]
    else:
        testColumnSet = set(testColumns)
        featureColumns = [
            column
            for column in trainingColumns
            if column in testColumnSet and column not in ID_COLUMNS and column != targetColumn
        ]
        omittedColumns = []

    if not featureColumns:
        raise ValueError("No foundation-model feature variables were resolved.")
    return featureColumns, targetColumn, omittedColumns


def prepareFoundationRoleData(
    dataFrame: pd.DataFrame,
    featureColumns: List[str],
    targetColumn: str,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    parsedTarget = parseTargetSeries(dataFrame[targetColumn], targetColumn)
    validMask = parsedTarget.isin([0.0, 1.0])
    filteredFrame = dataFrame.loc[validMask].reset_index(drop=True)
    labels = parsedTarget.loc[validMask].astype(int).to_numpy(dtype=int)
    if filteredFrame.empty:
        raise ValueError("No rows remain after filtering to binary foundation-model outcome labels.")
    featureFrame = filteredFrame.loc[:, featureColumns].copy()
    return filteredFrame, labels, featureFrame


def loadFoundationDatasets(
    infoPath: Path,
    randomSeed: int = FIXED_RANDOM_SEED,
) -> FoundationDatasetBundle:
    resolvedSeed = resolveRandomSeed(randomSeed)
    infoConfig = loadInfoConfig(infoPath)
    trainingPath, testPath, sourceNote = resolveTrainingAndTestPaths(infoConfig, randomSeed=resolvedSeed)
    trainingFrame, testFrame = loadValidatedTrainingAndTestData(trainingPath, testPath, infoConfig)
    featureColumns, targetColumn, omittedFeatureColumns = resolveFoundationVariableAndTargetConfig(
        infoConfig=infoConfig,
        trainingColumns=[str(column) for column in trainingFrame.columns],
        testColumns=[str(column) for column in testFrame.columns],
    )
    configuredCategoricalColumns = resolveConfiguredCategoricalColumns(infoConfig, featureColumns)
    _, trainingLabels, trainingFeatures = prepareFoundationRoleData(
        dataFrame=trainingFrame,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
    )
    filteredTestFrame, testLabels, testFeatures = prepareFoundationRoleData(
        dataFrame=testFrame,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
    )
    categoricalColumns = detectNativeCategoricalColumns(
        featureFrame=trainingFeatures,
        configuredCategoricalColumns=configuredCategoricalColumns,
    )
    trainingFeatures = applyCategoricalDtypes(trainingFeatures, categoricalColumns)
    testFeatures = applyCategoricalDtypes(testFeatures, categoricalColumns)
    patientRecordIds = buildPatientRecordIndex(filteredTestFrame)

    return FoundationDatasetBundle(
        infoConfig=infoConfig,
        trainingFeatures=trainingFeatures,
        trainingLabels=trainingLabels,
        testFeatures=testFeatures,
        testLabels=testLabels,
        patientRecordIds=patientRecordIds,
        featureColumns=featureColumns,
        categoricalColumns=categoricalColumns,
        omittedFeatureColumns=omittedFeatureColumns,
        targetColumn=targetColumn,
        trainingPath=trainingPath,
        testPath=testPath,
        sourceNote=sourceNote,
    )


def extractPositiveClassProbabilities(rawModel: object, probabilities: np.ndarray) -> np.ndarray:
    probabilityArray = np.asarray(probabilities, dtype=float)
    if probabilityArray.ndim == 1:
        return probabilityArray.reshape(-1)
    if probabilityArray.ndim != 2:
        raise ValueError(f"Expected 1D or 2D probabilities, received shape {probabilityArray.shape}.")

    classes = getattr(rawModel, "classes_", None)
    if classes is not None:
        classArray = np.asarray(classes).reshape(-1)
        for classIndex, classValue in enumerate(classArray.tolist()):
            if classValue == 1 or str(classValue).strip().lower() in {"1", "true", "yes", "y"}:
                return probabilityArray[:, int(classIndex)]

    if probabilityArray.shape[1] >= 2:
        return probabilityArray[:, 1]
    return probabilityArray[:, 0]


def buildTabpfnFoundationAdapter(
    modelType: str,
    settings: Dict[str, object],
    featureColumns: List[str],
    categoricalColumns: List[str],
    randomSeed: int,
    deviceOverride: Optional[str],
) -> FoundationProbabilityAdapter:
    modelPath = resolveConfiguredPath(
        getSettingValue(settings, ["model_path", "modelPath"], None),
        "foundation model_path",
    )
    if modelPath is None:
        raise ValueError(
            f"`{modelType}` requires a local TabPFN checkpoint path. Add "
            f"`foundation_models.models.{modelType}.model_path` to info.json."
        )

    try:
        from tabpfn import TabPFNClassifier  # type: ignore
    except ImportError as error:
        raise ImportError(
            "`tabpfn` is required for Real-TABPFN and TABPFN-Wide foundation evaluation/XAI. "
            "Install it in the sepsis-linux-foundation environment before running this command."
        ) from error

    categoricalIndices = [featureColumns.index(column) for column in categoricalColumns if column in featureColumns]
    device = resolveFoundationDevice(settings, deviceOverride)
    classifierArguments: Dict[str, object] = {
        "model_path": str(modelPath),
        "categorical_features_indices": categoricalIndices or None,
        "fit_mode": getStringSetting(settings, ["fit_mode", "fitMode"], "fit_with_cache"),
        "random_state": int(randomSeed),
        "show_progress_bar": getBooleanSetting(settings, ["show_progress_bar", "showProgressBar"], False),
    }
    if device is not None:
        classifierArguments["device"] = device

    nEstimators = getIntegerSetting(settings, ["n_estimators", "nEstimators"], None)
    if nEstimators is not None:
        classifierArguments["n_estimators"] = nEstimators
    ignorePretrainingLimits = getSettingValue(settings, ["ignore_pretraining_limits", "ignorePretrainingLimits"], None)
    if ignorePretrainingLimits is not None:
        classifierArguments["ignore_pretraining_limits"] = getBooleanSetting(
            settings,
            ["ignore_pretraining_limits", "ignorePretrainingLimits"],
            False,
        )
    softmaxTemperature = getFloatSetting(settings, ["softmax_temperature", "softmaxTemperature"], None)
    if softmaxTemperature is not None:
        classifierArguments["softmax_temperature"] = softmaxTemperature
    balanceProbabilities = getSettingValue(settings, ["balance_probabilities", "balanceProbabilities"], None)
    if balanceProbabilities is not None:
        classifierArguments["balance_probabilities"] = getBooleanSetting(
            settings,
            ["balance_probabilities", "balanceProbabilities"],
            False,
        )
    averageBeforeSoftmax = getSettingValue(settings, ["average_before_softmax", "averageBeforeSoftmax"], None)
    if averageBeforeSoftmax is not None:
        classifierArguments["average_before_softmax"] = getBooleanSetting(
            settings,
            ["average_before_softmax", "averageBeforeSoftmax"],
            False,
        )

    rawModel = TabPFNClassifier(**classifierArguments)
    metadataSettings = settings.copy()
    metadataSettings["model_path"] = str(modelPath)
    return FoundationProbabilityAdapter(
        modelType=modelType,
        rawModel=rawModel,
        modelFamily="tabpfn",
        featureColumns=featureColumns,
        settings=metadataSettings,
    )


def buildTabiclFoundationAdapter(
    settings: Dict[str, object],
    featureColumns: List[str],
    randomSeed: int,
    allowAutoDownloadOverride: Optional[bool],
    deviceOverride: Optional[str],
) -> FoundationProbabilityAdapter:
    try:
        from tabicl import TabICLClassifier  # type: ignore
    except ImportError as error:
        raise ImportError(
            "`tabicl` is required for TabICLv2 foundation evaluation/XAI. "
            "Install it in the sepsis-linux environment before running this command."
        ) from error

    allowAutoDownload = resolveFoundationAllowAutoDownload(settings, allowAutoDownloadOverride)
    modelPath = resolveConfiguredPath(
        getSettingValue(settings, ["model_path", "modelPath"], None),
        "foundation model_path",
    )
    device = resolveFoundationDevice(settings, deviceOverride)
    classifierArguments: Dict[str, object] = {
        "allow_auto_download": bool(allowAutoDownload),
        "checkpoint_version": getStringSetting(
            settings,
            ["checkpoint_version", "checkpointVersion"],
            DEFAULT_TABICL_CHECKPOINT_VERSION,
        ),
        "kv_cache": getSettingValue(settings, ["kv_cache", "kvCache"], "repr"),
        "random_state": int(randomSeed),
        "verbose": getBooleanSetting(settings, ["verbose"], False),
    }
    if modelPath is not None:
        classifierArguments["model_path"] = str(modelPath)
    if device is not None:
        classifierArguments["device"] = device

    for settingNames, argumentName in [
        (["n_estimators", "nEstimators"], "n_estimators"),
        (["batch_size", "batchSize"], "batch_size"),
        (["n_jobs", "nJobs"], "n_jobs"),
    ]:
        value = getIntegerSetting(settings, settingNames, None)
        if value is not None:
            classifierArguments[argumentName] = value

    for settingNames, argumentName in [
        (["norm_methods", "normMethods"], "norm_methods"),
        (["feat_shuffle_method", "featShuffleMethod"], "feat_shuffle_method"),
        (["class_shuffle_method", "classShuffleMethod"], "class_shuffle_method"),
        (["use_amp", "useAmp"], "use_amp"),
        (["use_fa3", "useFa3"], "use_fa3"),
        (["offload_mode", "offloadMode"], "offload_mode"),
        (["disk_offload_dir", "diskOffloadDir"], "disk_offload_dir"),
    ]:
        value = getSettingValue(settings, settingNames, None)
        if value is not None:
            classifierArguments[argumentName] = value

    for settingNames, argumentName in [
        (["outlier_threshold", "outlierThreshold"], "outlier_threshold"),
        (["softmax_temperature", "softmaxTemperature"], "softmax_temperature"),
    ]:
        value = getFloatSetting(settings, settingNames, None)
        if value is not None:
            classifierArguments[argumentName] = value

    for settingNames, argumentName in [
        (["average_logits", "averageLogits"], "average_logits"),
        (["support_many_classes", "supportManyClasses"], "support_many_classes"),
    ]:
        value = getSettingValue(settings, settingNames, None)
        if value is not None:
            classifierArguments[argumentName] = getBooleanSetting(settings, settingNames, False)

    rawModel = TabICLClassifier(**classifierArguments)
    metadataSettings = settings.copy()
    metadataSettings["allow_auto_download"] = bool(allowAutoDownload)
    if modelPath is not None:
        metadataSettings["model_path"] = str(modelPath)
    return FoundationProbabilityAdapter(
        modelType="tabiclv2",
        rawModel=rawModel,
        modelFamily="tabicl",
        featureColumns=featureColumns,
        settings=metadataSettings,
    )


def buildFoundationModelAdapter(
    modelType: str,
    infoConfig: Dict[str, object],
    featureColumns: List[str],
    categoricalColumns: List[str],
    randomSeed: int = FIXED_RANDOM_SEED,
    allowAutoDownloadOverride: Optional[bool] = None,
    deviceOverride: Optional[str] = None,
) -> FoundationProbabilityAdapter:
    resolvedSeed = resolveRandomSeed(randomSeed)
    canonicalModelType = normalizeFoundationModelType(modelType)
    settings = resolveFoundationModelSettings(infoConfig, canonicalModelType)
    if canonicalModelType in {"real_tabpfn", "tabpfn_wide"}:
        return buildTabpfnFoundationAdapter(
            modelType=canonicalModelType,
            settings=settings,
            featureColumns=featureColumns,
            categoricalColumns=categoricalColumns,
            randomSeed=resolvedSeed,
            deviceOverride=deviceOverride,
        )
    return buildTabiclFoundationAdapter(
        settings=settings,
        featureColumns=featureColumns,
        randomSeed=resolvedSeed,
        allowAutoDownloadOverride=allowAutoDownloadOverride,
        deviceOverride=deviceOverride,
    )
