#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from preprocessing.model_preprocessing import (
    loadValidatedTrainingAndTestData,
    readConfiguredTabularData,
    validateTrainingAndTestVariableTypes,
)

FIXED_RANDOM_SEED = 42
DEFAULT_TEST_FRACTION = 0.2
GENERATED_TRAINING_DATA_PATH = Path("data/train/sepsis_train.parquet")
GENERATED_TEST_DATA_PATH = Path("data/test/sepsis_test.parquet")
LEGACY_GENERATED_TRAINING_DATA_PATH = Path("data/train/sepsis_train.xlsx")
LEGACY_GENERATED_TEST_DATA_PATH = Path("data/test/sepsis_test.xlsx")
GENERATED_SPLIT_METADATA_PATH = Path("data/train_test_split_metadata.json")
MAX_CATEGORIES = 12
ID_COLUMNS = {"ProvID", "PasIVAID"}
FALSE_COLUMN_NAME = "sepsis_mimcs"
MISSINGNESS_DROP_THRESHOLD_PCT = 20.0
MIN_CATEGORICAL_CLASS_PERCENT = 1.0
MAX_REPORTED_PATIENT_IDS = 100
IMPLAUSIBLE_RULES = {
    "Alder": (16, 110),
    "BMI": (10, 70),
    "Temp48h": (30, 43),
    "Laktat": (0, 20),
    "CRP": (0, 1000),
    "InSOFA": (0, 24),
}


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate descriptive statistics for ICU sepsis data.")
    parser.add_argument(
        "--info",
        type=Path,
        default=Path("info.json"),
        help="Path to info.json with keys: train_data/test_data or dataset, plus variables and target.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("descriptive-statistics/output"),
        help="Output directory.",
    )
    parser.add_argument(
        "--keepOutliers",
        action="store_true",
        help=(
            "If set, skip outlier detection and keep observed outlier values unchanged. "
            "Implausible medical values are still set to NaN unless --keepImplausible is used."
        ),
    )
    parser.add_argument(
        "--keepImplausible",
        action="store_true",
        help=(
            "If set, skip implausible-value replacement and keep medically implausible values unchanged. "
            "Outlier handling still follows the selected outlier option."
        ),
    )
    parser.add_argument(
        "--keepMissing",
        nargs="+",
        action="append",
        default=[],
        metavar="VARIABLE",
        help=(
            "Variable name(s) to keep even if missingness exceeds 20%%. "
            "Use quoted names for variables containing spaces; comma-separated names are also accepted."
        ),
    )
    parser.add_argument(
        "--keepUnbalanced",
        nargs="+",
        action="append",
        default=[],
        metavar="VARIABLE",
        help=(
            "Variable name(s) to keep even if all but one categorical level have fewer than "
            f"{MIN_CATEGORICAL_CLASS_PERCENT:.1f}%% of non-missing observations. "
            "Use quoted names for variables containing spaces; comma-separated names are also accepted."
        ),
    )
    return parser.parse_args()


def normalizeName(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def normalizeKeepMissingColumns(rawKeepMissing: Optional[List[object]]) -> List[str]:
    if not rawKeepMissing:
        return []

    normalizedColumns: List[str] = []
    seenColumns = set()
    for rawEntry in rawKeepMissing:
        if isinstance(rawEntry, list):
            rawValues = rawEntry
        else:
            rawValues = [rawEntry]

        for rawValue in rawValues:
            for candidate in str(rawValue).split(","):
                column = candidate.strip()
                if column and column not in seenColumns:
                    seenColumns.add(column)
                    normalizedColumns.append(column)

    return normalizedColumns


def normalizeKeepUnbalancedColumns(rawKeepUnbalanced: Optional[List[object]]) -> List[str]:
    return normalizeKeepMissingColumns(rawKeepUnbalanced)


def loadInfoConfig(infoPath: Path) -> Dict[str, object]:
    if not infoPath.exists() or infoPath.stat().st_size == 0:
        return {}
    with infoPath.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolveRequiredInfoPath(config: Dict[str, object], key: str) -> Path:
    pathRaw = config.get(key)
    if not isinstance(pathRaw, str) or not pathRaw.strip():
        raise ValueError(f"Missing `{key}` in info.json.")

    resolvedPath = Path(pathRaw.strip())
    if not resolvedPath.exists():
        raise FileNotFoundError(f"`{key}` from info.json does not exist: `{resolvedPath}`.")
    return resolvedPath


def resolveDatasetPath(config: Dict[str, object]) -> Path:
    return resolveRequiredInfoPath(config, "dataset")


def resolveOptionalInfoPath(config: Dict[str, object], key: str) -> Optional[Path]:
    pathRaw = config.get(key)
    if pathRaw is None:
        return None
    if not isinstance(pathRaw, str) or not pathRaw.strip():
        raise ValueError(f"`{key}` in info.json must be a non-empty path string when provided.")

    resolvedPath = Path(pathRaw.strip())
    if not resolvedPath.exists():
        raise FileNotFoundError(f"`{key}` from info.json does not exist: `{resolvedPath}`.")
    return resolvedPath


def normalizePathForComparison(pathValue: Path) -> str:
    try:
        return str(pathValue.resolve())
    except OSError:
        return str(pathValue)


def writeGeneratedSplitMetadata(datasetPath: Path, targetColumn: str, randomSeed: int) -> None:
    metadata = {
        "datasetPath": normalizePathForComparison(datasetPath),
        "targetColumn": str(targetColumn),
        "randomSeed": int(randomSeed),
        "testFraction": float(DEFAULT_TEST_FRACTION),
        "trainingDataPath": str(GENERATED_TRAINING_DATA_PATH),
        "testDataPath": str(GENERATED_TEST_DATA_PATH),
    }
    GENERATED_SPLIT_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    GENERATED_SPLIT_METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")


def persistCleanedSplitDatasets(trainingFrame: pd.DataFrame, testFrame: pd.DataFrame) -> Tuple[Path, Path]:
    GENERATED_TRAINING_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    GENERATED_TEST_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    trainingFrame.to_parquet(GENERATED_TRAINING_DATA_PATH, index=False)
    testFrame.to_parquet(GENERATED_TEST_DATA_PATH, index=False)
    trainingFrame.to_excel(LEGACY_GENERATED_TRAINING_DATA_PATH, index=False)
    testFrame.to_excel(LEGACY_GENERATED_TEST_DATA_PATH, index=False)
    return GENERATED_TRAINING_DATA_PATH, GENERATED_TEST_DATA_PATH


def parseTargetSeries(targetSeries: pd.Series, targetName: str) -> pd.Series:
    numericTarget = pd.to_numeric(targetSeries, errors="coerce")
    binaryTarget = numericTarget.where(numericTarget.isin([0, 1]))
    if binaryTarget.notna().sum() > 0:
        return binaryTarget.astype("float")

    normalized = targetSeries.astype("string").str.strip().str.lower()
    mapped = normalized.map(
        {
            "1": 1,
            "true": 1,
            "yes": 1,
            "y": 1,
            "0": 0,
            "false": 0,
            "no": 0,
            "n": 0,
        }
    )
    if mapped.notna().sum() == 0:
        raise ValueError(f"Could not parse `{targetName}` as a binary outcome.")
    return mapped.astype("float")


def createStratifiedTrainTestSplit(
    dataFrame: pd.DataFrame,
    targetColumn: str,
    randomSeed: int,
    testFraction: float = DEFAULT_TEST_FRACTION,
    fullCaseColumns: Optional[List[str]] = None,
    fullCaseToleranceFraction: float = 0.04,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    if int(randomSeed) != FIXED_RANDOM_SEED:
        raise ValueError(f"Seed is fixed by AGENTS.md and must be {FIXED_RANDOM_SEED}. Received: {int(randomSeed)}.")
    if targetColumn not in dataFrame.columns:
        raise ValueError(f"Could not identify target column `{targetColumn}` in dataset.")

    parsedTarget = parseTargetSeries(dataFrame[targetColumn], targetColumn)
    validMask = parsedTarget.isin([0.0, 1.0])
    filteredFrame = dataFrame.loc[validMask].reset_index(drop=True)
    labels = parsedTarget.loc[validMask].astype(int).to_numpy(dtype=int)

    if len(filteredFrame) < 2:
        raise ValueError("At least two valid rows are required to create training/test splits.")

    rng = np.random.default_rng(FIXED_RANDOM_SEED)
    allIndices = np.arange(len(filteredFrame), dtype=int)

    def resolveRequestedCount(classCount: int) -> int:
        if int(classCount) <= 1:
            return 0
        requested = int(round(int(classCount) * float(testFraction)))
        requested = max(1, requested)
        requested = min(requested, int(classCount) - 1)
        return int(requested)

    classPoolsAll: Dict[int, np.ndarray] = {}
    requestedByClass: Dict[int, int] = {}
    for classLabel in (0, 1):
        classIndices = allIndices[labels == classLabel]
        classPoolsAll[classLabel] = classIndices
        requestedByClass[classLabel] = resolveRequestedCount(len(classIndices))

    desiredTestCount = int(sum(requestedByClass.values()))
    lowerBoundCount = int(np.ceil(max(0.0, float(testFraction) - float(fullCaseToleranceFraction)) * len(filteredFrame)))
    upperBoundCount = int(np.floor(min(1.0, float(testFraction) + float(fullCaseToleranceFraction)) * len(filteredFrame)))
    lowerBoundCount = min(lowerBoundCount, len(filteredFrame))
    upperBoundCount = min(upperBoundCount, len(filteredFrame))
    if upperBoundCount < lowerBoundCount:
        upperBoundCount = lowerBoundCount

    resolvedFullCaseColumns = [column for column in (fullCaseColumns or []) if column in filteredFrame.columns and column != targetColumn]
    if not resolvedFullCaseColumns:
        resolvedFullCaseColumns = [column for column in filteredFrame.columns if column not in ID_COLUMNS and column != targetColumn]

    if resolvedFullCaseColumns:
        fullCaseMask = filteredFrame[resolvedFullCaseColumns].notna().all(axis=1).to_numpy(dtype=bool)
    else:
        fullCaseMask = np.ones(len(filteredFrame), dtype=bool)
    fullCaseIndices = allIndices[fullCaseMask]

    fullCasePoolsByClass: Dict[int, np.ndarray] = {}
    for classLabel in (0, 1):
        classIndices = fullCaseIndices[labels[fullCaseIndices] == classLabel]
        fullCasePoolsByClass[classLabel] = classIndices

    canUsePreferredFullCase = (
        lowerBoundCount <= desiredTestCount <= upperBoundCount
        and all(len(fullCasePoolsByClass[classLabel]) >= requestedByClass[classLabel] for classLabel in (0, 1))
    )

    splitSelectionNote = ""
    testIndexBlocks: List[np.ndarray] = []
    if canUsePreferredFullCase:
        for classLabel in (0, 1):
            classPool = fullCasePoolsByClass[classLabel]
            requested = requestedByClass[classLabel]
            if requested <= 0:
                continue
            shuffled = classPool.copy()
            rng.shuffle(shuffled)
            testIndexBlocks.append(np.sort(shuffled[:requested]))
        splitSelectionNote = (
            "Split strategy: preferred full-case stratified 80/20 split was used. "
            f"Eligible full-case rows={len(fullCaseIndices)}/{len(filteredFrame)} "
            f"({100.0 * len(fullCaseIndices) / max(1, len(filteredFrame)):.1f}%). "
            f"Test rows selected={desiredTestCount}/{len(filteredFrame)} "
            f"({100.0 * desiredTestCount / max(1, len(filteredFrame)):.1f}%)."
        )
    else:
        for classLabel in (0, 1):
            classPool = classPoolsAll[classLabel]
            requested = requestedByClass[classLabel]
            if requested <= 0:
                continue
            shuffled = classPool.copy()
            rng.shuffle(shuffled)
            testIndexBlocks.append(np.sort(shuffled[:requested]))

        splitSelectionNote = (
            "Split strategy: fallback to standard stratified 80/20 split. "
            f"Eligible full-case rows={len(fullCaseIndices)}/{len(filteredFrame)} "
            f"({100.0 * len(fullCaseIndices) / max(1, len(filteredFrame)):.1f}%). "
            "Preferred full-case stratified split was not feasible within the "
            f"{int(round(100.0 * max(0.0, float(testFraction) - float(fullCaseToleranceFraction))))}-"
            f"{int(round(100.0 * min(1.0, float(testFraction) + float(fullCaseToleranceFraction))))}% "
            "test-size window while preserving class stratification."
        )

    if testIndexBlocks:
        testIndices = np.sort(np.concatenate(testIndexBlocks))
    else:
        shuffled = allIndices.copy()
        rng.shuffle(shuffled)
        requestedTest = int(round(len(allIndices) * float(testFraction)))
        requestedTest = max(1, requestedTest)
        requestedTest = min(requestedTest, len(allIndices) - 1)
        testIndices = np.sort(shuffled[:requestedTest])
        splitSelectionNote = (
            "Split strategy: fallback to unstratified random 80/20 split because no stratified test rows could be selected."
        )

    trainingMask = np.ones(len(filteredFrame), dtype=bool)
    trainingMask[testIndices] = False
    trainingFrame = filteredFrame.loc[trainingMask].reset_index(drop=True)
    testFrame = filteredFrame.iloc[testIndices].reset_index(drop=True)

    if trainingFrame.empty or testFrame.empty:
        raise ValueError(
            "Failed to create non-empty stratified training/test datasets. "
            "Check target class distribution."
        )

    return trainingFrame, testFrame, splitSelectionNote


def normalizePatientId(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numericValue = float(value)
        if np.isfinite(numericValue) and numericValue.is_integer():
            return str(int(numericValue))
        return f"{numericValue:.6g}"
    return str(value).strip()


def resolvePatientIds(df: pd.DataFrame) -> pd.Series:
    for candidate in ["ProvID", "PasIVAID"]:
        if candidate in df.columns:
            return df[candidate].map(normalizePatientId)
    return pd.Series([str(index + 1) for index in range(len(df))], index=df.index, dtype="string")


def serializePatientIds(patientIds: List[str], maxReported: int = MAX_REPORTED_PATIENT_IDS) -> str:
    cleanedIds = [value for value in patientIds if str(value).strip()]
    if not cleanedIds:
        return ""
    if len(cleanedIds) <= maxReported:
        return ", ".join(cleanedIds)
    shown = ", ".join(cleanedIds[:maxReported])
    return f"{shown}, ... (+{len(cleanedIds) - maxReported} more)"


def identifyOutlierMask(series: pd.Series) -> np.ndarray:
    numericSeries = pd.to_numeric(series, errors="coerce")
    cleanSeries = numericSeries.dropna()
    if len(cleanSeries) < 8:
        return np.zeros(len(series), dtype=bool)

    q1, q3 = cleanSeries.quantile(0.25), cleanSeries.quantile(0.75)
    iqr = q3 - q1
    if not np.isfinite(iqr) or float(iqr) <= 0.0:
        return np.zeros(len(series), dtype=bool)

    lowThreshold = q1 - 1.5 * iqr
    highThreshold = q3 + 1.5 * iqr
    outlierMask = numericSeries.notna() & ((numericSeries < lowThreshold) | (numericSeries > highThreshold))
    return outlierMask.to_numpy(dtype=bool)


def cleanDatasetBeforeSplit(
    df: pd.DataFrame,
    config: Dict[str, object],
    keepOutliers: bool = False,
    keepImplausible: bool = False,
    keepMissingColumns: Optional[List[str]] = None,
    keepUnbalancedColumns: Optional[List[str]] = None,
    forcedDropColumns: Optional[List[str]] = None,
    forcedSparseCategoricalDropColumns: Optional[List[str]] = None,
) -> Tuple[
    pd.DataFrame,
    str,
    str,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    List[str],
    List[str],
]:
    variables, configuredTarget = loadVariableAndTargetConfig(config, df.columns.tolist())
    cleanedFrame, target, decisionNote = pickTargetAndDropMimics(df.copy(), configuredTarget)
    selectedVariables = [v for v in variables if v in cleanedFrame.columns and v != target and v not in ID_COLUMNS]

    missingnessBefore = computeMissingness(cleanedFrame, selectedVariables)
    keepMissingSet = set(normalizeKeepMissingColumns(keepMissingColumns))
    highMissingnessMask = missingnessBefore["Missing %"] > MISSINGNESS_DROP_THRESHOLD_PCT
    retainedByMissingness = (
        missingnessBefore.loc[highMissingnessMask & missingnessBefore["Variable"].isin(keepMissingSet)]
        .copy()
        .reset_index(drop=True)
    )
    if forcedDropColumns is None:
        droppedByMissingness = (
            missingnessBefore.loc[highMissingnessMask & ~missingnessBefore["Variable"].isin(keepMissingSet)]
            .copy()
            .reset_index(drop=True)
        )
    else:
        forcedSet = {str(value).strip() for value in forcedDropColumns if str(value).strip()}
        droppedByMissingness = (
            missingnessBefore.loc[
                missingnessBefore["Variable"].isin(forcedSet)
                & ~missingnessBefore["Variable"].isin(keepMissingSet)
            ]
            .copy()
            .reset_index(drop=True)
        )
    dropColumns = droppedByMissingness["Variable"].tolist()
    if dropColumns:
        cleanedFrame = cleanedFrame.drop(columns=dropColumns, errors="ignore")
    retainedVariables = [v for v in selectedVariables if v in cleanedFrame.columns and v not in dropColumns]

    droppedBySparseCategorical, retainedBySparseCategorical = identifySparseCategoricalVariables(
        df=cleanedFrame,
        variables=retainedVariables,
        config=config,
        keepUnbalancedColumns=keepUnbalancedColumns,
        forcedDropColumns=forcedSparseCategoricalDropColumns,
    )
    sparseDropColumns = droppedBySparseCategorical["Variable"].tolist()
    if sparseDropColumns:
        cleanedFrame = cleanedFrame.drop(columns=sparseDropColumns, errors="ignore")
    retainedVariables = [
        variable
        for variable in retainedVariables
        if variable in cleanedFrame.columns and variable not in sparseDropColumns
    ]
    skewedBeforeCleaning = detectSkewed(df=cleanedFrame, variables=retainedVariables)

    patientIds = resolvePatientIds(cleanedFrame)
    outlierRows: List[Dict[str, object]] = []
    if not bool(keepOutliers):
        for variable in retainedVariables:
            if inferVariableType(cleanedFrame[variable]) != "continuous":
                continue
            mask = identifyOutlierMask(cleanedFrame[variable])
            affectedCount = int(mask.sum())
            if affectedCount == 0:
                continue
            affectedIds = patientIds.loc[mask].tolist()
            outlierRows.append(
                {
                    "Variable": variable,
                    "Affected n": affectedCount,
                    "Affected %": 100.0 * affectedCount / max(1, len(cleanedFrame)),
                    "Patient IDs": serializePatientIds(affectedIds),
                }
            )
            cleanedFrame.loc[mask, variable] = np.nan

    implausibleRows: List[Dict[str, object]] = []
    if not bool(keepImplausible):
        for variable, (lowBound, highBound) in IMPLAUSIBLE_RULES.items():
            if variable not in retainedVariables or variable not in cleanedFrame.columns:
                continue
            numericSeries = pd.to_numeric(cleanedFrame[variable], errors="coerce")
            maskSeries = numericSeries.notna() & ((numericSeries < lowBound) | (numericSeries > highBound))
            affectedCount = int(maskSeries.sum())
            if affectedCount == 0:
                continue
            affectedIds = patientIds.loc[maskSeries].tolist()
            implausibleRows.append(
                {
                    "Variable": variable,
                    "Lower bound": lowBound,
                    "Upper bound": highBound,
                    "Affected n": affectedCount,
                    "Affected %": 100.0 * affectedCount / max(1, len(cleanedFrame)),
                    "Patient IDs": serializePatientIds(affectedIds),
                }
            )
            cleanedFrame.loc[maskSeries, variable] = np.nan

    variablesAfterCleaning = [v for v in retainedVariables if v in cleanedFrame.columns]
    missingnessAfter = computeMissingness(cleanedFrame, variablesAfterCleaning)

    outlierReport = pd.DataFrame(outlierRows)
    if outlierReport.empty:
        outlierReport = pd.DataFrame(columns=["Variable", "Affected n", "Affected %", "Patient IDs"])

    implausibleReport = pd.DataFrame(implausibleRows)
    if implausibleReport.empty:
        implausibleReport = pd.DataFrame(
            columns=["Variable", "Lower bound", "Upper bound", "Affected n", "Affected %", "Patient IDs"]
        )

    return (
        cleanedFrame,
        target,
        decisionNote,
        droppedByMissingness,
        retainedByMissingness,
        droppedBySparseCategorical,
        retainedBySparseCategorical,
        outlierReport,
        implausibleReport,
        skewedBeforeCleaning,
        variablesAfterCleaning,
    )


def writePreSplitCleaningSummary(
    outputRoot: Path,
    sourceDatasetPath: Path,
    target: str,
    decisionNote: str,
    droppedByMissingness: pd.DataFrame,
    retainedByMissingness: pd.DataFrame,
    droppedBySparseCategorical: pd.DataFrame,
    retainedBySparseCategorical: pd.DataFrame,
    outlierReport: pd.DataFrame,
    implausibleReport: pd.DataFrame,
    skewedVariables: List[str],
    variablesBeforeCount: int,
    variablesAfterCount: int,
    nRows: int,
    keepOutliers: bool = False,
    keepImplausible: bool = False,
    keepMissingColumns: Optional[List[str]] = None,
    keepUnbalancedColumns: Optional[List[str]] = None,
    splitSelectionNote: str = "",
) -> Path:
    outputRoot.mkdir(parents=True, exist_ok=True)
    normalizedKeepMissingColumns = normalizeKeepMissingColumns(keepMissingColumns)
    normalizedKeepUnbalancedColumns = normalizeKeepUnbalancedColumns(keepUnbalancedColumns)

    summaryPath = outputRoot / "pre_split_cleaning_summary.txt"
    lines = [
        "Pre-Split Data Cleaning Summary",
        "===============================",
        "",
        f"Source dataset: {sourceDatasetPath}",
        f"Rows before split: {nRows}",
        f"Target column used for split: {target}",
        f"Variables before cleaning: {variablesBeforeCount}",
        f"Variables after cleaning: {variablesAfterCount}",
        f"Dropped variables (> {MISSINGNESS_DROP_THRESHOLD_PCT:.0f}% missing): {len(droppedByMissingness)}",
        f"Kept variables (> {MISSINGNESS_DROP_THRESHOLD_PCT:.0f}% missing via --keepMissing): {len(retainedByMissingness)}",
        (
            f"Dropped categorical variables with all but one level below "
            f"{MIN_CATEGORICAL_CLASS_PERCENT:.1f}%: {len(droppedBySparseCategorical)}"
        ),
        (
            f"Kept sparse categorical variables via --keepUnbalanced: "
            f"{len(retainedBySparseCategorical)}"
        ),
        (
            "Outlier handling: skipped (--keepOutliers enabled); outliers were kept as observed."
            if bool(keepOutliers)
            else f"Outlier values set to NaN: {int(outlierReport['Affected n'].sum()) if not outlierReport.empty else 0}"
        ),
        (
            "Implausible handling: skipped (--keepImplausible enabled); implausible values were kept as observed."
            if bool(keepImplausible)
            else (
                f"Implausible values set to NaN: "
                f"{int(implausibleReport['Affected n'].sum()) if not implausibleReport.empty else 0}"
            )
        ),
    ]
    if decisionNote:
        lines.append(f"Target handling note: {decisionNote}")
    if splitSelectionNote:
        lines.append(f"Split handling note: {splitSelectionNote}")
    if normalizedKeepMissingColumns:
        lines.append(f"Requested --keepMissing variables: {', '.join(normalizedKeepMissingColumns)}")
    if normalizedKeepUnbalancedColumns:
        lines.append(f"Requested --keepUnbalanced variables: {', '.join(normalizedKeepUnbalancedColumns)}")

    lines.extend(["", "Dropped variables due to missingness >20%:"])
    if droppedByMissingness.empty:
        lines.append("- None")
    else:
        for _, row in droppedByMissingness.iterrows():
            lines.append(f"- {row['Variable']}: {row['Missing n']} ({row['Missing %']:.1f}%)")

    lines.extend(["", "Variables kept despite missingness >20% (--keepMissing):"])
    if retainedByMissingness.empty:
        lines.append("- None")
    else:
        for _, row in retainedByMissingness.iterrows():
            lines.append(f"- {row['Variable']}: {row['Missing n']} ({row['Missing %']:.1f}%)")

    lines.extend(
        [
            "",
            (
                f"Dropped categorical variables with all but one level below "
                f"{MIN_CATEGORICAL_CLASS_PERCENT:.1f}%:"
            ),
        ]
    )
    if droppedBySparseCategorical.empty:
        lines.append("- None")
    else:
        for _, row in droppedBySparseCategorical.iterrows():
            lines.append(f"- {row['Variable']}: {row['Distribution']}")

    lines.extend(["", "Sparse categorical variables kept via --keepUnbalanced:"])
    if retainedBySparseCategorical.empty:
        lines.append("- None")
    else:
        for _, row in retainedBySparseCategorical.iterrows():
            lines.append(f"- {row['Variable']}: {row['Distribution']}")

    lines.extend(["", "Skewed variables before split (|skew|>=1):"])
    if skewedVariables:
        lines.extend([f"- {line}" for line in skewedVariables[:20]])
    else:
        lines.append("- None")

    lines.extend(["", "Outlier values set to NaN (IQR rule):"])
    if bool(keepOutliers):
        lines.append("- Skipped due to --keepOutliers flag.")
    elif outlierReport.empty:
        lines.append("- None")
    else:
        for _, row in outlierReport.iterrows():
            lines.append(f"- {row['Variable']}: {int(row['Affected n'])} values")

    lines.extend(["", "Implausible values set to NaN:"])
    if bool(keepImplausible):
        lines.append("- Skipped due to --keepImplausible flag.")
    elif implausibleReport.empty:
        lines.append("- None")
    else:
        for _, row in implausibleReport.iterrows():
            lines.append(
                f"- {row['Variable']}: {int(row['Affected n'])} values outside "
                f"[{row['Lower bound']}, {row['Upper bound']}]"
            )

    summaryPath.write_text("\n".join(lines), encoding="utf-8")

    with pd.ExcelWriter(outputRoot / "pre_split_cleaning_report.xlsx") as writer:
        droppedByMissingness.to_excel(writer, sheet_name="dropped_missing_gt20pct", index=False)
        retainedByMissingness.to_excel(writer, sheet_name="kept_missing_gt20pct", index=False)
        droppedBySparseCategorical.to_excel(writer, sheet_name="dropped_sparse_categories", index=False)
        retainedBySparseCategorical.to_excel(writer, sheet_name="kept_sparse_categories", index=False)
        outlierReport.to_excel(writer, sheet_name="outliers_set_to_nan", index=False)
        implausibleReport.to_excel(writer, sheet_name="implausible_set_to_nan", index=False)

    return summaryPath


def writeExistingSplitCleaningSummary(
    outputRoot: Path,
    trainingPath: Path,
    testPath: Path,
    target: str,
    trainingDecisionNote: str,
    testDecisionNote: str,
    testMissingnessBefore: pd.DataFrame,
    droppedByMissingnessTraining: pd.DataFrame,
    retainedByMissingnessTraining: pd.DataFrame,
    droppedBySparseCategoricalTraining: pd.DataFrame,
    retainedBySparseCategoricalTraining: pd.DataFrame,
    droppedBySparseCategoricalTest: pd.DataFrame,
    highMissingnessTest: pd.DataFrame,
    outlierReportTraining: pd.DataFrame,
    outlierReportTest: pd.DataFrame,
    implausibleReportTraining: pd.DataFrame,
    implausibleReportTest: pd.DataFrame,
    skewedVariablesTraining: List[str],
    skewedVariablesTest: List[str],
    trainingRowCount: int,
    testRowCount: int,
    keepOutliers: bool = False,
    keepImplausible: bool = False,
    keepMissingColumns: Optional[List[str]] = None,
    keepUnbalancedColumns: Optional[List[str]] = None,
    usedDatasetFallback: bool = False,
) -> Path:
    outputRoot.mkdir(parents=True, exist_ok=True)
    summaryPath = outputRoot / "pre_split_cleaning_summary.txt"
    normalizedKeepMissingColumns = normalizeKeepMissingColumns(keepMissingColumns)
    normalizedKeepUnbalancedColumns = normalizeKeepUnbalancedColumns(keepUnbalancedColumns)

    droppedColumns = droppedByMissingnessTraining["Variable"].tolist()
    retainedColumns = retainedByMissingnessTraining["Variable"].tolist()
    droppedSparseColumns = droppedBySparseCategoricalTraining["Variable"].tolist()
    retainedSparseColumns = retainedBySparseCategoricalTraining["Variable"].tolist()
    trainingDropLookup = droppedByMissingnessTraining.set_index("Variable")[["Missing n", "Missing %"]]
    trainingRetainedLookup = retainedByMissingnessTraining.set_index("Variable")[["Missing n", "Missing %"]]
    testMissingLookup = testMissingnessBefore.set_index("Variable")[["Missing n", "Missing %"]]

    lines = [
        "Pre-Split Data Cleaning Summary",
        "===============================",
        "",
        "Input mode: existing split datasets from info.json (`train_data` + `test_data`).",
        f"Training dataset path: {trainingPath}",
        f"Test dataset path: {testPath}",
        f"Training rows before cleaning: {trainingRowCount}",
        f"Test rows before cleaning: {testRowCount}",
        f"Target column used: {target}",
        f"Dropped variables (> {MISSINGNESS_DROP_THRESHOLD_PCT:.0f}% missing in training): {len(droppedColumns)}",
        f"Kept variables (> {MISSINGNESS_DROP_THRESHOLD_PCT:.0f}% missing in training via --keepMissing): {len(retainedColumns)}",
        (
            f"Dropped categorical variables with all but one level below "
            f"{MIN_CATEGORICAL_CLASS_PERCENT:.1f}% in training: {len(droppedSparseColumns)}"
        ),
        f"Kept sparse categorical variables via --keepUnbalanced: {len(retainedSparseColumns)}",
    ]
    if usedDatasetFallback:
        lines.append("Both split paths and `dataset` were provided; split paths took precedence.")
    if trainingDecisionNote:
        lines.append(f"Training target handling note: {trainingDecisionNote}")
    if testDecisionNote and testDecisionNote != trainingDecisionNote:
        lines.append(f"Test target handling note: {testDecisionNote}")
    if normalizedKeepMissingColumns:
        lines.append(f"Requested --keepMissing variables: {', '.join(normalizedKeepMissingColumns)}")
    if normalizedKeepUnbalancedColumns:
        lines.append(f"Requested --keepUnbalanced variables: {', '.join(normalizedKeepUnbalancedColumns)}")

    lines.extend(["", "Dropped variables based on training missingness (>20%), with test missingness for the same variables:"])
    if not droppedColumns:
        lines.append("- None")
    else:
        for variable in droppedColumns:
            trainingMissingN = int(trainingDropLookup.loc[variable, "Missing n"])
            trainingMissingPct = float(trainingDropLookup.loc[variable, "Missing %"])
            if variable in testMissingLookup.index:
                testMissingN = int(testMissingLookup.loc[variable, "Missing n"])
                testMissingPct = float(testMissingLookup.loc[variable, "Missing %"])
                lines.append(
                    f"- {variable}: training={trainingMissingN} ({trainingMissingPct:.1f}%), "
                    f"test={testMissingN} ({testMissingPct:.1f}%)"
                )
            else:
                lines.append(
                    f"- {variable}: training={trainingMissingN} ({trainingMissingPct:.1f}%), "
                    "test=column not present"
                )

    lines.extend(["", "Variables kept despite training missingness >20% (--keepMissing), with test missingness:"])
    if not retainedColumns:
        lines.append("- None")
    else:
        for variable in retainedColumns:
            trainingMissingN = int(trainingRetainedLookup.loc[variable, "Missing n"])
            trainingMissingPct = float(trainingRetainedLookup.loc[variable, "Missing %"])
            if variable in testMissingLookup.index:
                testMissingN = int(testMissingLookup.loc[variable, "Missing n"])
                testMissingPct = float(testMissingLookup.loc[variable, "Missing %"])
                lines.append(
                    f"- {variable}: training={trainingMissingN} ({trainingMissingPct:.1f}%), "
                    f"test={testMissingN} ({testMissingPct:.1f}%)"
                )
            else:
                lines.append(
                    f"- {variable}: training={trainingMissingN} ({trainingMissingPct:.1f}%), "
                    "test=column not present"
                )

    lines.extend(
        [
            "",
            (
                f"Dropped categorical variables based on training sparse level counts "
                f"(all but one level below {MIN_CATEGORICAL_CLASS_PERCENT:.1f}%), with test distribution:"
            ),
        ]
    )
    if not droppedSparseColumns:
        lines.append("- None")
    else:
        testSparseLookup = droppedBySparseCategoricalTest.set_index("Variable")
        for _, row in droppedBySparseCategoricalTraining.iterrows():
            variable = str(row["Variable"])
            trainingDistribution = str(row["Distribution"])
            testDistribution = ""
            if variable in testSparseLookup.index:
                testDistribution = str(testSparseLookup.loc[variable, "Distribution"])
            lines.append(f"- {variable}: training=[{trainingDistribution}], test=[{testDistribution}]")

    lines.extend(["", "Sparse categorical variables kept via --keepUnbalanced:"])
    if not retainedSparseColumns:
        lines.append("- None")
    else:
        for _, row in retainedBySparseCategoricalTraining.iterrows():
            lines.append(f"- {row['Variable']}: training=[{row['Distribution']}]")

    lines.extend(["", "Variables with >20% missingness in test dataset (investigation only):"])
    if highMissingnessTest.empty:
        lines.append("- None")
    else:
        for _, row in highMissingnessTest.iterrows():
            lines.append(f"- {row['Variable']}: {int(row['Missing n'])} ({float(row['Missing %']):.1f}%)")

    lines.extend(["", "Training skewed variables before outlier/implausible handling (|skew|>=1):"])
    if skewedVariablesTraining:
        lines.extend([f"- {item}" for item in skewedVariablesTraining[:20]])
    else:
        lines.append("- None")

    lines.extend(["", "Test skewed variables before outlier/implausible handling (|skew|>=1):"])
    if skewedVariablesTest:
        lines.extend([f"- {item}" for item in skewedVariablesTest[:20]])
    else:
        lines.append("- None")

    lines.extend(["", "Outlier handling (IQR rule):"])
    if bool(keepOutliers):
        lines.append("- Skipped in both training and test due to --keepOutliers flag.")
    else:
        trainingOutlierCount = int(outlierReportTraining["Affected n"].sum()) if not outlierReportTraining.empty else 0
        testOutlierCount = int(outlierReportTest["Affected n"].sum()) if not outlierReportTest.empty else 0
        lines.append(f"- Training outlier values set to NaN: {trainingOutlierCount}")
        lines.append(f"- Test outlier values set to NaN: {testOutlierCount}")

    lines.extend(["", "Implausible-value handling:"])
    if bool(keepImplausible):
        lines.append("- Skipped in both training and test due to --keepImplausible flag.")
    else:
        trainingImplausibleCount = int(implausibleReportTraining["Affected n"].sum()) if not implausibleReportTraining.empty else 0
        testImplausibleCount = int(implausibleReportTest["Affected n"].sum()) if not implausibleReportTest.empty else 0
        lines.append(f"- Training implausible values set to NaN: {trainingImplausibleCount}")
        lines.append(f"- Test implausible values set to NaN: {testImplausibleCount}")

    summaryPath.write_text("\n".join(lines), encoding="utf-8")

    testMissingnessForDropped = pd.DataFrame({"Variable": droppedColumns})
    if not testMissingnessForDropped.empty:
        testMissingnessForDropped = testMissingnessForDropped.merge(
            testMissingnessBefore[["Variable", "Missing n", "Missing %"]],
            how="left",
            on="Variable",
        )
        testMissingnessForDropped["Column present in test"] = testMissingnessForDropped["Missing n"].notna()
    else:
        testMissingnessForDropped = pd.DataFrame(columns=["Variable", "Missing n", "Missing %", "Column present in test"])

    testMissingnessForRetained = pd.DataFrame({"Variable": retainedColumns})
    if not testMissingnessForRetained.empty:
        testMissingnessForRetained = testMissingnessForRetained.merge(
            testMissingnessBefore[["Variable", "Missing n", "Missing %"]],
            how="left",
            on="Variable",
        )
        testMissingnessForRetained["Column present in test"] = testMissingnessForRetained["Missing n"].notna()
    else:
        testMissingnessForRetained = pd.DataFrame(
            columns=["Variable", "Missing n", "Missing %", "Column present in test"]
        )

    with pd.ExcelWriter(outputRoot / "pre_split_cleaning_report.xlsx") as writer:
        droppedByMissingnessTraining.to_excel(writer, sheet_name="training_dropped_missing_gt20", index=False)
        retainedByMissingnessTraining.to_excel(writer, sheet_name="training_kept_missing_gt20", index=False)
        droppedBySparseCategoricalTraining.to_excel(writer, sheet_name="training_dropped_sparse", index=False)
        retainedBySparseCategoricalTraining.to_excel(writer, sheet_name="training_kept_sparse", index=False)
        droppedBySparseCategoricalTest.to_excel(writer, sheet_name="test_sparse_for_train_drops", index=False)
        testMissingnessForDropped.to_excel(writer, sheet_name="test_missing_for_training_drops", index=False)
        testMissingnessForRetained.to_excel(writer, sheet_name="test_missing_for_kept_gt20", index=False)
        highMissingnessTest.to_excel(writer, sheet_name="test_missing_gt20_investigation", index=False)
        outlierReportTraining.to_excel(writer, sheet_name="training_outliers_set_to_nan", index=False)
        outlierReportTest.to_excel(writer, sheet_name="test_outliers_set_to_nan", index=False)
        implausibleReportTraining.to_excel(writer, sheet_name="training_implausible_set_to_nan", index=False)
        implausibleReportTest.to_excel(writer, sheet_name="test_implausible_set_to_nan", index=False)
        pd.DataFrame({"SkewedVariable": skewedVariablesTraining}).to_excel(
            writer,
            sheet_name="training_skewed_variables",
            index=False,
        )
        pd.DataFrame({"SkewedVariable": skewedVariablesTest}).to_excel(
            writer,
            sheet_name="test_skewed_variables",
            index=False,
        )

    return summaryPath


def loadSplitDataFromInfo(
    config: Dict[str, object],
    outputRoot: Path,
    keepOutliers: bool = False,
    keepImplausible: bool = False,
    keepMissingColumns: Optional[List[str]] = None,
    keepUnbalancedColumns: Optional[List[str]] = None,
) -> Tuple[List[Tuple[str, Path, pd.DataFrame]], Path, Path, Path]:
    configuredTrainingPath = resolveOptionalInfoPath(config, "train_data")
    configuredTestPath = resolveOptionalInfoPath(config, "test_data")
    if configuredTrainingPath is not None or configuredTestPath is not None:
        if configuredTrainingPath is None or configuredTestPath is None:
            raise ValueError(
                "When using explicit split input in info.json, both `train_data` and `test_data` must be provided."
            )

        trainingFrameRaw, testFrameRaw = loadValidatedTrainingAndTestData(
            configuredTrainingPath,
            configuredTestPath,
            config,
        )

        selectedVariablesRaw, configuredTarget = loadVariableAndTargetConfig(config, trainingFrameRaw.columns.tolist())
        trainingFramePrepared, target, trainingDecisionNote = pickTargetAndDropMimics(
            trainingFrameRaw.copy(),
            configuredTarget,
        )
        testFramePrepared, _, testDecisionNote = pickTargetAndDropMimics(
            testFrameRaw.copy(),
            configuredTarget,
        )

        if target not in trainingFramePrepared.columns:
            raise ValueError(f"Could not identify target column `{target}` in training dataset.")
        if target not in testFramePrepared.columns:
            raise ValueError(f"Could not identify target column `{target}` in test dataset.")

        selectedVariables = [
            value
            for value in selectedVariablesRaw
            if value in trainingFramePrepared.columns and value != target and value not in ID_COLUMNS
        ]

        if not selectedVariables:
            selectedVariables = [
                column
                for column in trainingFramePrepared.columns
                if column not in ID_COLUMNS and column != target
            ]

        testMissingnessBeforeVariables = [
            value for value in selectedVariables if value in testFramePrepared.columns and value != target
        ]
        testMissingnessBefore = computeMissingness(testFramePrepared, testMissingnessBeforeVariables)
        highMissingnessTest = (
            testMissingnessBefore.loc[testMissingnessBefore["Missing %"] > MISSINGNESS_DROP_THRESHOLD_PCT]
            .copy()
            .reset_index(drop=True)
        )

        (
            cleanedTrainingFrame,
            _,
            _,
            droppedByMissingnessTraining,
            retainedByMissingnessTraining,
            droppedBySparseCategoricalTraining,
            retainedBySparseCategoricalTraining,
            outlierReportTraining,
            implausibleReportTraining,
            skewedVariablesTraining,
            _,
        ) = cleanDatasetBeforeSplit(
            trainingFramePrepared,
            config,
            keepOutliers=bool(keepOutliers),
            keepImplausible=bool(keepImplausible),
            keepMissingColumns=keepMissingColumns,
            keepUnbalancedColumns=keepUnbalancedColumns,
        )

        dropColumnsTraining = droppedByMissingnessTraining["Variable"].tolist()
        sparseDropColumnsTraining = droppedBySparseCategoricalTraining["Variable"].tolist()
        (
            cleanedTestFrame,
            _,
            _,
            _,
            _,
            droppedBySparseCategoricalTest,
            _,
            outlierReportTest,
            implausibleReportTest,
            skewedVariablesTest,
            _,
        ) = cleanDatasetBeforeSplit(
            testFramePrepared,
            config,
            keepOutliers=bool(keepOutliers),
            keepImplausible=bool(keepImplausible),
            keepMissingColumns=keepMissingColumns,
            keepUnbalancedColumns=keepUnbalancedColumns,
            forcedDropColumns=dropColumnsTraining,
            forcedSparseCategoricalDropColumns=sparseDropColumnsTraining,
        )

        summaryPath = writeExistingSplitCleaningSummary(
            outputRoot=outputRoot,
            trainingPath=configuredTrainingPath,
            testPath=configuredTestPath,
            target=target,
            trainingDecisionNote=trainingDecisionNote,
            testDecisionNote=testDecisionNote,
            testMissingnessBefore=testMissingnessBefore,
            droppedByMissingnessTraining=droppedByMissingnessTraining,
            retainedByMissingnessTraining=retainedByMissingnessTraining,
            droppedBySparseCategoricalTraining=droppedBySparseCategoricalTraining,
            retainedBySparseCategoricalTraining=retainedBySparseCategoricalTraining,
            droppedBySparseCategoricalTest=droppedBySparseCategoricalTest,
            highMissingnessTest=highMissingnessTest,
            outlierReportTraining=outlierReportTraining,
            outlierReportTest=outlierReportTest,
            implausibleReportTraining=implausibleReportTraining,
            implausibleReportTest=implausibleReportTest,
            skewedVariablesTraining=skewedVariablesTraining,
            skewedVariablesTest=skewedVariablesTest,
            trainingRowCount=len(trainingFramePrepared),
            testRowCount=len(testFramePrepared),
            keepOutliers=bool(keepOutliers),
            keepImplausible=bool(keepImplausible),
            keepMissingColumns=keepMissingColumns,
            keepUnbalancedColumns=keepUnbalancedColumns,
            usedDatasetFallback="dataset" in config,
        )

        cleanedTrainingFrame, cleanedTestFrame = validateTrainingAndTestVariableTypes(
            cleanedTrainingFrame,
            cleanedTestFrame,
            config,
        )
        savedTrainingPath, savedTestPath = persistCleanedSplitDatasets(cleanedTrainingFrame, cleanedTestFrame)
        splitData = [
            ("train", savedTrainingPath, cleanedTrainingFrame.copy()),
            ("test", savedTestPath, cleanedTestFrame.copy()),
        ]
        return splitData, summaryPath, savedTrainingPath, savedTestPath

    datasetPath = resolveDatasetPath(config)
    fullDataset = readConfiguredTabularData(datasetPath, config, datasetLabel="dataset")
    selectedVariables, configuredTarget = loadVariableAndTargetConfig(config, fullDataset.columns.tolist())

    (
        cleanedFrame,
        target,
        decisionNote,
        droppedByMissingness,
        retainedByMissingness,
        droppedBySparseCategorical,
        retainedBySparseCategorical,
        outlierReport,
        implausibleReport,
        skewedVariables,
        variablesAfterCleaning,
    ) = cleanDatasetBeforeSplit(
        fullDataset,
        config,
        keepOutliers=bool(keepOutliers),
        keepImplausible=bool(keepImplausible),
        keepMissingColumns=keepMissingColumns,
        keepUnbalancedColumns=keepUnbalancedColumns,
    )

    if target not in cleanedFrame.columns:
        raise ValueError(f"Could not identify target column `{target}` after cleaning.")
    trainingFrame, testFrame, splitSelectionNote = createStratifiedTrainTestSplit(
        dataFrame=cleanedFrame,
        targetColumn=target,
        randomSeed=FIXED_RANDOM_SEED,
        fullCaseColumns=variablesAfterCleaning,
    )

    trainingFrame, testFrame = validateTrainingAndTestVariableTypes(trainingFrame, testFrame, config)
    savedTrainingPath, savedTestPath = persistCleanedSplitDatasets(trainingFrame, testFrame)
    writeGeneratedSplitMetadata(datasetPath, target, FIXED_RANDOM_SEED)

    summaryPath = writePreSplitCleaningSummary(
        outputRoot=outputRoot,
        sourceDatasetPath=datasetPath,
        target=target,
        decisionNote=decisionNote,
        droppedByMissingness=droppedByMissingness,
        retainedByMissingness=retainedByMissingness,
        droppedBySparseCategorical=droppedBySparseCategorical,
        retainedBySparseCategorical=retainedBySparseCategorical,
        outlierReport=outlierReport,
        implausibleReport=implausibleReport,
        skewedVariables=skewedVariables,
        variablesBeforeCount=len([v for v in selectedVariables if v != configuredTarget and v not in ID_COLUMNS]),
        variablesAfterCount=len([v for v in selectedVariables if v in cleanedFrame.columns and v != target and v not in ID_COLUMNS]),
        nRows=len(cleanedFrame),
        keepOutliers=bool(keepOutliers),
        keepImplausible=bool(keepImplausible),
        keepMissingColumns=keepMissingColumns,
        keepUnbalancedColumns=keepUnbalancedColumns,
        splitSelectionNote=splitSelectionNote,
    )

    splitData = [
        ("train", savedTrainingPath, trainingFrame.copy()),
        ("test", savedTestPath, testFrame.copy()),
    ]
    return splitData, summaryPath, savedTrainingPath, savedTestPath


def pickTargetAndDropMimics(df: pd.DataFrame, configuredTarget: str) -> Tuple[pd.DataFrame, str, str]:
    trueLike = [c for c in df.columns if ("sepsis" in normalizeName(c) and "true" in normalizeName(c))]
    mimicLike = [c for c in df.columns if ("sepsis" in normalizeName(c) and "mimic" in normalizeName(c))]
    if not trueLike or not mimicLike:
        return df, configuredTarget, ""

    chosenTarget = configuredTarget if configuredTarget in trueLike else trueLike[0]
    dropCols = [c for c in mimicLike if c != chosenTarget]
    out = df.drop(columns=dropCols, errors="ignore")
    note = (
        f"Found true-sepsis and mimic columns; used `{chosenTarget}` as target and dropped "
        f"{', '.join(dropCols) if dropCols else 'none'}."
    )
    return out, chosenTarget, note


def loadVariableAndTargetConfig(config: Dict[str, object], columns: List[str]) -> Tuple[List[str], str]:
    defaultTarget = "true_sepsis"
    if not config:
        target = defaultTarget if defaultTarget in columns else ""
        variables = [c for c in columns if c not in ID_COLUMNS and c != target]
        return variables, target

    target = str(config.get("target", defaultTarget)).strip() or defaultTarget
    variablesRaw = config.get("variables", [])
    variables = [v for v in variablesRaw if isinstance(v, str) and v in columns and v != target]
    if not variables:
        variables = [c for c in columns if c not in ID_COLUMNS and c != target]
    return variables, target


def resolveTarget(df: pd.DataFrame, target: str) -> pd.Series:
    if target in df.columns:
        numeric = pd.to_numeric(df[target], errors="coerce")
        return numeric.where(numeric.isin([0, 1]))
    raise ValueError(f"Could not identify target column `{target}` in dataset.")


def inferVariableType(series: pd.Series) -> str:
    clean = series.dropna()
    if clean.empty:
        return "unknown"
    numeric = pd.to_numeric(clean, errors="coerce")
    numericShare = float(numeric.notna().mean())
    uniqueCount = clean.nunique()
    if numericShare >= 0.95:
        if uniqueCount <= 2:
            return "binary"
        if uniqueCount <= 10:
            return "ordinal"
        return "continuous"
    return "categorical"


def resolveCategoricalVariablesForBalanceRule(
    df: pd.DataFrame,
    variables: List[str],
    config: Dict[str, object],
) -> List[str]:
    if "categorical" in config:
        rawCategorical = config.get("categorical")
        if not isinstance(rawCategorical, list):
            raise ValueError("`categorical` in info.json must be a list of column names when provided.")
        categoricalSet = {str(value).strip() for value in rawCategorical if isinstance(value, str) and str(value).strip()}
        return [variable for variable in variables if variable in categoricalSet and variable in df.columns]

    categoricalTypes = {"binary", "ordinal", "categorical"}
    return [
        variable
        for variable in variables
        if variable in df.columns and inferVariableType(df[variable]) in categoricalTypes
    ]


def formatCategoryDistribution(valueCounts: pd.Series) -> str:
    if valueCounts.empty:
        return ""
    totalCount = int(valueCounts.sum())
    if totalCount <= 0:
        return ""
    return "; ".join(
        f"{level}: {int(count)} ({100.0 * int(count) / float(totalCount):.1f}%)"
        for level, count in valueCounts.items()
    )


def createSparseCategoricalReportFrame(rows: List[Dict[str, object]]) -> pd.DataFrame:
    columns = [
        "Variable",
        "Column present",
        "Observed levels",
        f"Levels with % >= {MIN_CATEGORICAL_CLASS_PERCENT:.1f}",
        "Reason",
        "Distribution",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def identifySparseCategoricalVariables(
    df: pd.DataFrame,
    variables: List[str],
    config: Dict[str, object],
    keepUnbalancedColumns: Optional[List[str]] = None,
    forcedDropColumns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    keepSet = set(normalizeKeepUnbalancedColumns(keepUnbalancedColumns))
    forcedSet = {str(value).strip() for value in (forcedDropColumns or []) if str(value).strip()}
    categoricalVariables = resolveCategoricalVariablesForBalanceRule(df, variables, config)
    candidateVariables = sorted(forcedSet) if forcedSet else categoricalVariables

    droppedRows: List[Dict[str, object]] = []
    retainedRows: List[Dict[str, object]] = []
    for variable in candidateVariables:
        if forcedSet and variable not in forcedSet:
            continue

        columnPresent = variable in df.columns
        if columnPresent:
            valueCounts = df[variable].dropna().astype("string").value_counts(dropna=True)
            observedLevelCount = int(len(valueCounts))
            nonMissingCount = int(valueCounts.sum())
            if nonMissingCount > 0:
                levelPercentages = 100.0 * valueCounts / float(nonMissingCount)
            else:
                levelPercentages = valueCounts.astype(float)
            adequateLevelCount = int((levelPercentages >= MIN_CATEGORICAL_CLASS_PERCENT).sum())
            distributionText = formatCategoryDistribution(valueCounts)
        else:
            observedLevelCount = 0
            adequateLevelCount = 0
            distributionText = ""

        if forcedSet:
            reason = "Dropped because this variable was sparse-categorical in the training dataset."
            droppedRows.append(
                {
                    "Variable": variable,
                    "Column present": bool(columnPresent),
                    "Observed levels": observedLevelCount,
                    f"Levels with % >= {MIN_CATEGORICAL_CLASS_PERCENT:.1f}": adequateLevelCount,
                    "Reason": reason,
                    "Distribution": distributionText,
                }
            )
            continue

        if adequateLevelCount > 1:
            continue

        reason = (
            f"All but at most one non-missing categorical level had fewer than "
            f"{MIN_CATEGORICAL_CLASS_PERCENT:.1f}% of non-missing observations."
        )
        row = {
            "Variable": variable,
            "Column present": bool(columnPresent),
            "Observed levels": observedLevelCount,
            f"Levels with % >= {MIN_CATEGORICAL_CLASS_PERCENT:.1f}": adequateLevelCount,
            "Reason": reason,
            "Distribution": distributionText,
        }
        if variable in keepSet:
            retainedRows.append(row)
        else:
            droppedRows.append(row)

    return createSparseCategoricalReportFrame(droppedRows), createSparseCategoricalReportFrame(retainedRows)


def formatCountPct(count: int, denom: int) -> str:
    if denom <= 0:
        return f"{count} (NA)"
    return f"{count} ({100.0 * count / denom:.1f}%)"


def formatPValue(pValue: Optional[float]) -> str:
    if pValue is None or pd.isna(pValue):
        return "NA"
    if pValue < 0.001:
        return "<0.001"
    return f"{pValue:.3f}"


def summarizeContinuous(series: pd.Series) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "NA"
    q1, median, q3 = clean.quantile([0.25, 0.5, 0.75]).tolist()
    return f"{median:.2f} [{q1:.2f}, {q3:.2f}]"


def runContinuousTest(series: pd.Series, outcome: pd.Series) -> Tuple[str, str]:
    x = pd.to_numeric(series, errors="coerce")
    g0 = x[(outcome == 0) & x.notna()]
    g1 = x[(outcome == 1) & x.notna()]
    if len(g0) < 2 or len(g1) < 2:
        return "Not tested", "NA"

    normal0 = len(g0) >= 3 and len(g0) <= 5000 and stats.shapiro(g0).pvalue > 0.05
    normal1 = len(g1) >= 3 and len(g1) <= 5000 and stats.shapiro(g1).pvalue > 0.05
    if normal0 and normal1:
        pValue = stats.ttest_ind(g0, g1, equal_var=False, nan_policy="omit").pvalue
        return "Welch t-test", formatPValue(float(pValue))
    pValue = stats.mannwhitneyu(g0, g1, alternative="two-sided").pvalue
    return "Mann-Whitney U", formatPValue(float(pValue))


def runCategoricalTest(series: pd.Series, outcome: pd.Series) -> Tuple[str, str]:
    cat = series.astype("string")
    valid = outcome.isin([0, 1]) & cat.notna()
    table = pd.crosstab(cat[valid], outcome[valid])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return "Not tested", "NA"
    try:
        _, pValue, _, expected = stats.chi2_contingency(table.values, correction=False)
    except ValueError:
        return "Chi-square", "NA"
    if table.shape == (2, 2) and (expected < 5).any():
        fisherP = stats.fisher_exact(table.values)[1]
        return "Fisher exact", formatPValue(float(fisherP))
    return "Chi-square", formatPValue(float(pValue))


def explainContinuousTest(series: pd.Series, outcome: pd.Series) -> Tuple[str, str, str]:
    x = pd.to_numeric(series, errors="coerce")
    g0 = x[(outcome == 0) & x.notna()]
    g1 = x[(outcome == 1) & x.notna()]
    if len(g0) < 2 or len(g1) < 2:
        return (
            "Not tested",
            "NA",
            f"Continuous variable with insufficient non-missing observations per outcome group (n0={len(g0)}, n1={len(g1)}).",
        )

    normal0 = len(g0) >= 3 and len(g0) <= 5000 and stats.shapiro(g0).pvalue > 0.05
    normal1 = len(g1) >= 3 and len(g1) <= 5000 and stats.shapiro(g1).pvalue > 0.05
    if normal0 and normal1:
        pValue = stats.ttest_ind(g0, g1, equal_var=False, nan_policy="omit").pvalue
        return (
            "Welch t-test",
            formatPValue(float(pValue)),
            "Continuous variable; both outcome groups pass Shapiro normality (p > 0.05), so Welch t-test is used.",
        )

    pValue = stats.mannwhitneyu(g0, g1, alternative="two-sided").pvalue
    return (
        "Mann-Whitney U",
        formatPValue(float(pValue)),
        "Continuous variable; at least one outcome group fails Shapiro normality, so Mann-Whitney U is used.",
    )


def explainCategoricalTest(series: pd.Series, outcome: pd.Series) -> Tuple[str, str, str]:
    cat = series.astype("string")
    valid = outcome.isin([0, 1]) & cat.notna()
    table = pd.crosstab(cat[valid], outcome[valid])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return (
            "Not tested",
            "NA",
            f"Categorical variable with degenerate contingency table shape={tuple(table.shape)}.",
        )

    try:
        _, pValue, _, expected = stats.chi2_contingency(table.values, correction=False)
    except ValueError:
        return (
            "Chi-square",
            "NA",
            "Categorical variable; chi-square computation failed due to degenerate counts.",
        )

    if table.shape == (2, 2) and (expected < 5).any():
        fisherP = stats.fisher_exact(table.values)[1]
        return (
            "Fisher exact",
            formatPValue(float(fisherP)),
            f"Categorical 2x2 table with sparse expected counts (min expected={float(expected.min()):.3f}); Fisher exact is used.",
        )

    return (
        "Chi-square",
        formatPValue(float(pValue)),
        f"Categorical contingency table suitable for chi-square (shape={tuple(table.shape)}, min expected={float(expected.min()):.3f}).",
    )


def buildDescriptiveTestRationaleForDataset(
    splitName: str,
    splitPath: Path,
    df: pd.DataFrame,
    config: Dict[str, object],
) -> pd.DataFrame:
    variables, target = loadVariableAndTargetConfig(config, df.columns.tolist())
    df, target, _ = pickTargetAndDropMimics(df.copy(), target)
    outcome = resolveTarget(df, target)
    variables = [v for v in variables if v in df.columns and v != target and v not in ID_COLUMNS]

    rows: List[Dict[str, str]] = []
    for variable in variables:
        series = df[variable]
        variableType = inferVariableType(series)
        if variableType == "continuous":
            testName, pValue, rationale = explainContinuousTest(series, outcome)
        else:
            testName, pValue, rationale = explainCategoricalTest(series, outcome)

        rows.append(
            {
                "Split": str(splitName),
                "DataPath": str(splitPath),
                "Target": str(target),
                "Variable": str(variable),
                "VariableType": str(variableType),
                "TestUsed": str(testName),
                "PValue": str(pValue),
                "Rationale": str(rationale),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["Split", "DataPath", "Target", "Variable", "VariableType", "TestUsed", "PValue", "Rationale"]
        )
    return pd.DataFrame(rows)


def exportDescriptiveTestRationaleByVariable(
    splitData: List[Tuple[str, Path, pd.DataFrame]],
    config: Dict[str, object],
    outputRoot: Path,
) -> Tuple[Path, Path]:
    outputRoot.mkdir(parents=True, exist_ok=True)
    rationaleFrames: List[pd.DataFrame] = []
    for splitName, splitPath, splitFrame in splitData:
        rationaleFrames.append(
            buildDescriptiveTestRationaleForDataset(
                splitName=splitName,
                splitPath=splitPath,
                df=splitFrame,
                config=config,
            )
        )

    if rationaleFrames:
        rationaleTable = pd.concat(rationaleFrames, ignore_index=True)
    else:
        rationaleTable = pd.DataFrame(
            columns=["Split", "DataPath", "Target", "Variable", "VariableType", "TestUsed", "PValue", "Rationale"]
        )

    rationaleTable = rationaleTable.sort_values(["Split", "Variable"]).reset_index(drop=True)

    csvPath = outputRoot / "descriptive_test_rationale_by_variable.csv"
    xlsxPath = outputRoot / "descriptive_test_rationale_by_variable.xlsx"
    rationaleTable.to_csv(csvPath, index=False)
    with pd.ExcelWriter(xlsxPath) as writer:
        rationaleTable.to_excel(writer, sheet_name="all", index=False)
        for splitName in sorted(rationaleTable["Split"].dropna().unique().tolist()):
            subset = rationaleTable.loc[rationaleTable["Split"] == splitName].reset_index(drop=True)
            subset.to_excel(writer, sheet_name=str(splitName), index=False)

    return csvPath, xlsxPath


def buildTable1(
    df: pd.DataFrame,
    variables: List[str],
    outcome: pd.Series,
    trueColumnName: str,
    falseColumnName: str,
) -> pd.DataFrame:
    outRows: List[Dict[str, str]] = []
    total = int(outcome.isin([0, 1]).sum())
    nTrue = int((outcome == 1).sum())
    nFalse = int((outcome == 0).sum())

    for variable in variables:
        if variable not in df.columns:
            continue
        series = df[variable]
        variableType = inferVariableType(series)
        missingCount = int(series.isna().sum())
        missingText = formatCountPct(missingCount, len(df))

        if variableType == "continuous":
            testName, pValue = runContinuousTest(series, outcome)
            outRows.append(
                {
                    "Variable": variable,
                    "Level": "",
                    "Overall": summarizeContinuous(series[outcome.isin([0, 1])]),
                    trueColumnName: summarizeContinuous(series[outcome == 1]),
                    falseColumnName: summarizeContinuous(series[outcome == 0]),
                    "Missing n (%)": missingText,
                    "Test": testName,
                    "P-value": pValue,
                }
            )
            continue

        cat = series.astype("string").replace({"<NA>": pd.NA})
        valid = cat.notna() & outcome.isin([0, 1])
        testName, pValue = runCategoricalTest(cat, outcome)
        outRows.append(
            {
                "Variable": variable,
                "Level": "",
                "Overall": "",
                trueColumnName: "",
                falseColumnName: "",
                "Missing n (%)": missingText,
                "Test": testName,
                "P-value": pValue,
            }
        )

        levels = cat[valid].value_counts().head(MAX_CATEGORIES).index.tolist()
        for level in levels:
            mask = cat == level
            outRows.append(
                {
                    "Variable": "",
                    "Level": str(level),
                    "Overall": formatCountPct(int((mask & outcome.isin([0, 1])).sum()), total),
                    trueColumnName: formatCountPct(int((mask & (outcome == 1)).sum()), nTrue),
                    falseColumnName: formatCountPct(int((mask & (outcome == 0)).sum()), nFalse),
                    "Missing n (%)": "",
                    "Test": "",
                    "P-value": "",
                }
            )
    return pd.DataFrame(outRows)


def computeMissingness(df: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Variable": variables,
            "Missing n": [int(df[v].isna().sum()) for v in variables],
            "Missing %": [100.0 * float(df[v].isna().mean()) for v in variables],
        }
    ).sort_values("Missing %", ascending=False)


def sanitizeFileName(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")
    return safe or "variable"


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


def localLoess(x: np.ndarray, y: np.ndarray, xGrid: np.ndarray, bandwidth: float = 0.18) -> np.ndarray:
    fitted = np.full_like(xGrid, np.nan, dtype=float)
    for index, x0 in enumerate(xGrid):
        weights = np.exp(-0.5 * ((x - x0) / bandwidth) ** 2)
        if np.sum(weights) <= 0:
            continue
        design = np.column_stack([np.ones_like(x), x - x0])
        beta, *_ = np.linalg.lstsq(design * weights[:, None], y * weights, rcond=None)
        fitted[index] = beta[0]
    return fitted


def createDistributionPlot(
    series: pd.Series,
    outcome: pd.Series,
    title: str,
    path: Path,
    trueLabel: str,
    falseLabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    variableType = inferVariableType(series)
    if variableType == "continuous":
        x = pd.to_numeric(series, errors="coerce")
        ax.hist(x[outcome == 0].dropna(), bins=20, alpha=0.5, density=True, label=falseLabel)
        ax.hist(x[outcome == 1].dropna(), bins=20, alpha=0.5, density=True, label=trueLabel)
        ax.set_ylabel("Density")
        ax.set_xlabel(title)
    else:
        cat = series.astype("string")
        valid = cat.notna() & outcome.isin([0, 1])
        table = pd.crosstab(outcome[valid], cat[valid])
        table = table.loc[:, table.sum().sort_values(ascending=False).head(MAX_CATEGORIES).index]
        prop = table.div(table.sum(axis=1), axis=0).fillna(0.0)
        bottoms = np.zeros(2)
        for idx, column in enumerate(prop.columns):
            values = prop.reindex([0, 1]).fillna(0)[column].to_numpy()
            ax.bar([0, 1], values, bottom=bottoms, label=str(column))
            bottoms += values
        ax.set_ylim(0, 1)
        ax.set_ylabel("Proportion")
        ax.set_xlabel("Outcome")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([falseLabel, trueLabel])
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    saveFigureWithPdf(fig, path, format="svg")
    plt.close(fig)


def createBoxplot(
    series: pd.Series,
    outcome: pd.Series,
    title: str,
    path: Path,
    trueLabel: str,
    falseLabel: str,
) -> None:
    x = pd.to_numeric(series, errors="coerce")
    g0 = x[outcome == 0].dropna()
    g1 = x[outcome == 1].dropna()
    if g0.empty or g1.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([g0, g1], tick_labels=[falseLabel, trueLabel])
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    saveFigureWithPdf(fig, path, format="svg")
    plt.close(fig)


def createLoessPlot(
    series: pd.Series,
    outcome: pd.Series,
    title: str,
    path: Path,
    trueLabel: str,
    falseLabel: str,
) -> None:
    if inferVariableType(series) == "continuous":
        y = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    else:
        cat = series.astype("string")
        levels = cat.dropna().value_counts().head(MAX_CATEGORIES).index.tolist()
        mapping = {str(level): index for index, level in enumerate(levels)}
        y = cat.map(mapping).astype(float).to_numpy()
    x = outcome.to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 8:
        return
    rng = np.random.default_rng(42)
    xJitter = np.clip(x[valid] + rng.normal(0.0, 0.06, size=valid.sum()), -0.2, 1.2)
    yClean = y[valid]
    xGrid = np.linspace(-0.05, 1.05, 120)
    yFit = localLoess(xJitter, yClean, xGrid)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(xJitter, yClean, alpha=0.25, s=12)
    ax.plot(xGrid, yFit, linewidth=2, color="#000000")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([falseLabel, trueLabel])
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    saveFigureWithPdf(fig, path, format="svg")
    plt.close(fig)


def generatePlots(
    df: pd.DataFrame,
    variables: List[str],
    outcome: pd.Series,
    plotsDir: Path,
    trueLabel: str,
    falseLabel: str,
) -> Dict[str, int]:
    distributionsDir = plotsDir / "distributions"
    boxplotsDir = plotsDir / "boxplots"
    loessDir = plotsDir / "LOESS"
    for folder in [distributionsDir, boxplotsDir, loessDir]:
        folder.mkdir(parents=True, exist_ok=True)
    counts = {"distributions": 0, "boxplots": 0, "loess": 0}
    for variable in variables:
        if variable not in df.columns:
            continue
        fileName = f"{sanitizeFileName(variable)}.svg"
        createDistributionPlot(
            df[variable],
            outcome,
            variable,
            distributionsDir / fileName,
            trueLabel=trueLabel,
            falseLabel=falseLabel,
        )
        if (distributionsDir / fileName).exists():
            counts["distributions"] += 1
        if inferVariableType(df[variable]) == "continuous":
            createBoxplot(
                df[variable],
                outcome,
                variable,
                boxplotsDir / fileName,
                trueLabel=trueLabel,
                falseLabel=falseLabel,
            )
            if (boxplotsDir / fileName).exists():
                counts["boxplots"] += 1
        createLoessPlot(
            df[variable],
            outcome,
            variable,
            loessDir / fileName,
            trueLabel=trueLabel,
            falseLabel=falseLabel,
        )
        if (loessDir / fileName).exists():
            counts["loess"] += 1
    return counts


def detectSkewed(df: pd.DataFrame, variables: List[str]) -> List[str]:
    lines = []
    for variable in variables:
        if variable not in df.columns or inferVariableType(df[variable]) != "continuous":
            continue
        x = pd.to_numeric(df[variable], errors="coerce").dropna()
        if len(x) < 8:
            continue
        skew = float(x.skew())
        if abs(skew) >= 1.0:
            lines.append(f"{variable}: skewness {skew:.2f}")
    return lines


def detectOutliers(df: pd.DataFrame, variables: List[str]) -> List[str]:
    lines = []
    for variable in variables:
        if variable not in df.columns or inferVariableType(df[variable]) != "continuous":
            continue
        x = pd.to_numeric(df[variable], errors="coerce").dropna()
        if len(x) < 8:
            continue
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        nOut = int(((x < low) | (x > high)).sum())
        if nOut > 0:
            lines.append(f"{variable}: {nOut} outliers ({100.0 * nOut / len(x):.1f}%)")
    return lines


def detectImplausible(df: pd.DataFrame) -> List[str]:
    lines = []
    for variable, (low, high) in IMPLAUSIBLE_RULES.items():
        if variable not in df.columns:
            continue
        x = pd.to_numeric(df[variable], errors="coerce").dropna()
        nBad = int(((x < low) | (x > high)).sum())
        if nBad > 0:
            lines.append(f"{variable}: {nBad} values outside [{low}, {high}]")
    return lines


def writeTableLatex(table: pd.DataFrame, path: Path) -> None:
    latex = table.to_latex(
        index=False,
        longtable=True,
        caption="Table 1. Baseline characteristics stratified by target outcome.",
        label="tab:table1",
        escape=True,
    )
    wrapped = (
        "% Requires: \\usepackage{longtable}, \\usepackage{booktabs}, \\usepackage{pdflscape}\n"
        "\\begin{landscape}\n"
        f"{latex}\n"
        "\\end{landscape}\n"
    )
    path.write_text(wrapped, encoding="utf-8")


def writeSummary(
    outputPath: Path,
    nPatients: int,
    variables: List[str],
    target: str,
    outcome: pd.Series,
    missingness: pd.DataFrame,
    skewed: List[str],
    outliers: List[str],
    implausible: List[str],
    plotCounts: Dict[str, int],
    decisionNote: str,
    dataSourceNote: str,
    completePatients: int,
) -> None:
    fullCaseVariables = int((missingness["Missing n"] == 0).sum())
    lines = [
        "Descriptive Statistics Summary",
        "==============================",
        "",
        f"Patients: {nPatients}",
        f"Included variables: {len(variables)}",
        f"Target: {target}",
        f"Target=1 count: {int((outcome == 1).sum())}",
        f"Target=0 count: {int((outcome == 0).sum())}",
        f"Target missing: {int(outcome.isna().sum())}",
        f"Full-case variables: {fullCaseVariables}/{len(missingness)}",
    ]
    lines += [f"Data source note: {dataSourceNote}"]
    if decisionNote:
        lines += [f"Target handling note: {decisionNote}"]

    topMissing = missingness.head(10)
    lines += ["", "Top missing variables:"]
    for _, row in topMissing.iterrows():
        if row["Missing n"] > 0:
            lines.append(f"- {row['Variable']}: {int(row['Missing n'])} ({row['Missing %']:.1f}%)")
    lines += ["", "Skewed variables (|skew|>=1):"]
    lines += [f"- {line}" for line in skewed[:10]] if skewed else ["- None"]
    lines += ["", "Outliers (IQR rule):"]
    lines += [f"- {line}" for line in outliers[:10]] if outliers else ["- None"]
    lines += ["", "Implausible values:"]
    lines += [f"- {line}" for line in implausible] if implausible else ["- None"]
    lines += [
        "",
        f"Plots generated: distributions={plotCounts['distributions']}, "
        f"boxplots={plotCounts['boxplots']}, LOESS={plotCounts['loess']}",
        f"Complete patient records (all included variables non-missing): {completePatients}/{nPatients}",
        "",
    ]
    outputPath.write_text("\n".join(lines), encoding="utf-8")


def runDescriptiveAnalysisForDataset(
    splitName: str,
    splitPath: Path,
    df: pd.DataFrame,
    config: Dict[str, object],
    outputRoot: Path,
    preSplitSummaryPath: Optional[Path] = None,
) -> Path:
    variables, target = loadVariableAndTargetConfig(config, df.columns.tolist())
    df, target, decisionNote = pickTargetAndDropMimics(df, target)
    outcome = resolveTarget(df, target)
    variables = [v for v in variables if v in df.columns and v != target and v not in ID_COLUMNS]
    trueColumnName = target
    falseColumnName = FALSE_COLUMN_NAME
    dataSourceNote = f"Dataset split: {splitName}; path: {splitPath}"
    if preSplitSummaryPath is not None:
        dataSourceNote = f"{dataSourceNote}; pre-split cleaning summary: {preSplitSummaryPath}"

    outputDir = outputRoot / splitName
    tablesDir = outputDir / "tables-and-texts"
    plotsDir = outputDir / "plots"
    tablesDir.mkdir(parents=True, exist_ok=True)
    plotsDir.mkdir(parents=True, exist_ok=True)

    table1 = buildTable1(
        df=df,
        variables=variables,
        outcome=outcome,
        trueColumnName=trueColumnName,
        falseColumnName=falseColumnName,
    )
    missingness = computeMissingness(df, variables)
    plotCounts = generatePlots(
        df=df,
        variables=variables,
        outcome=outcome,
        plotsDir=plotsDir,
        trueLabel=trueColumnName,
        falseLabel=falseColumnName,
    )
    skewed = detectSkewed(df, variables)
    outliers = detectOutliers(df, variables)
    implausible = detectImplausible(df)

    table1.to_excel(tablesDir / "table1_baseline_characteristics.xlsx", index=False)
    missingness.to_excel(tablesDir / "missingness_summary.xlsx", index=False)
    writeTableLatex(table1, tablesDir / "table1_baseline_characteristics.tex")
    writeSummary(
        outputPath=tablesDir / "descriptive_statistics_summary.txt",
        nPatients=len(df),
        variables=variables,
        target=target,
        outcome=outcome,
        missingness=missingness,
        skewed=skewed,
        outliers=outliers,
        implausible=implausible,
        plotCounts=plotCounts,
        decisionNote=decisionNote,
        dataSourceNote=dataSourceNote,
        completePatients=int((~df[variables].isna().any(axis=1)).sum()) if variables else len(df),
    )

    with pd.ExcelWriter(tablesDir / "descriptive_statistics_all_outputs.xlsx") as writer:
        table1.to_excel(writer, sheet_name="Table1", index=False)
        missingness.to_excel(writer, sheet_name="Missingness", index=False)

    return outputDir


def runDescriptiveAnalysis(args: argparse.Namespace) -> None:
    config = loadInfoConfig(args.info)
    keepMissingColumns = normalizeKeepMissingColumns(args.keepMissing)
    keepUnbalancedColumns = normalizeKeepUnbalancedColumns(args.keepUnbalanced)
    splitData, preSplitSummaryPath, savedTrainingPath, savedTestPath = loadSplitDataFromInfo(
        config,
        outputRoot=args.output,
        keepOutliers=bool(args.keepOutliers),
        keepImplausible=bool(args.keepImplausible),
        keepMissingColumns=keepMissingColumns,
        keepUnbalancedColumns=keepUnbalancedColumns,
    )

    outputPaths: List[Path] = []
    for splitName, splitPath, splitFrame in splitData:
        splitOutput = runDescriptiveAnalysisForDataset(
            splitName=splitName,
            splitPath=splitPath,
            df=splitFrame,
            config=config,
            outputRoot=args.output,
            preSplitSummaryPath=preSplitSummaryPath,
        )
        outputPaths.append(splitOutput)

    rationaleCsvPath, rationaleXlsxPath = exportDescriptiveTestRationaleByVariable(
        splitData=splitData,
        config=config,
        outputRoot=args.output,
    )

    outputLines = ["Output written to:"]
    outputLines.extend([f"- {path.resolve()}" for path in outputPaths])
    outputLines.append(f"- Cleaned training dataset: {savedTrainingPath.resolve()}")
    outputLines.append(f"- Cleaned test dataset: {savedTestPath.resolve()}")
    outputLines.append(f"- {rationaleCsvPath.resolve()}")
    outputLines.append(f"- {rationaleXlsxPath.resolve()}")
    print("\n".join(outputLines))


def main() -> None:
    args = parseArgs()
    runDescriptiveAnalysis(args)


if __name__ == "__main__":
    main()
