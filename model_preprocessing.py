#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import IterativeImputer

try:
    from preprocessing.missforest_r_wrapper import fit_miss_forest_r_transformer, transform_miss_forest_r
except ModuleNotFoundError:
    from missforest_r_wrapper import fit_miss_forest_r_transformer, transform_miss_forest_r

DEFAULT_TARGET = "true_sepsis"
DEFAULT_IMPUTATION_STRATEGY = "missforest_r"
FIXED_RANDOM_SEED = 42
SUPPORTED_IMPUTATION_STRATEGIES = ("missforest_r", "missforest", "missforest_gpu", "median_mode")
MISS_FOREST_MAX_ITER = 10
MISS_FOREST_TREE_COUNT = 200
MISS_FOREST_MIN_SAMPLES_LEAF = 2
MISS_FOREST_GPU_MAX_DEPTH = 8
GENERATED_TRAINING_DATA_PATH = Path("data/train/sepsis_train.parquet")
GENERATED_TEST_DATA_PATH = Path("data/test/sepsis_test.parquet")
LEGACY_GENERATED_TRAINING_DATA_PATH = Path("data/train/sepsis_train.xlsx")
LEGACY_GENERATED_TEST_DATA_PATH = Path("data/test/sepsis_test.xlsx")
RUNTIME_STATE_KEY = "runtimeState"
ID_COLUMNS = {"ProvID", "PasIVAID"}
ID_COLUMN_ORDER = ("ProvID", "PasIVAID")
UNKNOWN_CATEGORY = "__UNKNOWN__"
IMPUTED_TRAINING_FILE_STEM = "imputed_training_data"
IMPUTED_TEST_FILE_STEM = "imputed_test_data"
PREPROCESSED_TRAINING_FILE_STEM = "preprocessed_training_data"
PREPROCESSED_TEST_FILE_STEM = "preprocessed_test_data"
PREPROCESSED_PATHS_FILE_NAME = "prepared_dataset_paths.json"
INTEGER_TEXT_PATTERN = re.compile(r"^[+-]?\d+$")
SUPPORTED_TABULAR_SUFFIXES = {".csv", ".parquet", ".xlsx", ".xls"}
PANDAS_INTEGER_DTYPES = {"int64", "int32", "int16", "int8", "uint64", "uint32", "uint16", "uint8", "int"}
PANDAS_FLOAT_DTYPES = {"float64", "float32", "float16", "float"}
PANDAS_STRING_DTYPES = {"string", "str", "object"}
PANDAS_BOOLEAN_DTYPES = {"boolean", "bool"}


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess data for supported model pipelines.")
    parser.add_argument("--info", type=Path, default=Path("info.json"), help="Path to info.json.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("preprocessing") / "mlp",
        help="Directory for preprocessing outputs.",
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
    parser.add_argument(
        "--seed",
        type=int,
        default=FIXED_RANDOM_SEED,
        help=f"Random seed (fixed by project rules to {FIXED_RANDOM_SEED}).",
    )
    args = parser.parse_args()
    args.imputationStrategy = resolveImputationStrategyFromArgs(args.imputationStrategy, bool(args.missforestR))
    return args


def normalizeImputationStrategy(rawValue: Optional[str]) -> str:
    candidate = str(rawValue or DEFAULT_IMPUTATION_STRATEGY).strip().lower().replace("-", "_")
    if candidate not in SUPPORTED_IMPUTATION_STRATEGIES:
        supportedText = ", ".join(SUPPORTED_IMPUTATION_STRATEGIES)
        raise ValueError(f"Unsupported imputation strategy `{candidate}`. Choose from: {supportedText}.")
    return candidate


def resolveImputationStrategyFromArgs(rawValue: Optional[str], useMissforestR: bool) -> str:
    if bool(useMissforestR):
        return "missforest_r"
    return normalizeImputationStrategy(rawValue)


def resolveRandomSeed(randomSeed: Optional[int] = None) -> int:
    if randomSeed is None:
        return FIXED_RANDOM_SEED
    candidate = int(randomSeed)
    if candidate != FIXED_RANDOM_SEED:
        raise ValueError(
            f"Seed is fixed by AGENTS.md and must be {FIXED_RANDOM_SEED}. "
            f"Received: {candidate}."
        )
    return FIXED_RANDOM_SEED


def importXgboostModuleForGpuMissForest():
    try:
        import xgboost as xgb  # type: ignore
    except ImportError as error:
        raise ImportError(
            "xgboost is required for `missforest_gpu` imputation but is not installed. "
            "Install xgboost with CUDA support in the project environment."
        ) from error
    return xgb


def loadInfoConfig(infoPath: Path) -> Dict[str, object]:
    if not infoPath.exists() or infoPath.stat().st_size == 0:
        return {}
    with infoPath.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalizeConfiguredDtype(rawDtype: object) -> str:
    dtypeText = str(rawDtype).strip()
    if not dtypeText:
        raise ValueError("Configured dtype values must be non-empty strings.")

    normalized = dtypeText.lower()
    if normalized in PANDAS_INTEGER_DTYPES:
        return "Int64"
    if normalized in PANDAS_FLOAT_DTYPES:
        return "Float64"
    if normalized in PANDAS_STRING_DTYPES:
        return "string"
    if normalized in PANDAS_BOOLEAN_DTYPES:
        return "boolean"
    if normalized == "category":
        return "category"
    if normalized in {"datetime", "datetime64", "datetime64[ns]"}:
        return "datetime64[ns]"
    raise ValueError(f"Unsupported configured dtype `{dtypeText}`.")


def loadVariableTypeSchema(config: Dict[str, object]) -> Dict[str, str]:
    rawSchema = config.get("variable_types")
    if rawSchema is None:
        return {}

    if isinstance(rawSchema, dict):
        schemaPayload = rawSchema
    elif isinstance(rawSchema, str) and rawSchema.strip():
        schemaPath = Path(rawSchema.strip())
        if not schemaPath.exists():
            raise FileNotFoundError(f"`variable_types` from info.json does not exist: `{schemaPath}`.")
        with schemaPath.open("r", encoding="utf-8") as file:
            schemaPayload = json.load(file)
    else:
        raise ValueError("`variable_types` in info.json must be a path string or an object mapping columns to dtypes.")

    if not isinstance(schemaPayload, dict):
        raise ValueError("Variable type schema must be a JSON object mapping column names to pandas dtypes.")

    normalizedSchema: Dict[str, str] = {}
    for rawColumn, rawDtype in schemaPayload.items():
        column = str(rawColumn).strip()
        if not column:
            raise ValueError("Variable type schema contains an empty column name.")
        normalizedSchema[column] = normalizeConfiguredDtype(rawDtype)
    return normalizedSchema


def isNonMissingValue(value: object) -> bool:
    try:
        return not bool(pd.isna(value))
    except (TypeError, ValueError):
        return True


def coerceSeriesToConfiguredDtype(
    series: pd.Series,
    configuredDtype: str,
    columnName: str,
    datasetLabel: str,
) -> pd.Series:
    normalizedDtype = normalizeConfiguredDtype(configuredDtype)
    if normalizedDtype == "Int64":
        converted = pd.to_numeric(series, errors="coerce")
        invalidMask = series.map(isNonMissingValue) & converted.isna()
        if bool(invalidMask.any()):
            raise ValueError(
                f"`{columnName}` in {datasetLabel} contains values that cannot be converted to Int64."
            )
        nonMissing = converted.dropna()
        if not nonMissing.empty:
            nonIntegerMask = ~np.isclose(nonMissing.to_numpy(dtype=float), np.round(nonMissing.to_numpy(dtype=float)))
            if bool(nonIntegerMask.any()):
                raise ValueError(
                    f"`{columnName}` in {datasetLabel} contains non-integer values but schema requires Int64."
                )
        return converted.astype("Int64")

    if normalizedDtype == "Float64":
        converted = pd.to_numeric(series, errors="coerce")
        invalidMask = series.map(isNonMissingValue) & converted.isna()
        if bool(invalidMask.any()):
            raise ValueError(
                f"`{columnName}` in {datasetLabel} contains values that cannot be converted to Float64."
            )
        return converted.astype("Float64")

    if normalizedDtype == "string":
        return series.astype("string")
    if normalizedDtype == "category":
        return series.astype("category")
    if normalizedDtype == "boolean":
        return series.astype("boolean")
    if normalizedDtype == "datetime64[ns]":
        return pd.to_datetime(series, errors="raise")
    raise ValueError(f"Unsupported configured dtype `{configuredDtype}` for `{columnName}`.")


def applyVariableTypeSchema(
    dataFrame: pd.DataFrame,
    schema: Dict[str, str],
    datasetLabel: str,
) -> pd.DataFrame:
    typedFrame = dataFrame.convert_dtypes()
    for column, configuredDtype in schema.items():
        if column not in typedFrame.columns:
            continue
        typedFrame[column] = coerceSeriesToConfiguredDtype(
            typedFrame[column],
            configuredDtype,
            columnName=column,
            datasetLabel=datasetLabel,
        )
    return typedFrame


def getComparableDtypeName(series: pd.Series) -> str:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "Int64"
    if pd.api.types.is_float_dtype(series):
        return "Float64"
    if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        return "string"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime64[ns]"
    return str(series.dtype)


def alignUnconfiguredCommonColumnDtype(
    trainingSeries: pd.Series,
    testSeries: pd.Series,
    columnName: str,
) -> Tuple[pd.Series, pd.Series]:
    trainingDtype = getComparableDtypeName(trainingSeries)
    testDtype = getComparableDtypeName(testSeries)
    if trainingDtype == testDtype:
        if trainingDtype == "string":
            return trainingSeries.astype("string"), testSeries.astype("string")
        if trainingDtype == "boolean":
            return trainingSeries.astype("boolean"), testSeries.astype("boolean")
        return trainingSeries, testSeries

    numericDtypes = {"Int64", "Float64"}
    if trainingDtype in numericDtypes and testDtype in numericDtypes:
        return (
            pd.to_numeric(trainingSeries, errors="raise").astype("Float64"),
            pd.to_numeric(testSeries, errors="raise").astype("Float64"),
        )

    raise ValueError(
        "Training/test dtype mismatch for shared column "
        f"`{columnName}`: training={trainingDtype}, test={testDtype}. "
        "Add the intended dtype to info.json `variable_types` or correct the source data."
    )


def validateTrainingAndTestVariableTypes(
    trainingFrame: pd.DataFrame,
    testFrame: pd.DataFrame,
    config: Dict[str, object],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    schema = loadVariableTypeSchema(config)
    typedTraining = applyVariableTypeSchema(trainingFrame, schema, datasetLabel="training data")
    typedTest = applyVariableTypeSchema(testFrame, schema, datasetLabel="test data")

    commonColumns = [column for column in typedTraining.columns if column in typedTest.columns]
    for column in commonColumns:
        if column not in schema:
            typedTraining[column], typedTest[column] = alignUnconfiguredCommonColumnDtype(
                typedTraining[column],
                typedTest[column],
                columnName=column,
            )

        trainingDtype = getComparableDtypeName(typedTraining[column])
        testDtype = getComparableDtypeName(typedTest[column])
        if trainingDtype != testDtype:
            raise ValueError(
                "Training/test dtype mismatch after validation for shared column "
                f"`{column}`: training={trainingDtype}, test={testDtype}."
            )

        configuredDtype = schema.get(column)
        if configuredDtype is not None and trainingDtype != normalizeConfiguredDtype(configuredDtype):
            raise ValueError(
                f"`{column}` dtype is {trainingDtype}, but info.json `variable_types` requires "
                f"{normalizeConfiguredDtype(configuredDtype)}."
            )

    return typedTraining, typedTest


def resolveOptionalConfiguredPath(config: Dict[str, object], key: str) -> Optional[Path]:
    rawValue = config.get(key)
    if rawValue is None:
        return None
    if not isinstance(rawValue, str) or not rawValue.strip():
        raise ValueError(f"`{key}` in info.json must be a non-empty path string when provided.")

    resolvedPath = Path(rawValue.strip())
    if not resolvedPath.exists():
        raise FileNotFoundError(f"`{key}` from info.json does not exist: `{resolvedPath}`.")
    return resolvedPath


def resolveConfiguredTabularPath(config: Dict[str, object], key: str) -> Path:
    rawValue = config.get(key)
    if rawValue is None:
        raise ValueError(f"`{key}` must be defined in info.json.")
    if not isinstance(rawValue, str) or not rawValue.strip():
        raise ValueError(f"`{key}` in info.json must be a non-empty path string when provided.")

    configuredPath = Path(rawValue.strip())
    suffix = configuredPath.suffix.lower()
    if suffix not in SUPPORTED_TABULAR_SUFFIXES:
        raise ValueError(
            f"`{key}` points to unsupported file format `{suffix}`. "
            "Use `.parquet`, `.xlsx`, `.xls`, or `.csv`."
        )

    candidatePaths: List[Path] = []
    parquetCandidate = configuredPath.with_suffix(".parquet")
    candidatePaths.append(parquetCandidate)
    if configuredPath != parquetCandidate:
        candidatePaths.append(configuredPath)

    for candidatePath in candidatePaths:
        if candidatePath.exists():
            return candidatePath

    candidateText = ", ".join(f"`{candidatePath}`" for candidatePath in candidatePaths)
    raise FileNotFoundError(f"`{key}` from info.json does not exist. Checked: {candidateText}.")


def loadVariableAndTargetConfig(config: Dict[str, object], columns: List[str]) -> Tuple[List[str], str]:
    target = str(config.get("target", DEFAULT_TARGET)).strip() or DEFAULT_TARGET
    variablesRaw = config.get("variables", [])
    variables = [
        value
        for value in variablesRaw
        if isinstance(value, str) and value in columns and value != target and value not in ID_COLUMNS
    ]
    if not variables:
        variables = [column for column in columns if column not in ID_COLUMNS and column != target]
    return variables, target


def sanitizeFeatureColumns(
    featureColumns: List[str],
    targetColumn: Optional[str] = None,
) -> List[str]:
    blockedColumns = set(ID_COLUMNS)
    blockedColumns.add(DEFAULT_TARGET)
    if targetColumn is not None and str(targetColumn).strip():
        blockedColumns.add(str(targetColumn).strip())

    sanitizedColumns: List[str] = []
    seen = set()
    for column in featureColumns:
        columnName = str(column)
        if columnName in blockedColumns or columnName in seen:
            continue
        seen.add(columnName)
        sanitizedColumns.append(columnName)
    return sanitizedColumns


def resolveCategoricalColumnsForImputation(
    config: Dict[str, object],
    featureColumns: List[str],
    imputationStrategy: str,
) -> Optional[List[str]]:
    normalizedStrategy = normalizeImputationStrategy(imputationStrategy)
    if normalizedStrategy != "missforest_r":
        return None

    if "categorical" not in config:
        raise ValueError(
            "`categorical` must be defined in info.json when using --missforest-r / "
            "`--imputationStrategy missforest_r`."
        )

    categoricalRaw = config.get("categorical")
    if not isinstance(categoricalRaw, list):
        raise ValueError("`categorical` in info.json must be a list of column names.")

    featureSet = set(featureColumns)
    resolved: List[str] = []
    seen = set()
    for value in categoricalRaw:
        if not isinstance(value, str):
            raise ValueError("`categorical` in info.json must only contain string column names.")
        column = value.strip()
        if not column or column not in featureSet or column in seen:
            continue
        seen.add(column)
        resolved.append(column)

    return resolved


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


def resolveTrainingAndTestPaths(
    config: Dict[str, object],
    randomSeed: int = FIXED_RANDOM_SEED,
) -> Tuple[Path, Path, str]:
    _ = resolveRandomSeed(randomSeed)
    trainingPath = GENERATED_TRAINING_DATA_PATH if GENERATED_TRAINING_DATA_PATH.exists() else LEGACY_GENERATED_TRAINING_DATA_PATH
    testPath = GENERATED_TEST_DATA_PATH if GENERATED_TEST_DATA_PATH.exists() else LEGACY_GENERATED_TEST_DATA_PATH

    missingPaths: List[Path] = []
    if not trainingPath.exists():
        missingPaths.append(GENERATED_TRAINING_DATA_PATH)
        missingPaths.append(LEGACY_GENERATED_TRAINING_DATA_PATH)
    if not testPath.exists():
        missingPaths.append(GENERATED_TEST_DATA_PATH)
        missingPaths.append(LEGACY_GENERATED_TEST_DATA_PATH)

    if missingPaths:
        missingText = ", ".join([f"`{path}`" for path in missingPaths])
        raise FileNotFoundError(
            "Required descriptive split files are missing. "
            "Before preprocessing or model training, run the descriptive-statistics script to generate "
            f"`{GENERATED_TRAINING_DATA_PATH}` and `{GENERATED_TEST_DATA_PATH}` "
            "(for example: `python __main__.py descriptive`). "
            f"Missing: {missingText}."
        )

    sourceNote = (
        "Loaded cleaned training/test data from descriptive-statistics outputs at "
        f"`{trainingPath}` and `{testPath}`."
    )
    if trainingPath.suffix.lower() != ".parquet" or testPath.suffix.lower() != ".parquet":
        sourceNote += " Parquet outputs were not both available, so legacy xlsx fallback paths were used."
    if any(key in config for key in ("train_data", "test_data", "dataset")):
        sourceNote += " info.json dataset path keys are used only by the descriptive cleaning/split step."
    return trainingPath, testPath, sourceNote


def inferColumnType(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    numericShare = float(pd.to_numeric(series, errors="coerce").notna().mean())
    return "numeric" if numericShare >= 0.95 else "categorical"


def identifyFeatureTypes(dataFrame: pd.DataFrame, featureColumns: List[str]) -> Tuple[List[str], List[str]]:
    numericColumns: List[str] = []
    categoricalColumns: List[str] = []
    for column in featureColumns:
        columnType = inferColumnType(dataFrame[column])
        if columnType == "numeric":
            numericColumns.append(column)
        else:
            categoricalColumns.append(column)
    return numericColumns, categoricalColumns


def getMostFrequentCategory(series: pd.Series) -> str:
    nonMissing = canonicalizeCategoricalSeries(series).dropna()
    if nonMissing.empty:
        return "MISSING"
    return str(nonMissing.mode(dropna=True).iloc[0])


def isMissingScalar(value: object) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def formatCategoricalDecimal(decimalValue: Decimal) -> str:
    if not decimalValue.is_finite():
        return str(decimalValue)
    if decimalValue == 0:
        return "0"
    if decimalValue == decimalValue.to_integral_value():
        return str(int(decimalValue))
    formatted = format(decimalValue.normalize(), "f")
    return formatted.rstrip("0").rstrip(".")


def canonicalizeNumericTextCategory(textValue: str) -> str:
    if INTEGER_TEXT_PATTERN.match(textValue):
        signless = textValue[1:] if textValue.startswith(("+", "-")) else textValue
        if len(signless) > 1 and signless.startswith("0"):
            return textValue

    try:
        decimalValue = Decimal(textValue)
    except InvalidOperation:
        return textValue
    return formatCategoricalDecimal(decimalValue)


def canonicalizeCategoricalValue(value: object) -> object:
    if isMissingScalar(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, str):
        strippedValue = value.strip()
        if strippedValue == "":
            return strippedValue
        return canonicalizeNumericTextCategory(strippedValue)
    if isinstance(value, (int, float, np.integer, np.floating, Decimal)):
        try:
            return formatCategoricalDecimal(Decimal(str(value)))
        except InvalidOperation:
            return str(value)
    return str(value).strip()


def canonicalizeCategoricalSeries(series: pd.Series) -> pd.Series:
    return series.map(canonicalizeCategoricalValue).astype("string")


def normalizeCategoricalLevels(rawLevels: List[object]) -> List[str]:
    normalizedLevels: List[str] = []
    seen = set()
    for rawLevel in rawLevels:
        normalizedLevel = canonicalizeCategoricalValue(rawLevel)
        if isMissingScalar(normalizedLevel):
            continue
        levelText = str(normalizedLevel)
        if levelText in seen:
            continue
        seen.add(levelText)
        normalizedLevels.append(levelText)
    if UNKNOWN_CATEGORY not in seen:
        normalizedLevels.append(UNKNOWN_CATEGORY)
    return normalizedLevels


def getCategoricalLevels(parameters: Dict[str, object]) -> List[str]:
    rawLevels = list(parameters.get("levels", []))
    return normalizeCategoricalLevels(rawLevels)


def normalizeCategoricalSeriesToKnownLevels(
    series: pd.Series,
    levels: List[str],
    fillValue: Optional[str] = None,
) -> pd.Series:
    canonicalSeries = canonicalizeCategoricalSeries(series)
    levelSet = set(levels)
    normalizedSeries = canonicalSeries.where(
        canonicalSeries.isna() | canonicalSeries.isin(levelSet),
        UNKNOWN_CATEGORY,
    )
    if fillValue is not None:
        normalizedSeries = normalizedSeries.fillna(fillValue)
    return normalizedSeries.astype("string")


def fitBasePreprocessingParameters(
    trainingFrame: pd.DataFrame,
    featureColumns: List[str],
    imputationStrategy: str,
    categoricalColumns: Optional[List[str]] = None,
    scaleNumeric: bool = True,
) -> Dict[str, object]:
    featureColumns = sanitizeFeatureColumns(featureColumns)
    if categoricalColumns is None:
        numericColumns, categoricalColumnsResolved = identifyFeatureTypes(trainingFrame, featureColumns)
    else:
        categoricalSet = set(categoricalColumns)
        categoricalColumnsResolved = [column for column in featureColumns if column in categoricalSet]
        numericColumns = [column for column in featureColumns if column not in categoricalSet]

    numericParameters: Dict[str, Dict[str, float]] = {}
    for column in numericColumns:
        numericSeries = pd.to_numeric(trainingFrame[column], errors="coerce").astype(float)
        medianValue = float(numericSeries.median()) if numericSeries.notna().any() else 0.0
        filled = numericSeries.fillna(medianValue)
        meanValue = float(filled.mean()) if len(filled) > 0 else 0.0
        stdValue = float(filled.std(ddof=0)) if len(filled) > 0 else 1.0
        if not np.isfinite(stdValue) or stdValue <= 1e-8:
            stdValue = 1.0
        numericParameters[column] = {
            "imputation": medianValue,
            "mean": meanValue,
            "std": stdValue,
        }

    categoricalParameters: Dict[str, Dict[str, object]] = {}
    for column in categoricalColumnsResolved:
        canonicalSeries = canonicalizeCategoricalSeries(trainingFrame[column])
        fillValue = getMostFrequentCategory(canonicalSeries)
        filled = canonicalSeries.fillna(fillValue).astype(str)
        levelCounts = filled.value_counts(dropna=False)
        levels = normalizeCategoricalLevels(levelCounts.index.tolist())
        categoricalParameters[column] = {
            "imputation": fillValue,
            "levels": levels,
        }

    return {
        "imputationStrategy": imputationStrategy,
        "scaleNumeric": bool(scaleNumeric),
        "featureColumns": featureColumns,
        "numericColumns": numericColumns,
        "categoricalColumns": categoricalColumnsResolved,
        "numericParameters": numericParameters,
        "categoricalParameters": categoricalParameters,
    }


def createCategoricalCodeLookup(preprocessingParameters: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    codeLookup: Dict[str, Dict[str, object]] = {}
    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]

    for column, parameters in categoricalParameters.items():
        levels = getCategoricalLevels(parameters)
        levelToCode = {level: int(index) for index, level in enumerate(levels)}
        unknownCode = int(levelToCode.get(UNKNOWN_CATEGORY, len(levelToCode) - 1))
        codeLookup[column] = {
            "levelToCode": levelToCode,
            "unknownCode": unknownCode,
            "levels": levels,
        }

    return codeLookup


def encodeDataFrameForMissForest(
    dataFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    categoricalCodeLookup: Dict[str, Dict[str, object]],
    applyInitialImputation: bool,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    featureColumns: List[str] = preprocessingParameters["featureColumns"]  # type: ignore[assignment]
    numericColumns = set(preprocessingParameters["numericColumns"])
    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]

    encoded = np.zeros((len(dataFrame), len(featureColumns)), dtype=float)
    missingMaskByColumn: Dict[str, np.ndarray] = {}

    for featureIndex, column in enumerate(featureColumns):
        if column in numericColumns:
            numericSeries = pd.to_numeric(dataFrame[column], errors="coerce")
            missingMask = numericSeries.isna().to_numpy()
            values = numericSeries.to_numpy(dtype=float)
            if applyInitialImputation:
                fillValue = float(numericParameters[column]["imputation"])
                values = np.where(np.isnan(values), fillValue, values)
            encoded[:, featureIndex] = values
            missingMaskByColumn[column] = missingMask
            continue

        rawValues = canonicalizeCategoricalSeries(dataFrame[column])
        missingMask = rawValues.isna().to_numpy()

        lookup = categoricalCodeLookup[column]
        levelToCode: Dict[str, int] = lookup["levelToCode"]  # type: ignore[assignment]
        unknownCode = int(lookup["unknownCode"])

        mapped = rawValues.map(levelToCode)
        unseenMask = mapped.isna() & rawValues.notna()
        mapped = mapped.where(~unseenMask, float(unknownCode))

        if applyInitialImputation:
            fillValue = str(categoricalParameters[column]["imputation"])
            fillCode = int(levelToCode.get(fillValue, unknownCode))
            mapped = mapped.fillna(float(fillCode))

        encoded[:, featureIndex] = mapped.to_numpy(dtype=float)
        missingMaskByColumn[column] = missingMask

    return encoded, missingMaskByColumn


def restoreMissingCellsInEncodedMissForestMatrix(
    encodedMatrix: np.ndarray,
    preprocessingParameters: Dict[str, object],
    missingMaskByColumn: Dict[str, np.ndarray],
) -> np.ndarray:
    featureColumns: List[str] = preprocessingParameters["featureColumns"]  # type: ignore[assignment]
    restored = np.asarray(encodedMatrix, dtype=float).copy()
    if restored.ndim != 2:
        raise ValueError("Encoded MissForest matrix must be 2-dimensional.")

    for featureIndex, column in enumerate(featureColumns):
        missingMaskRaw = missingMaskByColumn.get(column)
        if missingMaskRaw is None:
            continue
        missingMask = np.asarray(missingMaskRaw, dtype=bool)
        if missingMask.shape[0] != restored.shape[0]:
            raise ValueError(
                f"Missing-mask length for `{column}` ({missingMask.shape[0]}) "
                f"does not match encoded rows ({restored.shape[0]})."
            )
        if np.any(missingMask):
            restored[missingMask, featureIndex] = np.nan

    return restored


def decodeMissForestMatrixToDataFrame(
    imputedMatrix: np.ndarray,
    referenceFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
) -> pd.DataFrame:
    featureColumns: List[str] = preprocessingParameters["featureColumns"]  # type: ignore[assignment]
    numericColumns = set(preprocessingParameters["numericColumns"])
    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]

    imputed = referenceFrame.copy()
    for featureIndex, column in enumerate(featureColumns):
        values = imputedMatrix[:, featureIndex]
        if column in numericColumns:
            fillValue = float(numericParameters[column]["imputation"])
            safeValues = np.where(np.isnan(values), fillValue, values)
            imputed[column] = safeValues.astype(float)
            continue

        levels = getCategoricalLevels(categoricalParameters[column])

        safeCodes = np.where(np.isnan(values), float(len(levels) - 1), values)
        rounded = np.rint(safeCodes).astype(int)
        clipped = np.clip(rounded, 0, len(levels) - 1)
        decoded = [levels[code] for code in clipped]
        imputed[column] = pd.Series(decoded, index=imputed.index, dtype="string").astype(str)

    return imputed


def fitMissForestRuntimeState(
    trainingFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    randomSeed: int,
    useGpu: bool,
) -> Dict[str, object]:
    resolvedSeed = resolveRandomSeed(randomSeed)
    categoricalCodeLookup = createCategoricalCodeLookup(preprocessingParameters)
    encodedTraining, missingMaskByColumn = encodeDataFrameForMissForest(
        dataFrame=trainingFrame,
        preprocessingParameters=preprocessingParameters,
        categoricalCodeLookup=categoricalCodeLookup,
        applyInitialImputation=True,
    )
    encodedTrainingForFit = restoreMissingCellsInEncodedMissForestMatrix(
        encodedMatrix=encodedTraining,
        preprocessingParameters=preprocessingParameters,
        missingMaskByColumn=missingMaskByColumn,
    )

    if useGpu:
        xgb = importXgboostModuleForGpuMissForest()
        estimator = xgb.XGBRFRegressor(
            n_estimators=MISS_FOREST_TREE_COUNT,
            max_depth=MISS_FOREST_GPU_MAX_DEPTH,
            objective="reg:squarederror",
            tree_method="hist",
            device="cuda",
            random_state=resolvedSeed,
            n_jobs=-1,
        )
        backendText = "IterativeImputer(XGBRFRegressor, device=cuda)"
    else:
        estimator = RandomForestRegressor(
            n_estimators=MISS_FOREST_TREE_COUNT,
            min_samples_leaf=MISS_FOREST_MIN_SAMPLES_LEAF,
            n_jobs=-1,
            random_state=resolvedSeed,
        )
        backendText = "IterativeImputer(RandomForestRegressor)"
    iterativeImputer = IterativeImputer(
        estimator=estimator,
        max_iter=MISS_FOREST_MAX_ITER,
        random_state=resolvedSeed,
        skip_complete=True,
        initial_strategy="median",
        sample_posterior=False,
    )
    iterativeImputer.fit(encodedTrainingForFit)

    return {
        "categoricalCodeLookup": categoricalCodeLookup,
        "iterativeImputer": iterativeImputer,
        "backend": backendText,
    }


def prepareDataFrameForMissForestR(
    dataFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
) -> pd.DataFrame:
    featureColumns: List[str] = preprocessingParameters["featureColumns"]  # type: ignore[assignment]
    numericColumns = set(preprocessingParameters["numericColumns"])
    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]

    prepared = dataFrame.loc[:, featureColumns].copy()
    for column in featureColumns:
        if column in numericColumns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
            continue

        levels = getCategoricalLevels(categoricalParameters[column])
        normalizedValues = normalizeCategoricalSeriesToKnownLevels(
            series=prepared[column],
            levels=levels,
            fillValue=None,
        )
        prepared[column] = pd.Categorical(normalizedValues, categories=levels)

    return prepared


def fitMissForestRRuntimeState(
    trainingFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    randomSeed: int,
) -> Dict[str, object]:
    resolvedSeed = resolveRandomSeed(randomSeed)
    preparedTraining = prepareDataFrameForMissForestR(trainingFrame, preprocessingParameters)
    categoricalColumns: List[str] = preprocessingParameters["categoricalColumns"]  # type: ignore[assignment]
    fittedTransformer = fit_miss_forest_r_transformer(
        xmis=preparedTraining,
        categorical=categoricalColumns,
        maxiter=MISS_FOREST_MAX_ITER,
        ntree=MISS_FOREST_TREE_COUNT,
        backend="ranger",
        random_seed=resolvedSeed,
    )

    return {
        "fittedTransformer": fittedTransformer,
        "backend": "R MissForest-style fitted transformer (ranger)",
        "OOBerror": None if fittedTransformer.OOBerror is None else dict(fittedTransformer.OOBerror),
        "removedColumns": [str(column) for column in fittedTransformer.removed_columns],
    }


def fitPreprocessingParameters(
    trainingFrame: pd.DataFrame,
    featureColumns: List[str],
    imputationStrategy: str = DEFAULT_IMPUTATION_STRATEGY,
    categoricalColumns: Optional[List[str]] = None,
    randomSeed: int = FIXED_RANDOM_SEED,
    scaleNumeric: bool = True,
) -> Dict[str, object]:
    normalizedStrategy = normalizeImputationStrategy(imputationStrategy)
    resolvedSeed = resolveRandomSeed(randomSeed)
    if normalizedStrategy == "missforest_r" and categoricalColumns is None:
        raise ValueError(
            "Explicit categorical columns are required for `missforest_r`. "
            "Resolve them from info.json `categorical` and pass them to fitPreprocessingParameters."
        )
    preprocessingParameters = fitBasePreprocessingParameters(
        trainingFrame=trainingFrame,
        featureColumns=featureColumns,
        imputationStrategy=normalizedStrategy,
        categoricalColumns=categoricalColumns,
        scaleNumeric=bool(scaleNumeric),
    )

    if normalizedStrategy in ("missforest", "missforest_gpu"):
        useGpu = normalizedStrategy == "missforest_gpu"
        runtimeState = fitMissForestRuntimeState(
            trainingFrame=trainingFrame,
            preprocessingParameters=preprocessingParameters,
            randomSeed=resolvedSeed,
            useGpu=useGpu,
        )
        preprocessingParameters[RUNTIME_STATE_KEY] = runtimeState
        preprocessingParameters["missForestConfig"] = {
            "maxIter": MISS_FOREST_MAX_ITER,
            "nEstimators": MISS_FOREST_TREE_COUNT,
            "minSamplesLeaf": MISS_FOREST_MIN_SAMPLES_LEAF,
            "maxDepth": MISS_FOREST_GPU_MAX_DEPTH if useGpu else None,
            "randomSeed": resolvedSeed,
            "useGpu": bool(useGpu),
            "backend": str(runtimeState.get("backend", "IterativeImputer(RandomForestRegressor)")),
        }

    if normalizedStrategy == "missforest_r":
        runtimeState = fitMissForestRRuntimeState(
            trainingFrame=trainingFrame,
            preprocessingParameters=preprocessingParameters,
            randomSeed=resolvedSeed,
        )
        preprocessingParameters[RUNTIME_STATE_KEY] = runtimeState
        preprocessingParameters["missForestConfig"] = {
            "maxIter": MISS_FOREST_MAX_ITER,
            "nEstimators": MISS_FOREST_TREE_COUNT,
            "minSamplesLeaf": None,
            "maxDepth": None,
            "randomSeed": resolvedSeed,
            "useGpu": False,
            "backend": str(runtimeState.get("backend", "R MissForest-style fitted transformer (ranger)")),
            "transformMode": "training_fitted",
        }

    return preprocessingParameters


def imputeDataFrameWithMedianMode(
    dataFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    allowImputation: bool,
    datasetRole: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    imputed = dataFrame.copy()
    summaryRows: List[Dict[str, object]] = []

    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    for column, parameters in numericParameters.items():
        numericSeries = pd.to_numeric(imputed[column], errors="coerce").astype(float)
        missingMask = numericSeries.isna()
        missingCount = int(missingMask.sum())
        if missingCount > 0 and not allowImputation:
            raise ValueError(
                f"{datasetRole} data has {missingCount} missing values in `{column}` but imputation is disabled."
            )
        fillValue = float(parameters["imputation"])
        numericSeries = numericSeries.fillna(fillValue)
        imputed[column] = numericSeries
        summaryRows.append(
            {
                "Variable": column,
                "Type": "numeric",
                "MissingCount": missingCount,
                "Imputation": fillValue,
            }
        )

    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]
    for column, parameters in categoricalParameters.items():
        levels = getCategoricalLevels(parameters)
        fillValue = str(canonicalizeCategoricalValue(parameters["imputation"]))
        categoricalSeries = canonicalizeCategoricalSeries(imputed[column])
        missingMask = categoricalSeries.isna()
        missingCount = int(missingMask.sum())
        if missingCount > 0 and not allowImputation:
            raise ValueError(
                f"{datasetRole} data has {missingCount} missing values in `{column}` but imputation is disabled."
            )
        categoricalSeries = normalizeCategoricalSeriesToKnownLevels(
            series=imputed[column],
            levels=levels,
            fillValue=fillValue,
        ).astype(str)
        imputed[column] = categoricalSeries
        summaryRows.append(
            {
                "Variable": column,
                "Type": "categorical",
                "MissingCount": missingCount,
                "Imputation": fillValue,
            }
        )

    summary = pd.DataFrame(summaryRows).sort_values(["Type", "Variable"]).reset_index(drop=True)
    return imputed, summary


def imputeDataFrameWithMissForest(
    dataFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    allowImputation: bool,
    datasetRole: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    runtimeState = preprocessingParameters.get(RUNTIME_STATE_KEY)
    if not isinstance(runtimeState, dict):
        raise ValueError("Missing runtime state for MissForest imputation.")

    categoricalCodeLookup = runtimeState.get("categoricalCodeLookup")
    iterativeImputer = runtimeState.get("iterativeImputer")
    if not isinstance(categoricalCodeLookup, dict) or iterativeImputer is None:
        raise ValueError("Incomplete runtime state for MissForest imputation.")

    encoded, missingMaskByColumn = encodeDataFrameForMissForest(
        dataFrame=dataFrame,
        preprocessingParameters=preprocessingParameters,
        categoricalCodeLookup=categoricalCodeLookup,
        applyInitialImputation=True,
    )
    encodedForTransform = restoreMissingCellsInEncodedMissForestMatrix(
        encodedMatrix=encoded,
        preprocessingParameters=preprocessingParameters,
        missingMaskByColumn=missingMaskByColumn,
    )

    missingCountByColumn = {
        column: int(mask.sum())
        for column, mask in missingMaskByColumn.items()
    }
    if any(count > 0 for count in missingCountByColumn.values()) and not allowImputation:
        blockedColumns = [name for name, count in missingCountByColumn.items() if count > 0]
        raise ValueError(
            f"{datasetRole} data has missing values in {len(blockedColumns)} column(s) but imputation is disabled: "
            f"{', '.join(blockedColumns)}"
        )

    if any(count > 0 for count in missingCountByColumn.values()):
        transformed = iterativeImputer.transform(encodedForTransform)
    else:
        transformed = encodedForTransform

    imputed = decodeMissForestMatrixToDataFrame(
        imputedMatrix=np.asarray(transformed, dtype=float),
        referenceFrame=dataFrame,
        preprocessingParameters=preprocessingParameters,
    )

    numericColumns = set(preprocessingParameters["numericColumns"])
    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]
    summaryRows: List[Dict[str, object]] = []

    for column in preprocessingParameters["featureColumns"]:  # type: ignore[index]
        missingCount = int(missingCountByColumn.get(column, 0))
        if column in numericColumns:
            initialFill = float(numericParameters[column]["imputation"])
            summaryRows.append(
                {
                    "Variable": column,
                    "Type": "numeric",
                    "MissingCount": missingCount,
                    "Imputation": f"missforest (initial={initialFill:.6f})",
                }
            )
            continue

        initialFill = str(categoricalParameters[column]["imputation"])
        summaryRows.append(
            {
                "Variable": column,
                "Type": "categorical",
                "MissingCount": missingCount,
                "Imputation": f"missforest (initial={initialFill})",
            }
        )

    summary = pd.DataFrame(summaryRows).sort_values(["Type", "Variable"]).reset_index(drop=True)
    return imputed, summary


def imputeDataFrameWithMissForestR(
    dataFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    allowImputation: bool,
    datasetRole: str,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    featureColumns: List[str] = preprocessingParameters["featureColumns"]  # type: ignore[assignment]
    numericColumns = set(preprocessingParameters["numericColumns"])
    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]

    missingCountByColumn: Dict[str, int] = {}
    for column in featureColumns:
        if column in numericColumns:
            missingCountByColumn[column] = int(pd.to_numeric(dataFrame[column], errors="coerce").isna().sum())
        else:
            missingCountByColumn[column] = int(dataFrame[column].astype("string").isna().sum())

    if any(count > 0 for count in missingCountByColumn.values()) and not allowImputation:
        blockedColumns = [name for name, count in missingCountByColumn.items() if count > 0]
        raise ValueError(
            f"{datasetRole} data has missing values in {len(blockedColumns)} column(s) but imputation is disabled: "
            f"{', '.join(blockedColumns)}"
        )

    runtimeState = preprocessingParameters.get(RUNTIME_STATE_KEY)
    if not isinstance(runtimeState, dict):
        raise ValueError("Missing runtime state for R MissForest fitted-transformer imputation.")

    fittedTransformer = runtimeState.get("fittedTransformer")
    if fittedTransformer is None:
        raise ValueError("Incomplete runtime state for R MissForest fitted-transformer imputation.")

    normalizedRole = str(datasetRole).strip().lower()
    if normalizedRole in {"training", "train"}:
        imputedRaw = fittedTransformer.ximp.copy()
    elif any(count > 0 for count in missingCountByColumn.values()):
        xmis = prepareDataFrameForMissForestR(dataFrame, preprocessingParameters)
        result = transform_miss_forest_r(
            xmis=xmis,
            fitted=fittedTransformer,
        )
        imputedRaw = result.ximp.copy()
    else:
        imputedRaw = prepareDataFrameForMissForestR(dataFrame, preprocessingParameters)

    imputed = dataFrame.copy()
    for column in featureColumns:
        if column in imputedRaw.columns:
            series = imputedRaw[column]
        elif column in numericColumns:
            fallback = float(numericParameters[column]["imputation"])
            series = pd.Series([fallback] * len(imputedRaw), index=imputedRaw.index)
        else:
            fallback = str(categoricalParameters[column]["imputation"])
            series = pd.Series([fallback] * len(imputedRaw), index=imputedRaw.index, dtype="string")

        if column in numericColumns:
            fillValue = float(numericParameters[column]["imputation"])
            imputed[column] = pd.to_numeric(series, errors="coerce").astype(float).fillna(fillValue)
        else:
            levels = getCategoricalLevels(categoricalParameters[column])
            fillValue = str(canonicalizeCategoricalValue(categoricalParameters[column]["imputation"]))
            imputed[column] = normalizeCategoricalSeriesToKnownLevels(
                series=series,
                levels=levels,
                fillValue=fillValue,
            ).astype(str)

    summaryRows: List[Dict[str, object]] = []
    for column in featureColumns:
        missingCount = int(missingCountByColumn.get(column, 0))
        if column in numericColumns:
            initialFill = float(numericParameters[column]["imputation"])
            summaryRows.append(
                {
                    "Variable": column,
                    "Type": "numeric",
                    "MissingCount": missingCount,
                    "Imputation": f"missforest_r (initial={initialFill:.6f})",
                }
            )
            continue
        initialFill = str(categoricalParameters[column]["imputation"])
        summaryRows.append(
            {
                "Variable": column,
                "Type": "categorical",
                "MissingCount": missingCount,
                "Imputation": f"missforest_r (initial={initialFill})",
            }
        )

    summary = pd.DataFrame(summaryRows).sort_values(["Type", "Variable"]).reset_index(drop=True)
    return imputed, summary


def imputeDataFrame(
    dataFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    allowImputation: bool,
    datasetRole: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    strategy = normalizeImputationStrategy(str(preprocessingParameters.get("imputationStrategy", DEFAULT_IMPUTATION_STRATEGY)))
    if strategy == "missforest_r":
        return imputeDataFrameWithMissForestR(
            dataFrame=dataFrame,
            preprocessingParameters=preprocessingParameters,
            allowImputation=allowImputation,
            datasetRole=datasetRole,
        )
    if strategy in ("missforest", "missforest_gpu"):
        return imputeDataFrameWithMissForest(
            dataFrame=dataFrame,
            preprocessingParameters=preprocessingParameters,
            allowImputation=allowImputation,
            datasetRole=datasetRole,
        )
    return imputeDataFrameWithMedianMode(
        dataFrame=dataFrame,
        preprocessingParameters=preprocessingParameters,
        allowImputation=allowImputation,
        datasetRole=datasetRole,
    )


def updateNumericScalingParameters(
    preprocessingParameters: Dict[str, object],
    imputedTrainingFrame: pd.DataFrame,
) -> None:
    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    for column, parameters in numericParameters.items():
        numericSeries = pd.to_numeric(imputedTrainingFrame[column], errors="coerce").astype(float)
        if numericSeries.notna().any():
            meanValue = float(numericSeries.mean())
            stdValue = float(numericSeries.std(ddof=0))
        else:
            meanValue = 0.0
            stdValue = 1.0
        if not np.isfinite(stdValue) or stdValue <= 1e-8:
            stdValue = 1.0
        parameters["mean"] = meanValue
        parameters["std"] = stdValue


def sanitizeFeatureComponent(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")
    return cleaned or "value"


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


def transformImputedData(
    imputedFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
) -> Tuple[np.ndarray, List[str]]:
    featureBlocks: List[np.ndarray] = []
    featureNames: List[str] = []
    scaleNumeric = bool(preprocessingParameters.get("scaleNumeric", True))

    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    for column, parameters in numericParameters.items():
        numericSeries = pd.to_numeric(imputedFrame[column], errors="coerce").astype(float)
        if scaleNumeric:
            meanValue = float(parameters["mean"])
            stdValue = float(parameters["std"])
            numericArray = ((numericSeries - meanValue) / stdValue).to_numpy(dtype=float).reshape(-1, 1)
        else:
            numericArray = numericSeries.to_numpy(dtype=float).reshape(-1, 1)
        featureBlocks.append(numericArray)
        featureNames.append(column)

    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]
    for column, parameters in categoricalParameters.items():
        levels = getCategoricalLevels(parameters)
        levelToIndex = {level: idx for idx, level in enumerate(levels)}

        rawValues = canonicalizeCategoricalSeries(imputedFrame[column]).astype(str).to_numpy()
        block = np.zeros((len(rawValues), len(levels)), dtype=float)
        for rowIndex, value in enumerate(rawValues):
            chosen = value if value in levelToIndex else UNKNOWN_CATEGORY
            block[rowIndex, levelToIndex[chosen]] = 1.0

        featureBlocks.append(block)
        featureNames.extend([f"{column}__{sanitizeFeatureComponent(level)}" for level in levels])

    if not featureBlocks:
        return np.empty((len(imputedFrame), 0), dtype=float), featureNames
    return np.hstack(featureBlocks), featureNames


def getSerializablePreprocessingParameters(preprocessingParameters: Dict[str, object]) -> Dict[str, object]:
    serializable = {
        "imputationStrategy": str(preprocessingParameters["imputationStrategy"]),
        "scaleNumeric": bool(preprocessingParameters.get("scaleNumeric", True)),
        "featureColumns": list(preprocessingParameters["featureColumns"]),
        "numericColumns": list(preprocessingParameters["numericColumns"]),
        "categoricalColumns": list(preprocessingParameters["categoricalColumns"]),
        "numericParameters": preprocessingParameters["numericParameters"],
        "categoricalParameters": preprocessingParameters["categoricalParameters"],
    }
    if "missForestConfig" in preprocessingParameters:
        serializable["missForestConfig"] = preprocessingParameters["missForestConfig"]
    return serializable


def exportPreprocessingParameters(preprocessingParameters: Dict[str, object], outputDir: Path) -> None:
    outputDir.mkdir(parents=True, exist_ok=True)

    jsonReady = getSerializablePreprocessingParameters(preprocessingParameters)
    (outputDir / "preprocessing_parameters.json").write_text(
        json.dumps(jsonReady, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    lines: List[str] = [
        "Preprocessing Parameters",
        "========================",
        "",
        f"Imputation strategy: {jsonReady['imputationStrategy']}",
        f"Scale numeric variables: {bool(jsonReady.get('scaleNumeric', True))}",
        f"Numeric variables: {len(jsonReady['numericColumns'])}",
        f"Categorical variables: {len(jsonReady['categoricalColumns'])}",
        "",
    ]

    if "missForestConfig" in jsonReady:
        missForestConfig = jsonReady["missForestConfig"]
        lines.append("MissForest details:")
        lines.append(
            f"- backend={missForestConfig['backend']}, "
            f"nEstimators={missForestConfig['nEstimators']}, "
            f"maxIter={missForestConfig['maxIter']}, "
            f"minSamplesLeaf={missForestConfig['minSamplesLeaf']}, "
            f"randomSeed={missForestConfig['randomSeed']}"
        )
        lines.append("")

    lines.append("Numeric details:")
    for column in jsonReady["numericColumns"]:
        parameters = jsonReady["numericParameters"][column]
        lines.append(
            f"- {column}: imputation={parameters['imputation']:.6f}, "
            f"mean={parameters['mean']:.6f}, std={parameters['std']:.6f}"
        )
    lines.append("")
    lines.append("Categorical details:")
    for column in jsonReady["categoricalColumns"]:
        parameters = jsonReady["categoricalParameters"][column]
        levels = ", ".join(str(value) for value in parameters["levels"])
        lines.append(f"- {column}: imputation={parameters['imputation']}, levels=[{levels}]")

    (outputDir / "preprocessing_parameters.txt").write_text("\n".join(lines), encoding="utf-8")


def createImputationDiagnosticPlots(
    originalTrainingFrame: pd.DataFrame,
    imputedTrainingFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    outputDir: Path,
) -> int:
    plotsDir = outputDir / "imputation_plots"
    plotsDir.mkdir(parents=True, exist_ok=True)
    plotCount = 0

    numericParameters: Dict[str, Dict[str, float]] = preprocessingParameters["numericParameters"]  # type: ignore[assignment]
    for column in numericParameters:
        original = pd.to_numeric(originalTrainingFrame[column], errors="coerce")
        missingMask = original.isna()
        if int(missingMask.sum()) == 0:
            continue

        observed = original.dropna()
        imputedValues = pd.to_numeric(imputedTrainingFrame[column], errors="coerce")[missingMask]
        if observed.empty:
            continue

        observedArray = observed.to_numpy(dtype=float)
        imputedArray = pd.to_numeric(imputedValues, errors="coerce").dropna().to_numpy(dtype=float)
        observedCount = int(observedArray.size)
        imputedCount = int(imputedArray.size)
        combinedArray = observedArray if imputedArray.size == 0 else np.concatenate([observedArray, imputedArray])
        minValue = float(np.min(combinedArray))
        maxValue = float(np.max(combinedArray))
        if not np.isfinite(minValue) or not np.isfinite(maxValue):
            continue
        if minValue == maxValue:
            delta = max(0.5, abs(minValue) * 0.05)
            binEdges = np.linspace(minValue - delta, maxValue + delta, 8)
        else:
            binEdges = np.linspace(minValue, maxValue, 21)

        fig, axis = plt.subplots(figsize=(7, 4))
        observedWeights = np.full(observedCount, 1.0 / float(observedCount), dtype=float)
        axis.hist(
            observedArray,
            bins=binEdges,
            weights=observedWeights,
            density=False,
            histtype="step",
            linewidth=2.4,
            color="#1f77b4",
            label=f"Observed Patients (n={observedCount})",
        )
        if imputedCount > 0:
            imputedWeights = np.full(imputedCount, 1.0 / float(imputedCount), dtype=float)
            axis.hist(
                imputedArray,
                bins=binEdges,
                weights=imputedWeights,
                density=False,
                histtype="step",
                linewidth=2.4,
                color="#ff7f0e",
                label=f"Imputed Patients (n={imputedCount})",
            )
        else:
            axis.plot([], [], color="#ff7f0e", linewidth=2.4, label="Imputed Patients (n=0)")
        axis.set_title(f"Imputation Diagnostic: {column}")
        axis.set_ylabel("Normalized Frequency")
        axis.grid(axis="y", alpha=0.3)
        axis.legend(loc="best")
        fig.tight_layout()
        saveFigureWithPdf(fig, plotsDir / f"{sanitizeFeatureComponent(column)}.svg", format="svg")
        plt.close(fig)
        plotCount += 1

    categoricalParameters: Dict[str, Dict[str, object]] = preprocessingParameters["categoricalParameters"]  # type: ignore[assignment]
    for column in categoricalParameters:
        original = canonicalizeCategoricalSeries(originalTrainingFrame[column])
        missingMask = original.isna()
        if int(missingMask.sum()) == 0:
            continue

        observedSeries = original.dropna().astype(str)
        imputedSeries = canonicalizeCategoricalSeries(imputedTrainingFrame[column])[missingMask].dropna().astype(str)
        observedCount = int(len(observedSeries))
        imputedCount = int(len(imputedSeries))
        observedFreq = observedSeries.value_counts(normalize=True)
        imputedFreq = imputedSeries.value_counts(normalize=True)
        allLevels = sorted(set(observedFreq.index.tolist()) | set(imputedFreq.index.tolist()))
        if not allLevels:
            continue

        observedValues = [float(observedFreq.get(level, 0.0)) for level in allLevels]
        imputedValues = [float(imputedFreq.get(level, 0.0)) for level in allLevels]

        xPositions = np.arange(len(allLevels))
        width = 0.4

        fig, axis = plt.subplots(figsize=(max(7, 0.8 * len(allLevels)), 4))
        axis.bar(xPositions - width / 2.0, observedValues, width=width, label=f"Observed Patients (n={observedCount})")
        axis.bar(xPositions + width / 2.0, imputedValues, width=width, label=f"Imputed Patients (n={imputedCount})")
        axis.set_xticks(xPositions)
        axis.set_xticklabels(allLevels, rotation=45, ha="right")
        axis.set_title(f"Imputation Diagnostic: {column}")
        axis.set_ylabel("Proportion")
        axis.grid(axis="y", alpha=0.3)
        axis.legend(loc="best")
        fig.tight_layout()
        saveFigureWithPdf(fig, plotsDir / f"{sanitizeFeatureComponent(column)}.svg", format="svg")
        plt.close(fig)
        plotCount += 1

    return plotCount


def buildMissForestImputationChangeLog(
    originalFrame: pd.DataFrame,
    imputedFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    datasetRole: str,
) -> pd.DataFrame:
    columns = ["DatasetRole", "RowIndex", "SourceIndex", "Variable", "Type", "BeforeValue", "AfterValue"]
    strategy = normalizeImputationStrategy(str(preprocessingParameters.get("imputationStrategy", DEFAULT_IMPUTATION_STRATEGY)))
    if strategy not in ("missforest_r", "missforest", "missforest_gpu"):
        return pd.DataFrame(columns=columns)

    featureColumns: List[str] = preprocessingParameters["featureColumns"]  # type: ignore[assignment]
    numericColumns = set(preprocessingParameters["numericColumns"])
    changeRows: List[Dict[str, object]] = []

    for column in featureColumns:
        if column not in originalFrame.columns or column not in imputedFrame.columns:
            continue

        if column in numericColumns:
            originalSeries = pd.to_numeric(originalFrame[column], errors="coerce")
            imputedSeries = pd.to_numeric(imputedFrame[column], errors="coerce")
            columnType = "numeric"
        else:
            originalSeries = canonicalizeCategoricalSeries(originalFrame[column])
            imputedSeries = canonicalizeCategoricalSeries(imputedFrame[column])
            columnType = "categorical"

        missingMask = originalSeries.isna().to_numpy(dtype=bool)
        missingIndices = np.where(missingMask)[0]
        for rowIndex in missingIndices.tolist():
            sourceIndex = originalFrame.index[int(rowIndex)]
            afterValueRaw = imputedSeries.iloc[int(rowIndex)]
            if columnType == "numeric":
                afterValue = float(afterValueRaw) if pd.notna(afterValueRaw) else np.nan
            else:
                afterValue = str(afterValueRaw) if pd.notna(afterValueRaw) else ""
            changeRows.append(
                {
                    "DatasetRole": str(datasetRole),
                    "RowIndex": int(rowIndex) + 1,
                    "SourceIndex": str(sourceIndex),
                    "Variable": str(column),
                    "Type": columnType,
                    "BeforeValue": "<missing>",
                    "AfterValue": afterValue,
                }
            )

    changeLog = pd.DataFrame(changeRows, columns=columns)
    if changeLog.empty:
        return changeLog
    return changeLog.sort_values(["Variable", "RowIndex"], ascending=[True, True]).reset_index(drop=True)


def exportMissForestImputationChangeLog(changeLog: pd.DataFrame, outputDir: Path, datasetRole: str) -> None:
    outputDir.mkdir(parents=True, exist_ok=True)
    safeRole = sanitizeFeatureComponent(str(datasetRole).strip().lower())
    fileStem = f"missforest_imputation_change_log_{safeRole}"
    changeLog.to_csv(outputDir / f"{fileStem}.csv", index=False)
    changeLog.to_excel(outputDir / f"{fileStem}.xlsx", index=False)


def resolveRoleOutputDirectory(outputDir: Path, datasetRole: str) -> Path:
    role = str(datasetRole).strip().lower()
    if role in {"train", "training"}:
        targetLeaf = "train"
    elif role == "test":
        targetLeaf = "test"
    else:
        return outputDir

    if outputDir.name.strip().lower() == targetLeaf:
        return outputDir
    return outputDir / targetLeaf


def fitAndTransformTrainingData(
    trainingFrame: pd.DataFrame,
    featureColumns: List[str],
    outputDir: Optional[Path] = None,
    imputationStrategy: str = DEFAULT_IMPUTATION_STRATEGY,
    categoricalColumns: Optional[List[str]] = None,
    randomSeed: int = FIXED_RANDOM_SEED,
    scaleNumeric: bool = True,
) -> Tuple[np.ndarray, List[str], Dict[str, object], pd.DataFrame, pd.DataFrame]:
    resolvedSeed = resolveRandomSeed(randomSeed)
    featureColumns = sanitizeFeatureColumns(featureColumns)
    preprocessingParameters = fitPreprocessingParameters(
        trainingFrame=trainingFrame,
        featureColumns=featureColumns,
        imputationStrategy=imputationStrategy,
        categoricalColumns=categoricalColumns,
        randomSeed=resolvedSeed,
        scaleNumeric=bool(scaleNumeric),
    )
    imputedTrainingFrame, imputationSummary = imputeDataFrame(
        dataFrame=trainingFrame,
        preprocessingParameters=preprocessingParameters,
        allowImputation=True,
        datasetRole="training",
    )
    updateNumericScalingParameters(preprocessingParameters, imputedTrainingFrame)

    transformedMatrix, transformedFeatureNames = transformImputedData(
        imputedFrame=imputedTrainingFrame,
        preprocessingParameters=preprocessingParameters,
    )

    if outputDir is not None:
        roleOutputDir = resolveRoleOutputDirectory(Path(outputDir), datasetRole="train")
        roleOutputDir.mkdir(parents=True, exist_ok=True)
        exportPreprocessingParameters(preprocessingParameters, roleOutputDir)
        imputationSummary.to_csv(roleOutputDir / "imputation_summary.csv", index=False)
        imputationSummary.to_excel(roleOutputDir / "imputation_summary.xlsx", index=False)
        createImputationDiagnosticPlots(
            originalTrainingFrame=trainingFrame,
            imputedTrainingFrame=imputedTrainingFrame,
            preprocessingParameters=preprocessingParameters,
            outputDir=roleOutputDir,
        )
        strategy = normalizeImputationStrategy(str(preprocessingParameters.get("imputationStrategy", DEFAULT_IMPUTATION_STRATEGY)))
        trainingMissForestChangeLog = pd.DataFrame()
        if strategy in ("missforest_r", "missforest", "missforest_gpu"):
            trainingMissForestChangeLog = buildMissForestImputationChangeLog(
                originalFrame=trainingFrame,
                imputedFrame=imputedTrainingFrame,
                preprocessingParameters=preprocessingParameters,
                datasetRole="training",
            )
            exportMissForestImputationChangeLog(
                changeLog=trainingMissForestChangeLog,
                outputDir=roleOutputDir,
                datasetRole="training",
            )
        featureSummary = pd.DataFrame(
            {
                "transformedFeatureName": transformedFeatureNames,
            }
        )
        with pd.ExcelWriter(roleOutputDir / "preprocessing_outputs.xlsx") as writer:
            imputationSummary.to_excel(writer, sheet_name="imputation_summary", index=False)
            featureSummary.to_excel(writer, sheet_name="transformed_features", index=False)
            if strategy in ("missforest_r", "missforest", "missforest_gpu"):
                trainingMissForestChangeLog.to_excel(writer, sheet_name="missforest_change_log", index=False)

    return transformedMatrix, transformedFeatureNames, preprocessingParameters, imputedTrainingFrame, imputationSummary


def transformDataWithParameters(
    dataFrame: pd.DataFrame,
    preprocessingParameters: Dict[str, object],
    allowImputation: bool,
    datasetRole: str,
    outputDir: Optional[Path] = None,
) -> Tuple[np.ndarray, List[str], pd.DataFrame, pd.DataFrame]:
    imputedFrame, imputationSummary = imputeDataFrame(
        dataFrame=dataFrame,
        preprocessingParameters=preprocessingParameters,
        allowImputation=allowImputation,
        datasetRole=datasetRole,
    )
    transformedMatrix, transformedFeatureNames = transformImputedData(
        imputedFrame=imputedFrame,
        preprocessingParameters=preprocessingParameters,
    )

    if outputDir is not None:
        roleOutputDir = resolveRoleOutputDirectory(Path(outputDir), datasetRole=datasetRole)
        roleOutputDir.mkdir(parents=True, exist_ok=True)
        imputationSummary.to_csv(roleOutputDir / f"imputation_summary_{datasetRole}.csv", index=False)
        imputationSummary.to_excel(roleOutputDir / f"imputation_summary_{datasetRole}.xlsx", index=False)
        createImputationDiagnosticPlots(
            originalTrainingFrame=dataFrame,
            imputedTrainingFrame=imputedFrame,
            preprocessingParameters=preprocessingParameters,
            outputDir=roleOutputDir,
        )
        strategy = normalizeImputationStrategy(str(preprocessingParameters.get("imputationStrategy", DEFAULT_IMPUTATION_STRATEGY)))
        if strategy in ("missforest_r", "missforest", "missforest_gpu"):
            missForestChangeLog = buildMissForestImputationChangeLog(
                originalFrame=dataFrame,
                imputedFrame=imputedFrame,
                preprocessingParameters=preprocessingParameters,
                datasetRole=datasetRole,
            )
            exportMissForestImputationChangeLog(
                changeLog=missForestChangeLog,
                outputDir=roleOutputDir,
                datasetRole=datasetRole,
            )

    return transformedMatrix, transformedFeatureNames, imputedFrame, imputationSummary


def sanitizeModelType(modelType: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(modelType).strip()).strip("_")
    if not cleaned:
        raise ValueError("`modelType` must not be empty.")
    return cleaned


def resolveModelPreprocessingDirectories(
    modelType: str,
    preprocessingRoot: Path = Path("preprocessing"),
) -> Tuple[Path, Path, Path]:
    resolvedModelType = sanitizeModelType(modelType)
    baseDir = Path(preprocessingRoot) / resolvedModelType
    trainDir = baseDir / "train"
    testDir = baseDir / "test"
    return baseDir, trainDir, testDir


def resolveDatasetRoleFileStem(datasetRole: str, imputedVersion: bool) -> str:
    role = str(datasetRole).strip().lower()
    if role not in {"train", "test"}:
        raise ValueError(f"Unsupported dataset role `{datasetRole}`. Use `train` or `test`.")
    if imputedVersion:
        return IMPUTED_TRAINING_FILE_STEM if role == "train" else IMPUTED_TEST_FILE_STEM
    return PREPROCESSED_TRAINING_FILE_STEM if role == "train" else PREPROCESSED_TEST_FILE_STEM


def findExistingTabularPath(directory: Path, fileStem: str) -> Path:
    parquetPath = directory / f"{fileStem}.parquet"
    csvPath = directory / f"{fileStem}.csv"
    xlsxPath = directory / f"{fileStem}.xlsx"
    if parquetPath.exists():
        return parquetPath
    if csvPath.exists():
        return csvPath
    if xlsxPath.exists():
        return xlsxPath
    raise FileNotFoundError(f"Missing preprocessed dataset file `{parquetPath}` (or `.csv`/`.xlsx`).")


def readTabularData(filePath: Path) -> pd.DataFrame:
    suffix = filePath.suffix.lower()
    if suffix == ".parquet":
        try:
            return pd.read_parquet(filePath)
        except ImportError as error:
            raise ImportError(
                "Parquet input requires a pandas parquet engine such as pyarrow or fastparquet "
                f"to read `{filePath}`."
            ) from error
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Could not read parquet file `{filePath}`. Recreate it with pandas/pyarrow or use the xlsx/csv "
                "source file until a valid parquet file is available."
            ) from error
    if suffix == ".csv":
        return pd.read_csv(filePath)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(filePath)
    raise ValueError(f"Unsupported file format `{suffix}` for `{filePath}`.")


def readConfiguredTabularData(filePath: Path, config: Dict[str, object], datasetLabel: str) -> pd.DataFrame:
    dataFrame = readTabularData(filePath)
    return applyVariableTypeSchema(
        dataFrame=dataFrame,
        schema=loadVariableTypeSchema(config),
        datasetLabel=datasetLabel,
    )


def loadValidatedTrainingAndTestData(
    trainingPath: Path,
    testPath: Path,
    config: Dict[str, object],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    trainingFrame = readTabularData(trainingPath)
    testFrame = readTabularData(testPath)
    return validateTrainingAndTestVariableTypes(trainingFrame, testFrame, config)


def buildFilteredReferenceFrame(dataFrame: pd.DataFrame, targetColumn: str) -> Tuple[pd.DataFrame, np.ndarray]:
    parsedTarget = parseTargetSeries(dataFrame[targetColumn], targetColumn)
    validMask = parsedTarget.isin([0.0, 1.0])
    filteredFrame = dataFrame.loc[validMask].reset_index(drop=True)
    filteredTarget = parsedTarget.loc[validMask].astype(int).to_numpy(dtype=int)
    return filteredFrame, filteredTarget


def buildPatientRecordIndex(dataFrame: pd.DataFrame) -> np.ndarray:
    for candidate in ID_COLUMN_ORDER:
        if candidate in dataFrame.columns:
            return dataFrame[candidate].to_numpy()
    return np.arange(1, len(dataFrame) + 1)


def composeImputedDataset(
    filteredReferenceFrame: pd.DataFrame,
    featureColumns: List[str],
    targetColumn: str,
    imputedFeatureFrame: pd.DataFrame,
    filteredTarget: np.ndarray,
) -> pd.DataFrame:
    missingColumns = [column for column in featureColumns if column not in imputedFeatureFrame.columns]
    if missingColumns:
        raise ValueError(f"Missing imputed feature columns: {', '.join(missingColumns)}")

    imputedDataset = pd.DataFrame(index=filteredReferenceFrame.index)
    for candidate in ID_COLUMN_ORDER:
        if candidate in filteredReferenceFrame.columns:
            imputedDataset[candidate] = filteredReferenceFrame[candidate].to_numpy()
    for column in featureColumns:
        imputedDataset[column] = imputedFeatureFrame[column].to_numpy()
    imputedDataset[targetColumn] = filteredTarget.astype(int)
    return imputedDataset.reset_index(drop=True)


def composePreprocessedDataset(
    filteredReferenceFrame: pd.DataFrame,
    targetColumn: str,
    filteredTarget: np.ndarray,
    transformedMatrix: np.ndarray,
    transformedFeatureNames: List[str],
) -> pd.DataFrame:
    preprocessedFrame = pd.DataFrame(transformedMatrix, columns=transformedFeatureNames)
    insertPosition = 0
    for candidate in ID_COLUMN_ORDER:
        if candidate in filteredReferenceFrame.columns:
            preprocessedFrame.insert(insertPosition, candidate, filteredReferenceFrame[candidate].to_numpy())
            insertPosition += 1
    preprocessedFrame.insert(insertPosition, targetColumn, filteredTarget.astype(int))
    return preprocessedFrame


def saveDatasetAsCsvAndXlsx(dataFrame: pd.DataFrame, directory: Path, fileStem: str) -> Tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    parquetPath = directory / f"{fileStem}.parquet"
    csvPath = directory / f"{fileStem}.csv"
    xlsxPath = directory / f"{fileStem}.xlsx"
    dataFrame.to_parquet(parquetPath, index=False)
    dataFrame.to_csv(csvPath, index=False)
    dataFrame.to_excel(xlsxPath, index=False)
    return csvPath, xlsxPath


def savePreparedDatasetsForModel(
    modelType: str,
    trainingReferenceFrame: pd.DataFrame,
    testReferenceFrame: pd.DataFrame,
    featureColumns: List[str],
    targetColumn: str,
    imputedTrainingFeatures: pd.DataFrame,
    imputedTestFeatures: pd.DataFrame,
    transformedTrainingMatrix: np.ndarray,
    transformedTestMatrix: np.ndarray,
    transformedFeatureNames: List[str],
    preprocessingRoot: Path = Path("preprocessing"),
) -> Dict[str, Path]:
    featureColumns = sanitizeFeatureColumns(featureColumns, targetColumn=targetColumn)
    if transformedTestMatrix.shape[1] != len(transformedFeatureNames):
        raise ValueError("Mismatch between transformed test matrix columns and transformed feature names.")

    filteredTrainingFrame, filteredTrainingTarget = buildFilteredReferenceFrame(trainingReferenceFrame, targetColumn)
    filteredTestFrame, filteredTestTarget = buildFilteredReferenceFrame(testReferenceFrame, targetColumn)

    if len(filteredTrainingFrame) != transformedTrainingMatrix.shape[0]:
        raise ValueError("Training rows in transformed matrix do not match filtered training dataset rows.")
    if len(filteredTestFrame) != transformedTestMatrix.shape[0]:
        raise ValueError("Test rows in transformed matrix do not match filtered test dataset rows.")
    if len(imputedTrainingFeatures) != len(filteredTrainingFrame):
        raise ValueError("Imputed training feature frame has unexpected number of rows.")
    if len(imputedTestFeatures) != len(filteredTestFrame):
        raise ValueError("Imputed test feature frame has unexpected number of rows.")

    baseDir, trainDir, testDir = resolveModelPreprocessingDirectories(modelType, preprocessingRoot=preprocessingRoot)

    imputedTrainingDataset = composeImputedDataset(
        filteredReferenceFrame=filteredTrainingFrame,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
        imputedFeatureFrame=imputedTrainingFeatures,
        filteredTarget=filteredTrainingTarget,
    )
    imputedTestDataset = composeImputedDataset(
        filteredReferenceFrame=filteredTestFrame,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
        imputedFeatureFrame=imputedTestFeatures,
        filteredTarget=filteredTestTarget,
    )
    preprocessedTrainingDataset = composePreprocessedDataset(
        filteredReferenceFrame=filteredTrainingFrame,
        targetColumn=targetColumn,
        filteredTarget=filteredTrainingTarget,
        transformedMatrix=transformedTrainingMatrix,
        transformedFeatureNames=transformedFeatureNames,
    )
    preprocessedTestDataset = composePreprocessedDataset(
        filteredReferenceFrame=filteredTestFrame,
        targetColumn=targetColumn,
        filteredTarget=filteredTestTarget,
        transformedMatrix=transformedTestMatrix,
        transformedFeatureNames=transformedFeatureNames,
    )

    imputedTrainingCsv, imputedTrainingXlsx = saveDatasetAsCsvAndXlsx(
        dataFrame=imputedTrainingDataset,
        directory=trainDir,
        fileStem=IMPUTED_TRAINING_FILE_STEM,
    )
    imputedTestCsv, imputedTestXlsx = saveDatasetAsCsvAndXlsx(
        dataFrame=imputedTestDataset,
        directory=testDir,
        fileStem=IMPUTED_TEST_FILE_STEM,
    )
    preprocessedTrainingCsv, preprocessedTrainingXlsx = saveDatasetAsCsvAndXlsx(
        dataFrame=preprocessedTrainingDataset,
        directory=trainDir,
        fileStem=PREPROCESSED_TRAINING_FILE_STEM,
    )
    preprocessedTestCsv, preprocessedTestXlsx = saveDatasetAsCsvAndXlsx(
        dataFrame=preprocessedTestDataset,
        directory=testDir,
        fileStem=PREPROCESSED_TEST_FILE_STEM,
    )

    pathsPayload = {
        "modelType": sanitizeModelType(modelType),
        "train": {
            "imputedParquet": str(trainDir / f"{IMPUTED_TRAINING_FILE_STEM}.parquet"),
            "imputedCsv": str(imputedTrainingCsv),
            "imputedXlsx": str(imputedTrainingXlsx),
            "preprocessedParquet": str(trainDir / f"{PREPROCESSED_TRAINING_FILE_STEM}.parquet"),
            "preprocessedCsv": str(preprocessedTrainingCsv),
            "preprocessedXlsx": str(preprocessedTrainingXlsx),
            "rows": int(len(preprocessedTrainingDataset)),
        },
        "test": {
            "imputedParquet": str(testDir / f"{IMPUTED_TEST_FILE_STEM}.parquet"),
            "imputedCsv": str(imputedTestCsv),
            "imputedXlsx": str(imputedTestXlsx),
            "preprocessedParquet": str(testDir / f"{PREPROCESSED_TEST_FILE_STEM}.parquet"),
            "preprocessedCsv": str(preprocessedTestCsv),
            "preprocessedXlsx": str(preprocessedTestXlsx),
            "rows": int(len(preprocessedTestDataset)),
        },
        "targetColumn": str(targetColumn),
        "transformedFeatureCount": int(len(transformedFeatureNames)),
    }
    (baseDir / PREPROCESSED_PATHS_FILE_NAME).write_text(
        json.dumps(pathsPayload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    return {
        "baseDir": baseDir,
        "trainDir": trainDir,
        "testDir": testDir,
        "imputedTrainingCsv": imputedTrainingCsv,
        "imputedTestCsv": imputedTestCsv,
        "preprocessedTrainingCsv": preprocessedTrainingCsv,
        "preprocessedTestCsv": preprocessedTestCsv,
    }


def loadPreprocessedDatasetForModel(
    modelType: str,
    datasetRole: str,
    targetColumn: str,
    preprocessingRoot: Path = Path("preprocessing"),
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray, Path]:
    _, trainDir, testDir = resolveModelPreprocessingDirectories(modelType, preprocessingRoot=preprocessingRoot)
    selectedDir = trainDir if str(datasetRole).strip().lower() == "train" else testDir
    fileStem = resolveDatasetRoleFileStem(datasetRole, imputedVersion=False)
    datasetPath = findExistingTabularPath(selectedDir, fileStem)
    dataset = readTabularData(datasetPath)

    if targetColumn not in dataset.columns:
        raise ValueError(f"Could not find target column `{targetColumn}` in `{datasetPath}`.")

    parsedTarget = parseTargetSeries(dataset[targetColumn], targetColumn)
    validMask = parsedTarget.isin([0.0, 1.0])
    filteredDataset = dataset.loc[validMask].reset_index(drop=True)
    labels = parsedTarget.loc[validMask].astype(int).to_numpy(dtype=int)

    featureColumns = [
        column
        for column in filteredDataset.columns
        if column not in ID_COLUMNS and column != targetColumn
    ]
    if not featureColumns:
        raise ValueError(f"No transformed feature columns found in `{datasetPath}`.")

    transformedMatrix = filteredDataset[featureColumns].to_numpy(dtype=float)
    patientRecordIds = buildPatientRecordIndex(filteredDataset)
    return transformedMatrix, featureColumns, labels, patientRecordIds, datasetPath


def loadImputedDatasetForModel(
    modelType: str,
    datasetRole: str,
    targetColumn: str,
    preprocessingRoot: Path = Path("preprocessing"),
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Path]:
    _, trainDir, testDir = resolveModelPreprocessingDirectories(modelType, preprocessingRoot=preprocessingRoot)
    selectedDir = trainDir if str(datasetRole).strip().lower() == "train" else testDir
    fileStem = resolveDatasetRoleFileStem(datasetRole, imputedVersion=True)
    datasetPath = findExistingTabularPath(selectedDir, fileStem)
    dataset = readTabularData(datasetPath)

    if targetColumn not in dataset.columns:
        raise ValueError(f"Could not find target column `{targetColumn}` in `{datasetPath}`.")

    parsedTarget = parseTargetSeries(dataset[targetColumn], targetColumn)
    validMask = parsedTarget.isin([0.0, 1.0])
    filteredDataset = dataset.loc[validMask].reset_index(drop=True)
    labels = parsedTarget.loc[validMask].astype(int).to_numpy(dtype=int)

    featureColumns = [
        column
        for column in filteredDataset.columns
        if column not in ID_COLUMNS and column != targetColumn
    ]
    if not featureColumns:
        raise ValueError(f"No imputed feature columns found in `{datasetPath}`.")

    featureFrame = filteredDataset[featureColumns].copy()
    patientRecordIds = buildPatientRecordIndex(filteredDataset)
    return featureFrame, labels, patientRecordIds, datasetPath


def runStandalonePreprocessing(args: argparse.Namespace) -> None:
    resolvedSeed = resolveRandomSeed(args.seed)
    config = loadInfoConfig(args.info)
    imputationStrategy = resolveImputationStrategyFromArgs(args.imputationStrategy, bool(getattr(args, "missforestR", False)))
    trainingPath, testPath, sourceNote = resolveTrainingAndTestPaths(config, randomSeed=resolvedSeed)
    trainingDataFrame, testDataFrame = loadValidatedTrainingAndTestData(trainingPath, testPath, config)

    featureColumns, targetColumn = loadVariableAndTargetConfig(config, trainingDataFrame.columns.tolist())
    categoricalColumns = resolveCategoricalColumnsForImputation(
        config=config,
        featureColumns=featureColumns,
        imputationStrategy=imputationStrategy,
    )
    if targetColumn not in trainingDataFrame.columns:
        raise ValueError(f"Could not identify target column `{targetColumn}` in training dataset.")
    if targetColumn not in testDataFrame.columns:
        raise ValueError(f"Could not identify target column `{targetColumn}` in test dataset.")

    trainingTargetSeries = parseTargetSeries(trainingDataFrame[targetColumn], targetColumn)
    trainingValidMask = trainingTargetSeries.isin([0.0, 1.0])
    filteredTraining = trainingDataFrame.loc[trainingValidMask].reset_index(drop=True)

    testTargetSeries = parseTargetSeries(testDataFrame[targetColumn], targetColumn)
    testValidMask = testTargetSeries.isin([0.0, 1.0])
    filteredTest = testDataFrame.loc[testValidMask].reset_index(drop=True)

    transformedTraining, transformedFeatureNames, preprocessingParameters, imputedTrainingFrame, imputationSummary = fitAndTransformTrainingData(
        trainingFrame=filteredTraining[featureColumns],
        featureColumns=featureColumns,
        outputDir=args.output,
        imputationStrategy=imputationStrategy,
        categoricalColumns=categoricalColumns,
        randomSeed=resolvedSeed,
    )
    transformedTest, _, imputedTestFrame, testImputationSummary = transformDataWithParameters(
        dataFrame=filteredTest[featureColumns],
        preprocessingParameters=preprocessingParameters,
        allowImputation=True,
        datasetRole="test",
        outputDir=args.output,
    )
    modelType = sanitizeModelType(args.output.name)
    savedPaths = savePreparedDatasetsForModel(
        modelType=modelType,
        trainingReferenceFrame=filteredTraining,
        testReferenceFrame=filteredTest,
        featureColumns=featureColumns,
        targetColumn=targetColumn,
        imputedTrainingFeatures=imputedTrainingFrame,
        imputedTestFeatures=imputedTestFrame,
        transformedTrainingMatrix=transformedTraining,
        transformedTestMatrix=transformedTest,
        transformedFeatureNames=transformedFeatureNames,
        preprocessingRoot=args.output.parent,
    )

    reportLines = [
        "Standalone Preprocessing Report",
        "==============================",
        "",
        f"Training dataset: {trainingPath}",
        f"Test dataset: {testPath}",
        f"Data source note: {sourceNote}",
        f"Training rows used: {len(filteredTraining)}",
        f"Test rows used: {len(filteredTest)}",
        f"Seed: {resolvedSeed}",
        f"Imputation strategy: {imputationStrategy}",
        f"Feature columns selected: {len(featureColumns)}",
        f"Transformed feature columns: {len(transformedFeatureNames)}",
        f"Training matrix shape: {transformedTraining.shape}",
        f"Test matrix shape: {transformedTest.shape}",
        f"Preprocessed training dataset: {savedPaths['preprocessedTrainingCsv']}",
        f"Preprocessed test dataset: {savedPaths['preprocessedTestCsv']}",
        f"Imputed training dataset: {savedPaths['imputedTrainingCsv']}",
        f"Imputed test dataset: {savedPaths['imputedTestCsv']}",
        f"Columns with missing values in training data: {int((imputationSummary['MissingCount'] > 0).sum())}",
        f"Columns with missing values in test data: {int((testImputationSummary['MissingCount'] > 0).sum())}",
    ]
    (args.output / "standalone_preprocessing_report.txt").write_text("\n".join(reportLines), encoding="utf-8")

    print(f"Preprocessing outputs written to: {args.output.resolve()}")


def main() -> None:
    args = parseArgs()
    runStandalonePreprocessing(args)


if __name__ == "__main__":
    main()
