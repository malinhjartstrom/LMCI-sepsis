#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from statsmodels.nonparametric.smoothers_lowess import lowess


def resolveShapArray(shapValuesRaw: object, rowCount: int, featureCount: int) -> np.ndarray:
    if isinstance(shapValuesRaw, list):
        if not shapValuesRaw:
            raise ValueError("SHAP returned an empty list of values.")
        shapArray = np.asarray(shapValuesRaw[-1], dtype=float)
    else:
        shapArray = np.asarray(shapValuesRaw, dtype=float)

    if shapArray.ndim == 3 and shapArray.shape[-1] == 1:
        shapArray = shapArray[:, :, 0]
    if shapArray.shape != (rowCount, featureCount):
        raise ValueError(
            "Unexpected SHAP value shape. "
            f"Received {tuple(shapArray.shape)}, expected {(rowCount, featureCount)}."
        )
    return shapArray


def resolveExpectedValue(expectedValueRaw: object) -> float:
    if isinstance(expectedValueRaw, (list, tuple, np.ndarray)):
        asArray = np.asarray(expectedValueRaw, dtype=float).reshape(-1)
        if asArray.size == 0:
            return 0.0
        return float(asArray[-1])
    return float(expectedValueRaw)


def chooseStratifiedBackgroundIndices(
    labels: np.ndarray,
    sampleCount: int,
    randomSeed: int,
) -> np.ndarray:
    labelArray = np.asarray(labels).reshape(-1)
    if labelArray.size == 0:
        raise ValueError("Cannot sample SHAP background rows from an empty label array.")

    sampleCount = min(max(1, int(sampleCount)), int(labelArray.size))
    if sampleCount == int(labelArray.size):
        return np.arange(labelArray.size, dtype=int)

    rng = np.random.default_rng(randomSeed)
    uniqueLabels, classCounts = np.unique(labelArray, return_counts=True)
    if uniqueLabels.size < 2:
        return np.sort(rng.choice(np.arange(labelArray.size), size=sampleCount, replace=False))

    desiredCounts = classCounts.astype(float) * float(sampleCount) / float(labelArray.size)
    selectedCounts = np.floor(desiredCounts).astype(int)
    if sampleCount >= uniqueLabels.size:
        selectedCounts = np.where(classCounts > 0, np.maximum(selectedCounts, 1), selectedCounts)
    selectedCounts = np.minimum(selectedCounts, classCounts)

    while int(selectedCounts.sum()) > sampleCount:
        removable = np.where(selectedCounts > 0)[0]
        removeIndex = int(removable[np.argmin(desiredCounts[removable] - selectedCounts[removable])])
        selectedCounts[removeIndex] -= 1

    while int(selectedCounts.sum()) < sampleCount:
        capacity = classCounts - selectedCounts
        available = np.where(capacity > 0)[0]
        if available.size == 0:
            break
        addIndex = int(available[np.argmax(desiredCounts[available] - selectedCounts[available])])
        selectedCounts[addIndex] += 1

    sampledIndices: List[np.ndarray] = []
    for classLabel, classSampleCount in zip(uniqueLabels, selectedCounts):
        if int(classSampleCount) <= 0:
            continue
        classIndices = np.where(labelArray == classLabel)[0]
        sampledIndices.append(rng.choice(classIndices, size=int(classSampleCount), replace=False))

    if not sampledIndices:
        return np.sort(rng.choice(np.arange(labelArray.size), size=sampleCount, replace=False))
    return np.sort(np.concatenate(sampledIndices).astype(int))


def computeShapExplanation(
    model: object,
    transformedFeatures: np.ndarray,
    transformedFeatureNames: List[str],
    backgroundSize: int,
    kernelSamples: int,
    randomSeed: int,
    backgroundFeatures: Optional[np.ndarray] = None,
    backgroundLabels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, shap.Explanation]:
    if transformedFeatures.shape[0] == 0:
        raise ValueError("No rows available for SHAP analysis.")
    if transformedFeatures.shape[1] == 0:
        raise ValueError("No transformed features available for SHAP analysis.")
    if int(kernelSamples) < 1:
        raise ValueError("`kernelSamples` must be at least 1.")

    backgroundFeatureArray = (
        np.asarray(backgroundFeatures, dtype=float)
        if backgroundFeatures is not None
        else np.asarray(transformedFeatures, dtype=float)
    )
    if backgroundFeatureArray.ndim != 2:
        raise ValueError("SHAP background features must be a 2D feature matrix.")
    if backgroundFeatureArray.shape[0] == 0:
        raise ValueError("No rows available for SHAP background data.")
    if backgroundFeatureArray.shape[1] != transformedFeatures.shape[1]:
        raise ValueError(
            "SHAP background feature count does not match explained feature count. "
            f"Background has {backgroundFeatureArray.shape[1]}, explained data has {transformedFeatures.shape[1]}."
        )

    backgroundCount = min(max(1, int(backgroundSize)), backgroundFeatureArray.shape[0])
    if backgroundLabels is None:
        rng = np.random.default_rng(randomSeed)
        backgroundIndices = rng.choice(
            np.arange(backgroundFeatureArray.shape[0]),
            size=backgroundCount,
            replace=False,
        )
    else:
        backgroundLabelArray = np.asarray(backgroundLabels).reshape(-1)
        if backgroundLabelArray.shape[0] != backgroundFeatureArray.shape[0]:
            raise ValueError(
                "SHAP background label count does not match background feature rows. "
                f"Labels: {backgroundLabelArray.shape[0]}, rows: {backgroundFeatureArray.shape[0]}."
            )
        backgroundIndices = chooseStratifiedBackgroundIndices(
            labels=backgroundLabelArray,
            sampleCount=backgroundCount,
            randomSeed=randomSeed,
        )
    backgroundData = backgroundFeatureArray[backgroundIndices]

    modelFamily = str(getattr(model, "modelFamily", "")).strip().lower()
    if modelFamily == "xgboost" and hasattr(model, "rawModel"):
        rawModel = getattr(model, "rawModel")
        try:
            explainer = shap.TreeExplainer(
                rawModel,
                data=backgroundData,
                model_output="probability",
                feature_perturbation="interventional",
            )
            shapValuesRaw = explainer.shap_values(transformedFeatures)
            shapValues = resolveShapArray(shapValuesRaw, transformedFeatures.shape[0], transformedFeatures.shape[1])
            expectedValue = resolveExpectedValue(explainer.expected_value)
            shapExplanation = shap.Explanation(
                values=shapValues,
                base_values=np.full(transformedFeatures.shape[0], expectedValue, dtype=float),
                data=transformedFeatures,
                feature_names=transformedFeatureNames,
            )
            return shapValues, shapExplanation
        except Exception:
            pass

    np.random.seed(randomSeed)
    explainer = shap.KernelExplainer(model.predictProba, backgroundData)
    shapValuesRaw = explainer.shap_values(transformedFeatures, nsamples=int(kernelSamples))
    shapValues = resolveShapArray(shapValuesRaw, transformedFeatures.shape[0], transformedFeatures.shape[1])
    expectedValue = resolveExpectedValue(explainer.expected_value)

    shapExplanation = shap.Explanation(
        values=shapValues,
        base_values=np.full(transformedFeatures.shape[0], expectedValue, dtype=float),
        data=transformedFeatures,
        feature_names=transformedFeatureNames,
    )
    return shapValues, shapExplanation


def aggregateShapByVariable(
    shapValues: np.ndarray,
    transformedFeatureNames: List[str],
) -> Tuple[np.ndarray, List[str], Dict[str, List[int]]]:
    variableToIndices: Dict[str, List[int]] = {}
    for index, transformedName in enumerate(transformedFeatureNames):
        variableName = str(transformedName).split("__", 1)[0]
        variableToIndices.setdefault(variableName, []).append(index)

    variableNames = list(variableToIndices.keys())
    aggregatedColumns = [shapValues[:, variableToIndices[name]].sum(axis=1) for name in variableNames]
    aggregatedValues = np.column_stack(aggregatedColumns) if aggregatedColumns else np.empty((len(shapValues), 0))
    return aggregatedValues, variableNames, variableToIndices


def encodeGroupedFeatureSeries(rawSeries: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    numericSeries = pd.to_numeric(rawSeries, errors="coerce")
    if float(numericSeries.notna().mean()) >= 0.95:
        return numericSeries.to_numpy(dtype=float), rawSeries.to_numpy(dtype=object)

    categoricalSeries = rawSeries.astype("string").fillna("MISSING")
    categories = pd.Categorical(categoricalSeries)
    return categories.codes.astype(float), categoricalSeries.to_numpy(dtype=object)


def deriveGroupedDisplayValuesFromOneHot(
    transformedFeatures: np.ndarray,
    transformedFeatureNames: List[str],
    featureIndices: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    groupedEncodedValues = transformedFeatures[:, featureIndices]
    selectedCategoryIndices = np.argmax(groupedEncodedValues, axis=1).astype(float)
    categoryLabels = [
        str(transformedFeatureNames[index]).split("__", 1)[1]
        if "__" in str(transformedFeatureNames[index])
        else str(transformedFeatureNames[index])
        for index in featureIndices
    ]
    displayValues = np.asarray(
        [
            categoryLabels[int(categoryIndex)]
            if 0 <= int(categoryIndex) < len(categoryLabels)
            else "UNKNOWN"
            for categoryIndex in selectedCategoryIndices
        ],
        dtype=object,
    )
    return selectedCategoryIndices, displayValues


def buildGroupedFeatureData(
    rawFeatureFrame: pd.DataFrame,
    transformedFeatures: np.ndarray,
    transformedFeatureNames: List[str],
    variableNames: List[str],
    variableToIndices: Dict[str, List[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    groupedDataColumns: List[np.ndarray] = []
    groupedDisplayColumns: List[np.ndarray] = []

    for variableName in variableNames:
        featureIndices = variableToIndices[variableName]
        if variableName in rawFeatureFrame.columns:
            dataColumn, displayColumn = encodeGroupedFeatureSeries(rawFeatureFrame[variableName])
        elif len(featureIndices) == 1:
            dataColumn = transformedFeatures[:, featureIndices[0]].astype(float)
            displayColumn = dataColumn.astype(object)
        else:
            dataColumn, displayColumn = deriveGroupedDisplayValuesFromOneHot(
                transformedFeatures=transformedFeatures,
                transformedFeatureNames=transformedFeatureNames,
                featureIndices=featureIndices,
            )
        groupedDataColumns.append(dataColumn)
        groupedDisplayColumns.append(displayColumn)

    groupedData = (
        np.column_stack(groupedDataColumns)
        if groupedDataColumns
        else np.empty((transformedFeatures.shape[0], 0))
    )
    groupedDisplayData = (
        np.column_stack(groupedDisplayColumns)
        if groupedDisplayColumns
        else np.empty((transformedFeatures.shape[0], 0), dtype=object)
    )
    return groupedData, groupedDisplayData


def resolveGroupedBaseValues(baseValuesRaw: object, rowCount: int) -> np.ndarray:
    baseValues = np.asarray(baseValuesRaw, dtype=float)
    if baseValues.ndim == 0:
        return np.full(rowCount, float(baseValues), dtype=float)

    flattenedBaseValues = baseValues.reshape(-1)
    if flattenedBaseValues.size == 1:
        return np.full(rowCount, float(flattenedBaseValues[0]), dtype=float)
    if flattenedBaseValues.size != rowCount:
        raise ValueError(
            "Cannot build grouped SHAP explanation because base value count does not match rows. "
            f"Received {flattenedBaseValues.size}, expected {rowCount}."
        )
    return flattenedBaseValues.astype(float)


def buildGroupedShapExplanation(
    shapExplanation: shap.Explanation,
    rawFeatureFrame: pd.DataFrame,
    transformedFeatures: np.ndarray,
    transformedFeatureNames: List[str],
    aggregatedShapValues: np.ndarray,
    variableNames: List[str],
    variableToIndices: Dict[str, List[int]],
) -> shap.Explanation:
    groupedData, groupedDisplayData = buildGroupedFeatureData(
        rawFeatureFrame=rawFeatureFrame,
        transformedFeatures=transformedFeatures,
        transformedFeatureNames=transformedFeatureNames,
        variableNames=variableNames,
        variableToIndices=variableToIndices,
    )
    baseValues = resolveGroupedBaseValues(shapExplanation.base_values, aggregatedShapValues.shape[0])
    return shap.Explanation(
        values=aggregatedShapValues,
        base_values=baseValues,
        data=groupedData,
        display_data=groupedDisplayData,
        feature_names=variableNames,
    )


def buildImportanceFrame(names: List[str], values: np.ndarray, nameColumn: str) -> pd.DataFrame:
    if values.size == 0:
        return pd.DataFrame(columns=[nameColumn, "mean_abs_shap"])
    meanAbs = np.mean(np.abs(values), axis=0)
    importanceFrame = pd.DataFrame({nameColumn: names, "mean_abs_shap": meanAbs})
    return importanceFrame.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def sanitizeShapFileComponent(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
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


def saveBeeswarmPlot(shapExplanation: shap.Explanation, outputPath: Path, maxDisplay: int) -> None:
    displayCount = min(max(1, int(maxDisplay)), len(shapExplanation.feature_names))
    ####
    print(shapExplanation.data)
    
    # Dopamine
    if " Dopamine" in shapExplanation.feature_names:
      print("Dopamine")
      
      j = shapExplanation.feature_names.index("Dopamine")
      data = np.asarray(shapExplanation.data)
      feature_values = pd.Series(data[:, j], name="Dopamine")
              
      print("\n Feature values:")
      print(feature_values)
  
      print("\nOriginal feature dtype:")
      print(feature_values.dtype)
  
      print("\nMissing values:")
      print(pd.isna(feature_values).sum(), "missing out of", len(feature_values))
  
      print("\nUnique values:")
      print(pd.Series(feature_values).value_counts(dropna=False).head(3))
    
    # Noradrenaline
    if " Noradrenaline" in shapExplanation.feature_names:
      print("Noradrenaline")
      
      j = shapExplanation.feature_names.index("Noradrenaline")
      data = np.asarray(shapExplanation.data)
      feature_values = pd.Series(data[:, j], name="Noradrenaline")
              
      print("\n Feature values:")
      print(feature_values)
  
      print("\nOriginal feature dtype:")
      print(feature_values.dtype)
  
      print("\nMissing values:")
      print(pd.isna(feature_values).sum(), "missing out of", len(feature_values))
  
      print("\nUnique values:")
      print(pd.Series(feature_values).value_counts(dropna=False).head(3))
    
    ####
    shap.plots.beeswarm(shapExplanation, max_display=displayCount, show=False)
    fig = plt.gcf()
    mainAxis = fig.axes[0] if fig.axes else plt.gca()
    mainAxis.set_xlabel("SHAP value")
    fig.set_size_inches(12, max(6.0, 0.28 * displayCount))
    fig.tight_layout()
    saveFigureWithPdf(fig, outputPath, format="svg", bbox_inches="tight")
    plt.close(fig)


def addLoessCurveToDependenceAxis(
    axis: plt.Axes,
    shapExplanation: shap.Explanation,
    variableName: str,
    frac: float = 0.6,
) -> bool:
    variableExplanation = shapExplanation[:, variableName]
    if variableExplanation.data is None:
        return False

    try:
        xValues = np.asarray(variableExplanation.data, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return False
    shapValues = np.asarray(variableExplanation.values, dtype=float).reshape(-1)
    if xValues.shape[0] != shapValues.shape[0]:
        return False

    validMask = np.isfinite(xValues) & np.isfinite(shapValues)
    xValid = xValues[validMask]
    shapValid = shapValues[validMask]
    if len(xValid) < 3 or len(np.unique(xValid)) < 3:
        return False

    loessCurve = lowess(
        endog=shapValid,
        exog=xValid,
        frac=float(frac),
        return_sorted=True,
    )
    if loessCurve.size == 0:
        return False

    axis.plot(
        loessCurve[:, 0],
        loessCurve[:, 1],
        color="#000000",
        linewidth=2.2,
        label="LOESS",
        zorder=5,
    )
    axis.legend(loc="best")
    return True


def saveInteractionScatterPlots(
    shapExplanation: shap.Explanation,
    topVariables: List[str],
    outputDir: Path,
    topVariableLimit: int = 5,
) -> List[Path]:
    rawFeatureNames = shapExplanation.feature_names
    if rawFeatureNames is None:
        return []
    if isinstance(rawFeatureNames, str):
        featureNames = [rawFeatureNames]
    else:
        featureNames = [str(name) for name in rawFeatureNames]
    featureNameSet = set(featureNames)

    selectedVariables: List[str] = []
    for variableName in topVariables:
        normalizedName = str(variableName)
        if normalizedName in featureNameSet and normalizedName not in selectedVariables:
            selectedVariables.append(normalizedName)
        if len(selectedVariables) >= max(1, int(topVariableLimit)):
            break

    if len(selectedVariables) < 2:
        return []

    outputDir = Path(outputDir)
    outputDir.mkdir(parents=True, exist_ok=True)
    outputPaths: List[Path] = []

    for variableRank, variableName in enumerate(selectedVariables, start=1):
        for colorRank, colorVariableName in enumerate(selectedVariables, start=1):
            if variableName == colorVariableName:
                continue

            fig, axis = plt.subplots(figsize=(8.0, 5.5))
            shap.plots.scatter(
                shapExplanation[:, variableName],
                color=shapExplanation[:, colorVariableName],
                ax=axis,
                show=False,
                title=f"{variableName} colored by {colorVariableName}",
            )
            addLoessCurveToDependenceAxis(axis, shapExplanation, variableName)
            fig.tight_layout()

            fileName = (
                f"interaction_scatter_{variableRank:02d}_{sanitizeShapFileComponent(variableName)}"
                f"_colored_by_{colorRank:02d}_{sanitizeShapFileComponent(colorVariableName)}.svg"
            )
            outputPath = outputDir / fileName
            saveFigureWithPdf(fig, outputPath, format="svg", bbox_inches="tight")
            plt.close(fig)
            outputPaths.append(outputPath)

    return outputPaths
