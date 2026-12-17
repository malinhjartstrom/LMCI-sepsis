#!/usr/bin/env python3
"""Python wrapper around the *actual* R missForest package.

This module does not reimplement missForest in Python. Instead, it writes the
input data to temporary files, generates a small R script, and calls R's
``missForest::missForest()`` through ``Rscript``. That preserves the R package's
native handling of factor predictors and uses the selected R backend
(``backend='ranger'`` or ``backend='randomForest'``) rather than approximating
categorical variables with one-hot encoding in scikit-learn.

Requirements
------------
- R / Rscript installed and available on PATH (or pass ``rscript=...``)
- The R package ``missForest`` installed in that R environment

Notes
-----
- R ``missForest`` expects each column to be numeric or factor. This wrapper
  converts pandas object/string/category/bool columns to factors automatically.
  Integer-coded categories should be listed explicitly in ``categorical=...``.
- Columns that are entirely missing are dropped *before* the R call, matching
  the effective behavior of R missForest, which removes such columns internally.
  The dropped names are returned in ``removed_columns``.
- Factor columns are serialized to internal tokens for the R round-trip and then
  decoded back to the original Python values on return.

Examples
--------
>>> import pandas as pd
>>> from missforest_r_wrapper import miss_forest_r
>>> df = pd.DataFrame({
...     'age': [25.0, None, 40.0],
...     'sex': pd.Categorical(['F', None, 'M']),
... })
>>> res = miss_forest_r(df, rscript='Rscript')
>>> res.ximp

CLI examples
------------
python missforest_r_wrapper.py input.csv output.csv --categorical sex smoker \\
    --backend ranger --ntree 200 --rscript /usr/bin/Rscript --report-json report.json

python missforest_r_wrapper.py input.xlsx output.xlsx --categorical sex smoker \\
    --backend ranger --ntree 200 --rscript /usr/bin/Rscript

Regardless of the output path extension, the CLI writes both CSV and XLSX files
using the same output stem.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import subprocess
import sys
import tempfile
import textwrap
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)


_TOKEN_PREFIX = "__PYMISSFOREST__"
_EXCEL_SUFFIXES = {".xlsx", ".xslx"}


@dataclass
class MissForestRResult:
    """Result returned by :func:`miss_forest_r`.

    Attributes
    ----------
    ximp:
        Imputed pandas DataFrame. Factor/factor-like columns are returned as
        pandas ``Categorical`` columns.
    OOBerror:
        The R package's estimated out-of-bag error, represented as an ordered
        mapping of metric name -> value.
    error:
        The true imputation error returned by R when ``xtrue`` was supplied,
        otherwise ``None``.
    removed_columns:
        Columns dropped because every value was missing.
    r_command:
        The concrete subprocess command that was executed.
    stdout:
        Captured stdout from the R subprocess.
    stderr:
        Captured stderr from the R subprocess.
    """

    ximp: pd.DataFrame
    OOBerror: OrderedDict[str, float] | None
    error: OrderedDict[str, float] | None
    removed_columns: list[Any]
    r_command: list[str]
    stdout: str
    stderr: str


@dataclass
class _FactorSpec:
    name: str
    dtype_kind: str
    levels_original: list[Any]
    levels_token: list[str]
    token_to_value: dict[str, Any]


@dataclass
class _PreparedFrame:
    df_for_r: pd.DataFrame
    xtrue_for_r: pd.DataFrame | None
    factor_specs: dict[str, _FactorSpec]
    numeric_cols: list[str]
    factor_cols: list[str]
    original_colnames: list[Any]
    internal_colnames: list[str]
    name_map_internal_to_original: dict[str, Any]
    removed_internal: list[str]


@dataclass
class MissForestRFittedTransformer:
    """Fitted R MissForest-style transformer for leakage-free reuse.

    The serialized R state contains the per-variable random-forest models fitted
    on the training data. Validation/test rows are later transformed by applying
    these stored models; no model is refitted on validation/test data.
    """

    ximp: pd.DataFrame
    state_bytes: bytes
    OOBerror: OrderedDict[str, float] | None
    removed_columns: list[Any]
    r_command: list[str]
    stdout: str
    stderr: str
    factor_specs: dict[str, _FactorSpec]
    numeric_cols: list[str]
    factor_cols: list[str]
    original_colnames: list[Any]
    internal_colnames: list[str]
    name_map_internal_to_original: dict[str, Any]


def _pickle_token(value: Any) -> str:
    payload = pickle.dumps(value, protocol=5)
    return _TOKEN_PREFIX + base64.urlsafe_b64encode(payload).decode("ascii")


def _unpickle_token(token: str) -> Any:
    if not isinstance(token, str) or not token.startswith(_TOKEN_PREFIX):
        return token
    payload = token[len(_TOKEN_PREFIX) :].encode("ascii")
    return pickle.loads(base64.urlsafe_b64decode(payload))


def _ensure_unique_internal_columns(columns: Sequence[Any]) -> tuple[list[str], dict[str, Any]]:
    internal = [str(c) for c in columns]
    if len(set(internal)) != len(internal):
        raise ValueError(
            "Column names must be unique after conversion to strings because R data.frame names are strings."
        )
    return internal, dict(zip(internal, columns))


def _normalize_categorical_arg(categorical: Iterable[Any] | None, internal_name_map: Mapping[str, Any]) -> set[str]:
    if categorical is None:
        return set()
    orig_to_internal = {orig: internal for internal, orig in internal_name_map.items()}
    result: set[str] = set()
    for item in categorical:
        if item in orig_to_internal:
            result.add(orig_to_internal[item])
        elif str(item) in internal_name_map:
            result.add(str(item))
        else:
            known = ", ".join(map(str, internal_name_map.values()))
            raise KeyError(f"Unknown categorical column {item!r}. Known columns: {known}")
    return result


def _ordered_unique(values: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for value in values:
        if pd.isna(value):
            continue
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _factor_levels_for_column(
    series_xmis: pd.Series,
    series_xtrue: pd.Series | None,
) -> list[Any]:
    if isinstance(series_xmis.dtype, pd.CategoricalDtype):
        return [v for v in series_xmis.cat.categories.tolist() if not pd.isna(v)]

    if series_xtrue is not None and isinstance(series_xtrue.dtype, pd.CategoricalDtype):
        return [v for v in series_xtrue.cat.categories.tolist() if not pd.isna(v)]

    values: list[Any] = []
    values.extend(series_xmis.dropna().tolist())
    if series_xtrue is not None:
        values.extend(series_xtrue.dropna().tolist())

    if is_bool_dtype(series_xmis.dtype) or (series_xtrue is not None and is_bool_dtype(series_xtrue.dtype)):
        preferred = [False, True]
        present = {v for v in values if not pd.isna(v)}
        return [v for v in preferred if v in present]

    return _ordered_unique(values)


def _make_factor_spec(name: str, series_xmis: pd.Series, series_xtrue: pd.Series | None) -> _FactorSpec:
    levels_original = _factor_levels_for_column(series_xmis, series_xtrue)
    levels_token = [_pickle_token(v) for v in levels_original]
    token_to_value = dict(zip(levels_token, levels_original))

    if is_bool_dtype(series_xmis.dtype):
        dtype_kind = "bool"
    elif isinstance(series_xmis.dtype, pd.CategoricalDtype):
        dtype_kind = "category"
    else:
        dtype_kind = str(series_xmis.dtype)

    return _FactorSpec(
        name=name,
        dtype_kind=dtype_kind,
        levels_original=levels_original,
        levels_token=levels_token,
        token_to_value=token_to_value,
    )


def _encode_factor_series(series: pd.Series, spec: _FactorSpec) -> pd.Series:
    def _encode_one(value: Any) -> Any:
        if pd.isna(value):
            return np.nan
        token = _pickle_token(value)
        if token not in spec.token_to_value:
            spec.token_to_value[token] = value
            spec.levels_original.append(value)
            spec.levels_token.append(token)
        return token

    encoded = series.map(_encode_one)
    return encoded.astype("object")


def _encode_factor_series_with_fixed_levels(series: pd.Series, spec: _FactorSpec) -> pd.Series:
    unknown_token = None
    for token, value in spec.token_to_value.items():
        if str(value) == "__UNKNOWN__":
            unknown_token = token
            break

    def _encode_one(value: Any) -> Any:
        if pd.isna(value):
            return np.nan
        token = _pickle_token(value)
        if token in spec.token_to_value:
            return token
        if unknown_token is not None:
            return unknown_token
        return np.nan

    encoded = series.map(_encode_one)
    return encoded.astype("object")


def _decode_factor_series(tokens: pd.Series, spec: _FactorSpec) -> pd.Series:
    decoded_values: list[Any] = []
    for token in tokens.astype("object").tolist():
        if pd.isna(token):
            decoded_values.append(pd.NA)
            continue
        if token in spec.token_to_value:
            decoded_values.append(spec.token_to_value[token])
        else:
            # Fallback for unexpected values. Real missForest should only emit
            # existing factor levels, but a mocked test runner may not.
            try:
                decoded_values.append(_unpickle_token(token))
            except Exception:
                decoded_values.append(token)

    categories = _ordered_unique(spec.levels_original)
    return pd.Series(
        pd.Categorical(decoded_values, categories=categories),
        index=tokens.index,
        name=tokens.name,
    )


def _validate_supported_numeric(series: pd.Series, name: str) -> None:
    if is_numeric_dtype(series):
        return
    try:
        pd.to_numeric(series.dropna(), errors="raise")
    except Exception as exc:  # pragma: no cover - defensive error path
        raise TypeError(
            f"Column {name!r} is neither numeric nor factor-like. Convert it to a supported dtype "
            "or include it in categorical=[...]."
        ) from exc


def _prepare_input_frame(
    df: pd.DataFrame,
    xtrue: pd.DataFrame | None,
    categorical: Iterable[Any] | None,
) -> _PreparedFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("xmis must be a pandas DataFrame")

    df = df.copy()
    xtrue = None if xtrue is None else xtrue.copy()

    internal_cols, internal_to_original = _ensure_unique_internal_columns(df.columns.tolist())
    df.columns = internal_cols

    if xtrue is not None:
        xtrue_internal_cols, _ = _ensure_unique_internal_columns(xtrue.columns.tolist())
        xtrue.columns = xtrue_internal_cols
        if xtrue_internal_cols != internal_cols:
            raise ValueError("xtrue must have the same columns in the same order as xmis")
        if len(xtrue) != len(df):
            raise ValueError("xtrue must have the same number of rows as xmis")

    categorical_internal = _normalize_categorical_arg(categorical, internal_to_original)

    removed_internal = [c for c in internal_cols if df[c].isna().all()]

    kept_cols = [c for c in internal_cols if c not in removed_internal]
    if not kept_cols:
        raise ValueError("All columns are entirely missing; missForest cannot be run.")

    df = df.loc[:, kept_cols].copy()
    if xtrue is not None:
        xtrue = xtrue.loc[:, kept_cols].copy()

    factor_specs: dict[str, _FactorSpec] = {}
    factor_cols: list[str] = []
    numeric_cols: list[str] = []

    for col in kept_cols:
        s = df[col]
        s_true = None if xtrue is None else xtrue[col]
        is_factor = (
            (col in categorical_internal)
            or is_object_dtype(s)
            or is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
            or is_bool_dtype(s)
        )

        if is_factor:
            spec = _make_factor_spec(col, s, s_true)
            factor_specs[col] = spec
            factor_cols.append(col)
            df[col] = _encode_factor_series(s, spec)
            if xtrue is not None:
                xtrue[col] = _encode_factor_series(xtrue[col], spec)
        else:
            _validate_supported_numeric(s, col)
            numeric_cols.append(col)
            df[col] = pd.to_numeric(s, errors="coerce")
            if xtrue is not None:
                xtrue[col] = pd.to_numeric(xtrue[col], errors="coerce")

    return _PreparedFrame(
        df_for_r=df,
        xtrue_for_r=xtrue,
        factor_specs=factor_specs,
        numeric_cols=numeric_cols,
        factor_cols=factor_cols,
        original_colnames=[internal_to_original[c] for c in kept_cols],
        internal_colnames=kept_cols,
        name_map_internal_to_original=internal_to_original,
        removed_internal=removed_internal,
    )


def _prepare_transform_frame(
    df: pd.DataFrame,
    fitted: MissForestRFittedTransformer,
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("xmis must be a pandas DataFrame")

    missing_columns = [column for column in fitted.original_colnames if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(map(str, missing_columns))
        raise ValueError(f"Transform data is missing fitted MissForest column(s): {missing_text}")

    transform = df.loc[:, fitted.original_colnames].copy()
    transform.columns = fitted.internal_colnames

    for col in fitted.internal_colnames:
        if col in fitted.factor_specs:
            transform[col] = _encode_factor_series_with_fixed_levels(transform[col], fitted.factor_specs[col])
        else:
            _validate_supported_numeric(transform[col], col)
            transform[col] = pd.to_numeric(transform[col], errors="coerce")

    return transform


@dataclass
class _RList:
    items: list[Any]



def _r_quote(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _is_scalar_like(value: Any) -> bool:
    return isinstance(value, (str, bytes, bool, int, float, np.integer, np.floating)) or value is None


def _to_r_literal(value: Any) -> str:
    if isinstance(value, _RList):
        return "list(" + ", ".join(_to_r_literal(v) for v in value.items) + ")"
    if value is None:
        return "NULL"
    if isinstance(value, (np.bool_, bool)):
        return "TRUE" if bool(value) else "FALSE"
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return "NA_real_"
        if np.isinf(value):
            return "Inf" if value > 0 else "-Inf"
        text = repr(float(value))
        return text if any(ch in text for ch in ".eE") else text + ".0"
    if isinstance(value, bytes):
        return _r_quote(value.decode("utf-8"))
    if isinstance(value, str):
        return _r_quote(value)
    if isinstance(value, pd.Series):
        value = value.tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return "c(" + ", ".join(_to_r_literal(v) for v in value) + ")"
    if isinstance(value, dict):
        keys = list(value.keys())
        vals = list(value.values())
        if all(_is_scalar_like(v) for v in vals):
            return "c(" + ", ".join(f"{_r_quote(str(k))} = {_to_r_literal(v)}" for k, v in value.items()) + ")"
        return "list(" + ", ".join(f"{_r_quote(str(k))} = {_to_r_literal(v)}" for k, v in value.items()) + ")"
    raise TypeError(f"Cannot convert object of type {type(value)!r} to an R literal")


def _normalize_per_column_arg(
    value: Any,
    kept_cols: Sequence[str],
    arg_name: str,
    internal_to_original: Mapping[str, Any],
) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        orig_to_internal = {orig: internal for internal, orig in internal_to_original.items()}
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if key in kept_cols:
                normalized[str(key)] = item
            elif key in orig_to_internal:
                normalized[orig_to_internal[key]] = item
            elif str(key) in kept_cols:
                normalized[str(key)] = item
            else:
                raise KeyError(f"Unknown column {key!r} in {arg_name}")
        return [normalized.get(col, None) for col in kept_cols]
    if isinstance(value, (pd.Series, np.ndarray, list, tuple)):
        items = list(value)
        if len(items) != len(kept_cols):
            raise ValueError(f"{arg_name} must have length {len(kept_cols)} after dropping fully-missing columns")
        return items
    raise TypeError(f"{arg_name} must be None, a mapping keyed by column, or a sequence of length p")


def _build_r_script(
    prepared: _PreparedFrame,
    *,
    xtrue_present: bool,
    maxiter: int,
    ntree: int,
    variablewise: bool,
    decreasing: bool,
    verbose: bool,
    mtry: int | None,
    replace: bool,
    classwt: Any,
    cutoff: Any,
    strata: Any,
    sampsize: Any,
    nodesize: Any,
    maxnodes: int | None,
    parallelize: str,
    num_threads: int | None,
    backend: str,
) -> str:
    factor_levels_expr = "list(\n" + ",\n".join(
        f"  {_r_quote(col)} = c({', '.join(_r_quote(tok) for tok in prepared.factor_specs[col].levels_token)})"
        for col in prepared.factor_cols
    ) + ("\n)" if prepared.factor_cols else ")")

    missforest_args: list[str] = ["xmis = xmis"]

    def add_arg(name: str, value: Any) -> None:
        if value is None:
            return
        missforest_args.append(f"{name} = {_to_r_literal(value)}")

    add_arg("maxiter", maxiter)
    add_arg("ntree", ntree)
    add_arg("variablewise", variablewise)
    add_arg("decreasing", decreasing)
    add_arg("verbose", verbose)
    if mtry is not None:
        add_arg("mtry", mtry)
    add_arg("replace", replace)
    if classwt is not None:
        add_arg("classwt", _RList(classwt))
    if cutoff is not None:
        add_arg("cutoff", _RList(cutoff))
    if strata is not None:
        add_arg("strata", _RList(strata))
    if sampsize is not None:
        add_arg("sampsize", _RList(sampsize))
    if nodesize is not None:
        add_arg("nodesize", nodesize)
    if maxnodes is not None:
        add_arg("maxnodes", maxnodes)
    add_arg("parallelize", parallelize)
    if num_threads is not None:
        add_arg("num.threads", num_threads)
    add_arg("backend", backend)
    if xtrue_present:
        missforest_args.append("xtrue = xtrue")

    numeric_cols_expr = "c(" + ", ".join(_r_quote(c) for c in prepared.numeric_cols) + ")"
    factor_cols_expr = "c(" + ", ".join(_r_quote(c) for c in prepared.factor_cols) + ")"

    r_code = f"""
    args <- commandArgs(trailingOnly = TRUE)
    if (length(args) != 6) {{
      stop("Expected 6 trailing args: xmis_csv, xtrue_csv_or___NONE__, ximp_csv, oob_csv, err_csv, removed_csv")
    }}

    xmis_path <- args[[1]]
    xtrue_path <- args[[2]]
    ximp_path <- args[[3]]
    oob_path <- args[[4]]
    err_path <- args[[5]]
    removed_path <- args[[6]]

    suppressPackageStartupMessages(library(missForest))

    read_all_character <- function(path) {{
      read.csv(path,
               stringsAsFactors = FALSE,
               check.names = FALSE,
               colClasses = "character",
               na.strings = c("", "NA"))
    }}

    coerce_df <- function(df, numeric_cols, factor_cols, factor_levels) {{
      if (ncol(df) == 0) return(df)
      for (nm in numeric_cols) {{
        if (nm %in% names(df)) {{
          df[[nm]] <- as.numeric(df[[nm]])
        }}
      }}
      for (nm in factor_cols) {{
        if (nm %in% names(df)) {{
          lvls <- factor_levels[[nm]]
          df[[nm]] <- factor(df[[nm]], levels = lvls)
        }}
      }}
      df
    }}

    write_named_numeric <- function(x, path) {{
      if (is.null(x) || length(x) == 0) {{
        write.csv(data.frame(name = character(), value = numeric()), path, row.names = FALSE, quote = TRUE)
        return(invisible(NULL))
      }}
      nm <- names(x)
      if (is.null(nm)) nm <- paste0("value", seq_along(x))
      df <- data.frame(name = as.character(nm), value = as.numeric(x), stringsAsFactors = FALSE)
      write.csv(df, path, row.names = FALSE, quote = TRUE)
    }}

    numeric_cols <- {numeric_cols_expr}
    factor_cols <- {factor_cols_expr}
    factor_levels <- {factor_levels_expr}

    xmis <- read_all_character(xmis_path)
    xmis <- coerce_df(xmis, numeric_cols, factor_cols, factor_levels)

    if (xtrue_path != "__NONE__") {{
      xtrue <- read_all_character(xtrue_path)
      xtrue <- coerce_df(xtrue, numeric_cols, factor_cols, factor_levels)
    }} else {{
      xtrue <- NULL
    }}

    removed_cols <- names(xmis)[vapply(xmis, function(col) all(is.na(col)), logical(1))]
    if (length(removed_cols) > 0) {{
      xmis <- xmis[, setdiff(names(xmis), removed_cols), drop = FALSE]
      if (!is.null(xtrue)) {{
        xtrue <- xtrue[, setdiff(names(xtrue), removed_cols), drop = FALSE]
      }}
    }}

    mf_args <- list(
      {', '.join(missforest_args)}
    )

    result <- do.call(missForest::missForest, mf_args)

    write.csv(result$ximp, ximp_path, row.names = FALSE, quote = TRUE, na = "")
    write_named_numeric(result$OOBerror, oob_path)
    if (!is.null(result$error)) {{
      write_named_numeric(result$error, err_path)
    }} else {{
      write.csv(data.frame(name = character(), value = numeric()), err_path, row.names = FALSE, quote = TRUE)
    }}
    write.csv(data.frame(name = removed_cols, stringsAsFactors = FALSE), removed_path, row.names = FALSE, quote = TRUE)
    """
    return textwrap.dedent(r_code).strip() + "\n"


def _build_fit_transformer_r_script(
    prepared: _PreparedFrame,
    *,
    maxiter: int,
    ntree: int,
    decreasing: bool,
    mtry: int | None,
    replace: bool,
    nodesize: Sequence[int] | None,
    maxnodes: int | None,
    num_threads: int | None,
    backend: str,
    random_seed: int,
) -> str:
    factor_levels_expr = "list(\n" + ",\n".join(
        f"  {_r_quote(col)} = c({', '.join(_r_quote(tok) for tok in prepared.factor_specs[col].levels_token)})"
        for col in prepared.factor_cols
    ) + ("\n)" if prepared.factor_cols else ")")
    numeric_cols_expr = "c(" + ", ".join(_r_quote(c) for c in prepared.numeric_cols) + ")"
    factor_cols_expr = "c(" + ", ".join(_r_quote(c) for c in prepared.factor_cols) + ")"
    mtry_expr = _to_r_literal(mtry)
    nodesize_expr = _to_r_literal(list(nodesize) if nodesize is not None else None)
    maxnodes_expr = _to_r_literal(maxnodes)
    num_threads_expr = _to_r_literal(num_threads)

    r_code = f"""
    args <- commandArgs(trailingOnly = TRUE)
    if (length(args) != 5) {{
      stop("Expected 5 trailing args: xmis_csv, ximp_csv, state_rds, oob_csv, removed_csv")
    }}

    xmis_path <- args[[1]]
    ximp_path <- args[[2]]
    state_path <- args[[3]]
    oob_path <- args[[4]]
    removed_path <- args[[5]]

    backend <- {_r_quote(backend)}
    if (backend == "ranger") {{
      suppressPackageStartupMessages(library(ranger))
    }} else if (backend == "randomForest") {{
      suppressPackageStartupMessages(library(randomForest))
    }} else {{
      stop("Unsupported backend: ", backend)
    }}

    read_all_character <- function(path) {{
      read.csv(path,
               stringsAsFactors = FALSE,
               check.names = FALSE,
               colClasses = "character",
               na.strings = c("", "NA"))
    }}

    write_named_numeric <- function(x, path) {{
      if (is.null(x) || length(x) == 0) {{
        write.csv(data.frame(name = character(), value = numeric()), path, row.names = FALSE, quote = TRUE)
        return(invisible(NULL))
      }}
      nm <- names(x)
      if (is.null(nm)) nm <- paste0("value", seq_along(x))
      df <- data.frame(name = as.character(nm), value = as.numeric(x), stringsAsFactors = FALSE)
      write.csv(df, path, row.names = FALSE, quote = TRUE)
    }}

    coerce_df <- function(df, numeric_cols, factor_cols, factor_levels) {{
      if (ncol(df) == 0) return(df)
      for (nm in numeric_cols) {{
        if (nm %in% names(df)) {{
          df[[nm]] <- as.numeric(df[[nm]])
        }}
      }}
      for (nm in factor_cols) {{
        if (nm %in% names(df)) {{
          lvls <- factor_levels[[nm]]
          df[[nm]] <- factor(df[[nm]], levels = lvls)
        }}
      }}
      df
    }}

    choose_factor_fill <- function(values, levels) {{
      observed <- values[!is.na(values)]
      if (length(observed) == 0) {{
        if (length(levels) == 0) return(NA_character_)
        return(levels[[1]])
      }}
      counts <- sort(table(observed), decreasing = TRUE)
      as.character(names(counts)[[1]])
    }}

    initialize_imputed <- function(xmis, numeric_cols, factor_cols, factor_levels) {{
      ximp <- xmis
      initial_values <- list()
      for (nm in names(ximp)) {{
        if (nm %in% numeric_cols) {{
          fill <- suppressWarnings(stats::median(ximp[[nm]], na.rm = TRUE))
          if (!is.finite(fill)) fill <- 0.0
          ximp[[nm]][is.na(ximp[[nm]])] <- fill
          initial_values[[nm]] <- fill
        }} else if (nm %in% factor_cols) {{
          lvls <- factor_levels[[nm]]
          fill <- choose_factor_fill(ximp[[nm]], lvls)
          if (!is.na(fill)) {{
            ximp[[nm]][is.na(ximp[[nm]])] <- fill
          }}
          ximp[[nm]] <- factor(ximp[[nm]], levels = lvls)
          initial_values[[nm]] <- fill
        }}
      }}
      list(ximp = ximp, initial_values = initial_values)
    }}

    make_constant_step <- function(target, predictors, value, is_factor) {{
      list(
        kind = "constant",
        target = target,
        predictors = predictors,
        value = value,
        is_factor = is_factor,
        backend = backend
      )
    }}

    fit_model_step <- function(ximp, xmis, target, predictors, target_index, iteration_index) {{
      is_factor <- target %in% factor_cols
      observed_mask <- !is.na(xmis[[target]])
      observed_count <- sum(observed_mask)
      if (observed_count < 2 || length(predictors) == 0) {{
        fill <- initial_values[[target]]
        return(make_constant_step(target, predictors, fill, is_factor))
      }}

      model_df <- ximp[observed_mask, c(target, predictors), drop = FALSE]
      if (is_factor) {{
        y <- model_df[[target]]
        observed_levels <- unique(as.character(y[!is.na(y)]))
        if (length(observed_levels) < 2) {{
          fill <- if (length(observed_levels) == 0) initial_values[[target]] else observed_levels[[1]]
          return(make_constant_step(target, predictors, fill, TRUE))
        }}
      }} else {{
        y <- model_df[[target]]
        if (length(unique(y[!is.na(y)])) < 2) {{
          fill <- if (length(y[!is.na(y)]) == 0) initial_values[[target]] else y[!is.na(y)][[1]]
          return(make_constant_step(target, predictors, fill, FALSE))
        }}
      }}

      set.seed({int(random_seed)} + iteration_index * 1000L + target_index)
      if (backend == "ranger") {{
        ranger_args <- list(
          dependent.variable.name = target,
          data = model_df,
          num.trees = {int(ntree)},
          replace = {_to_r_literal(bool(replace))},
          write.forest = TRUE,
          seed = {int(random_seed)} + iteration_index * 1000L + target_index
        )
        if (!is.null({mtry_expr})) ranger_args$mtry <- {mtry_expr}
        if (!is.null({num_threads_expr})) ranger_args$num.threads <- {num_threads_expr}
        if (!is.null({maxnodes_expr})) ranger_args$max.depth <- {maxnodes_expr}
        model <- do.call(ranger::ranger, ranger_args)
        oob <- suppressWarnings(as.numeric(model$prediction.error))
      }} else {{
        rf_args <- list(x = model_df[, predictors, drop = FALSE], y = model_df[[target]], ntree = {int(ntree)}, replace = {_to_r_literal(bool(replace))})
        if (!is.null({mtry_expr})) rf_args$mtry <- {mtry_expr}
        if (!is.null({nodesize_expr})) {{
          node_values <- {nodesize_expr}
          rf_args$nodesize <- if (is_factor) node_values[[2]] else node_values[[1]]
        }}
        if (!is.null({maxnodes_expr})) rf_args$maxnodes <- {maxnodes_expr}
        model <- do.call(randomForest::randomForest, rf_args)
        if (is_factor && !is.null(model$err.rate)) {{
          oob <- suppressWarnings(as.numeric(tail(model$err.rate[, "OOB"], 1)))
        }} else if (!is.factor(model_df[[target]]) && !is.null(model$mse)) {{
          oob <- suppressWarnings(as.numeric(tail(model$mse, 1)))
        }} else {{
          oob <- NA_real_
        }}
      }}

      list(
        kind = "model",
        target = target,
        predictors = predictors,
        model = model,
        is_factor = is_factor,
        backend = backend,
        oob = oob
      )
    }}

    predict_step <- function(step, ximp, row_mask) {{
      n <- sum(row_mask)
      if (n == 0) return(NULL)
      if (step$kind == "constant") {{
        return(rep(step$value, n))
      }}
      newdata <- ximp[row_mask, step$predictors, drop = FALSE]
      if (step$backend == "ranger") {{
        predictions <- predict(step$model, data = newdata)$predictions
      }} else {{
        predictions <- predict(step$model, newdata = newdata)
      }}
      if (is.matrix(predictions)) {{
        predictions <- colnames(predictions)[max.col(predictions, ties.method = "first")]
      }}
      if (step$is_factor) as.character(predictions) else as.numeric(predictions)
    }}

    numeric_cols <- {numeric_cols_expr}
    factor_cols <- {factor_cols_expr}
    factor_levels <- {factor_levels_expr}

    xmis <- read_all_character(xmis_path)
    xmis <- coerce_df(xmis, numeric_cols, factor_cols, factor_levels)
    original_missing <- lapply(xmis, is.na)
    removed_cols <- names(xmis)[vapply(xmis, function(col) all(is.na(col)), logical(1))]
    kept_cols <- setdiff(names(xmis), removed_cols)

    if (length(kept_cols) == 0) {{
      stop("All columns are entirely missing; a fitted transformer cannot be trained.")
    }}

    xmis_fit <- xmis[, kept_cols, drop = FALSE]
    numeric_cols <- intersect(numeric_cols, kept_cols)
    factor_cols <- intersect(factor_cols, kept_cols)
    factor_levels <- factor_levels[factor_cols]

    init <- initialize_imputed(xmis_fit, numeric_cols, factor_cols, factor_levels)
    ximp <- init$ximp
    initial_values <- init$initial_values

    missing_counts <- vapply(original_missing[kept_cols], sum, numeric(1))
    variable_order <- names(missing_counts)[missing_counts > 0]
    if ({_to_r_literal(bool(decreasing))}) {{
      variable_order <- names(sort(missing_counts[variable_order], decreasing = TRUE))
    }} else {{
      variable_order <- names(sort(missing_counts[variable_order], decreasing = FALSE))
    }}

    steps <- list()
    oob_values <- c()
    if (length(variable_order) > 0) {{
      for (iteration_index in seq_len({int(maxiter)})) {{
        for (target_index in seq_along(variable_order)) {{
          target <- variable_order[[target_index]]
          predictors <- setdiff(kept_cols, target)
          step <- fit_model_step(ximp, xmis_fit, target, predictors, target_index, iteration_index)
          missing_mask <- original_missing[[target]]
          predictions <- predict_step(step, ximp, missing_mask)
          if (!is.null(predictions)) {{
            if (target %in% factor_cols) {{
              ximp[[target]][missing_mask] <- predictions
              ximp[[target]] <- factor(ximp[[target]], levels = factor_levels[[target]])
            }} else {{
              ximp[[target]][missing_mask] <- as.numeric(predictions)
            }}
          }}
          steps[[length(steps) + 1L]] <- step
          if (!is.null(step$oob) && is.finite(step$oob)) {{
            oob_values <- c(oob_values, step$oob)
          }}
        }}
      }}
    }}

    state <- list(
      backend = backend,
      columns = kept_cols,
      numeric_cols = numeric_cols,
      factor_cols = factor_cols,
      factor_levels = factor_levels,
      initial_values = initial_values,
      removed_cols = removed_cols,
      steps = steps
    )
    saveRDS(state, state_path)
    write.csv(ximp, ximp_path, row.names = FALSE, quote = TRUE, na = "")
    if (length(oob_values) > 0) {{
      write_named_numeric(c(meanPredictionError = mean(oob_values)), oob_path)
    }} else {{
      write_named_numeric(NULL, oob_path)
    }}
    write.csv(data.frame(name = removed_cols, stringsAsFactors = FALSE), removed_path, row.names = FALSE, quote = TRUE)
    """
    return textwrap.dedent(r_code).strip() + "\n"


def _build_transform_transformer_r_script() -> str:
    r_code = """
    args <- commandArgs(trailingOnly = TRUE)
    if (length(args) != 4) {
      stop("Expected 4 trailing args: xmis_csv, state_rds, ximp_csv, removed_csv")
    }

    xmis_path <- args[[1]]
    state_path <- args[[2]]
    ximp_path <- args[[3]]
    removed_path <- args[[4]]

    read_all_character <- function(path) {
      read.csv(path,
               stringsAsFactors = FALSE,
               check.names = FALSE,
               colClasses = "character",
               na.strings = c("", "NA"))
    }

    coerce_df <- function(df, numeric_cols, factor_cols, factor_levels) {
      if (ncol(df) == 0) return(df)
      for (nm in numeric_cols) {
        if (nm %in% names(df)) {
          df[[nm]] <- as.numeric(df[[nm]])
        }
      }
      for (nm in factor_cols) {
        if (nm %in% names(df)) {
          lvls <- factor_levels[[nm]]
          df[[nm]] <- factor(df[[nm]], levels = lvls)
        }
      }
      df
    }

    predict_step <- function(step, ximp, row_mask) {
      n <- sum(row_mask)
      if (n == 0) return(NULL)
      if (step$kind == "constant") {
        return(rep(step$value, n))
      }
      newdata <- ximp[row_mask, step$predictors, drop = FALSE]
      if (step$backend == "ranger") {
        predictions <- predict(step$model, data = newdata)$predictions
      } else {
        predictions <- predict(step$model, newdata = newdata)
      }
      if (is.matrix(predictions)) {
        predictions <- colnames(predictions)[max.col(predictions, ties.method = "first")]
      }
      if (step$is_factor) as.character(predictions) else as.numeric(predictions)
    }

    state <- readRDS(state_path)
    if (state$backend == "ranger") {
      suppressPackageStartupMessages(library(ranger))
    } else if (state$backend == "randomForest") {
      suppressPackageStartupMessages(library(randomForest))
    } else {
      stop("Unsupported fitted backend: ", state$backend)
    }

    xmis <- read_all_character(xmis_path)
    missing_cols <- setdiff(state$columns, names(xmis))
    if (length(missing_cols) > 0) {
      stop("Transform data is missing fitted columns: ", paste(missing_cols, collapse = ", "))
    }
    xmis <- xmis[, state$columns, drop = FALSE]
    xmis <- coerce_df(xmis, state$numeric_cols, state$factor_cols, state$factor_levels)
    original_missing <- lapply(xmis, is.na)

    ximp <- xmis
    for (nm in names(ximp)) {
      fill <- state$initial_values[[nm]]
      if (nm %in% state$numeric_cols) {
        if (is.null(fill) || !is.finite(fill)) fill <- 0.0
        ximp[[nm]][is.na(ximp[[nm]])] <- fill
      } else if (nm %in% state$factor_cols) {
        lvls <- state$factor_levels[[nm]]
        if (is.null(fill) || is.na(fill)) fill <- if (length(lvls) == 0) NA_character_ else lvls[[1]]
        ximp[[nm]][is.na(ximp[[nm]])] <- fill
        ximp[[nm]] <- factor(ximp[[nm]], levels = lvls)
      }
    }

    if (length(state$steps) > 0) {
      for (step in state$steps) {
        target <- step$target
        if (!(target %in% names(ximp))) next
        missing_mask <- original_missing[[target]]
        predictions <- predict_step(step, ximp, missing_mask)
        if (!is.null(predictions)) {
          if (target %in% state$factor_cols) {
            ximp[[target]][missing_mask] <- predictions
            ximp[[target]] <- factor(ximp[[target]], levels = state$factor_levels[[target]])
          } else {
            ximp[[target]][missing_mask] <- as.numeric(predictions)
          }
        }
      }
    }

    write.csv(ximp, ximp_path, row.names = FALSE, quote = TRUE, na = "")
    write.csv(data.frame(name = state$removed_cols, stringsAsFactors = FALSE), removed_path, row.names = FALSE, quote = TRUE)
    """
    return textwrap.dedent(r_code).strip() + "\n"


def _read_named_numeric_csv(path: Path) -> OrderedDict[str, float] | None:
    df = pd.read_csv(path)
    if df.empty:
        return None
    result: OrderedDict[str, float] = OrderedDict()
    for _, row in df.iterrows():
        name = str(row["name"])
        value = float(row["value"])
        result[name] = value
    return result


def _write_dataframe_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, na_rep="")


def _is_excel_suffix(suffix: str) -> bool:
    return suffix.lower() in _EXCEL_SUFFIXES


def _read_input_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if _is_excel_suffix(suffix):
        return pd.read_excel(input_path, engine="openpyxl")
    raise ValueError(
        f"Unsupported input format {input_path.suffix!r}. "
        "Use .csv or .xlsx (the common typo .xslx is also accepted)."
    )


def _derive_output_paths(path: str | os.PathLike[str]) -> tuple[Path, Path]:
    output_path = Path(path)
    suffix = output_path.suffix.lower()

    if suffix in {"", ".csv"}:
        base = output_path.with_suffix("") if suffix else output_path
        return base.with_suffix(".csv"), base.with_suffix(".xlsx")

    if _is_excel_suffix(suffix):
        base = output_path.with_suffix("")
        return base.with_suffix(".csv"), base.with_suffix(".xlsx")

    raise ValueError(
        f"Unsupported output format {output_path.suffix!r}. "
        "Use a path ending in .csv or .xlsx (the common typo .xslx is also accepted)."
    )


def _write_output_tables(df: pd.DataFrame, output_path: str | os.PathLike[str]) -> tuple[Path, Path]:
    csv_path, xlsx_path = _derive_output_paths(output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)
    return csv_path, xlsx_path


def fit_miss_forest_r_transformer(
    xmis: pd.DataFrame,
    *,
    categorical: Iterable[Any] | None = None,
    maxiter: int = 10,
    ntree: int = 100,
    decreasing: bool = False,
    mtry: int | None = None,
    replace: bool = True,
    nodesize: Sequence[int] | None = None,
    maxnodes: int | None = None,
    num_threads: int | None = None,
    backend: str = "ranger",
    random_seed: int = 42,
    rscript: str = "Rscript",
    workdir: str | os.PathLike[str] | None = None,
    keep_tempfiles: bool = False,
) -> MissForestRFittedTransformer:
    """Fit a reusable R MissForest-style transformer on training data only."""

    if backend not in {"ranger", "randomForest"}:
        raise ValueError("backend must be 'ranger' or 'randomForest'")
    if nodesize is not None and len(list(nodesize)) != 2:
        raise ValueError("nodesize must be a length-2 sequence, matching the R package")

    prepared = _prepare_input_frame(xmis, None, categorical)
    r_code = _build_fit_transformer_r_script(
        prepared,
        maxiter=maxiter,
        ntree=ntree,
        decreasing=decreasing,
        mtry=mtry,
        replace=replace,
        nodesize=nodesize,
        maxnodes=maxnodes,
        num_threads=num_threads,
        backend=backend,
        random_seed=int(random_seed),
    )

    temp_ctx = tempfile.TemporaryDirectory(dir=workdir) if not keep_tempfiles else None
    temp_root = Path(workdir) if keep_tempfiles and workdir is not None else Path(temp_ctx.name if temp_ctx else tempfile.mkdtemp())
    temp_root.mkdir(parents=True, exist_ok=True)

    script_path = temp_root / "fit_missforest_r_transformer.R"
    xmis_path = temp_root / "xmis.csv"
    ximp_path = temp_root / "ximp.csv"
    state_path = temp_root / "missforest_r_state.rds"
    oob_path = temp_root / "oob.csv"
    removed_path = temp_root / "removed.csv"

    script_path.write_text(r_code, encoding="utf-8")
    _write_dataframe_csv(prepared.df_for_r, xmis_path)

    cmd = [rscript, str(script_path), str(xmis_path), str(ximp_path), str(state_path), str(oob_path), str(removed_path)]

    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Could not find Rscript executable {rscript!r}. Install R and the ranger/randomForest package, or pass rscript=..."
        ) from exc

    if completed.returncode != 0:
        raise RuntimeError(
            "R MissForest fitted-transformer subprocess failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Return code: {completed.returncode}\n"
            f"STDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )

    imputed = pd.read_csv(ximp_path)
    imputed.index = xmis.index
    for col in prepared.factor_cols:
        spec = prepared.factor_specs[col]
        if col in imputed.columns:
            imputed[col] = _decode_factor_series(imputed[col], spec)
    for col in prepared.numeric_cols:
        if col in imputed.columns:
            imputed[col] = pd.to_numeric(imputed[col], errors="coerce")
    imputed.columns = [prepared.name_map_internal_to_original[c] for c in imputed.columns]

    removed_df = pd.read_csv(removed_path)
    removed_internal_runtime = removed_df["name"].tolist() if not removed_df.empty else []
    removed_internal = list(dict.fromkeys(prepared.removed_internal + removed_internal_runtime))
    removed_original = [prepared.name_map_internal_to_original[c] for c in removed_internal]
    oob = _read_named_numeric_csv(oob_path)
    state_bytes = state_path.read_bytes()

    if temp_ctx is not None:
        temp_ctx.cleanup()

    return MissForestRFittedTransformer(
        ximp=imputed,
        state_bytes=state_bytes,
        OOBerror=oob,
        removed_columns=removed_original,
        r_command=cmd,
        stdout=completed.stdout,
        stderr=completed.stderr,
        factor_specs=prepared.factor_specs,
        numeric_cols=prepared.numeric_cols,
        factor_cols=prepared.factor_cols,
        original_colnames=prepared.original_colnames,
        internal_colnames=prepared.internal_colnames,
        name_map_internal_to_original=prepared.name_map_internal_to_original,
    )


def transform_miss_forest_r(
    xmis: pd.DataFrame,
    fitted: MissForestRFittedTransformer,
    *,
    rscript: str = "Rscript",
    workdir: str | os.PathLike[str] | None = None,
    keep_tempfiles: bool = False,
) -> MissForestRResult:
    """Apply a fitted R MissForest-style transformer without refitting."""

    prepared_df = _prepare_transform_frame(xmis, fitted)
    r_code = _build_transform_transformer_r_script()

    temp_ctx = tempfile.TemporaryDirectory(dir=workdir) if not keep_tempfiles else None
    temp_root = Path(workdir) if keep_tempfiles and workdir is not None else Path(temp_ctx.name if temp_ctx else tempfile.mkdtemp())
    temp_root.mkdir(parents=True, exist_ok=True)

    script_path = temp_root / "transform_missforest_r.R"
    xmis_path = temp_root / "xmis.csv"
    state_path = temp_root / "missforest_r_state.rds"
    ximp_path = temp_root / "ximp.csv"
    removed_path = temp_root / "removed.csv"

    script_path.write_text(r_code, encoding="utf-8")
    _write_dataframe_csv(prepared_df, xmis_path)
    state_path.write_bytes(fitted.state_bytes)

    cmd = [rscript, str(script_path), str(xmis_path), str(state_path), str(ximp_path), str(removed_path)]

    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Could not find Rscript executable {rscript!r}. Install R and the fitted backend package, or pass rscript=..."
        ) from exc

    if completed.returncode != 0:
        raise RuntimeError(
            "R MissForest fitted-transformer prediction subprocess failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Return code: {completed.returncode}\n"
            f"STDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )

    imputed = pd.read_csv(ximp_path)
    imputed.index = xmis.index
    for col in fitted.factor_cols:
        spec = fitted.factor_specs[col]
        if col in imputed.columns:
            imputed[col] = _decode_factor_series(imputed[col], spec)
    for col in fitted.numeric_cols:
        if col in imputed.columns:
            imputed[col] = pd.to_numeric(imputed[col], errors="coerce")
    imputed.columns = [fitted.name_map_internal_to_original[c] for c in imputed.columns]

    removed_df = pd.read_csv(removed_path)
    removed_internal_runtime = removed_df["name"].tolist() if not removed_df.empty else []
    removed_original = [fitted.name_map_internal_to_original[c] for c in removed_internal_runtime]

    if temp_ctx is not None:
        temp_ctx.cleanup()

    return MissForestRResult(
        ximp=imputed,
        OOBerror=None,
        error=None,
        removed_columns=removed_original,
        r_command=cmd,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def miss_forest_r(
    xmis: pd.DataFrame,
    *,
    xtrue: pd.DataFrame | None = None,
    categorical: Iterable[Any] | None = None,
    maxiter: int = 10,
    ntree: int = 100,
    variablewise: bool = False,
    decreasing: bool = False,
    verbose: bool = False,
    mtry: int | None = None,
    replace: bool = True,
    classwt: Any = None,
    cutoff: Any = None,
    strata: Any = None,
    sampsize: Any = None,
    nodesize: Sequence[int] | None = None,
    maxnodes: int | None = None,
    parallelize: str = "no",
    num_threads: int | None = None,
    backend: str = "ranger",
    rscript: str = "Rscript",
    workdir: str | os.PathLike[str] | None = None,
    keep_tempfiles: bool = False,
) -> MissForestRResult:
    """Run the real R ``missForest`` package from Python.

    Parameters mirror R's main ``missForest`` arguments where practical.
    Advanced per-variable arguments (``classwt``, ``cutoff``, ``strata``,
    ``sampsize``) may be passed either as a mapping keyed by column name or as a
    full sequence of length ``p`` after fully-missing columns are dropped.

    Returns
    -------
    MissForestRResult
        Wrapper result containing the imputed frame and the error metrics from R.
    """

    if backend not in {"ranger", "randomForest"}:
        raise ValueError("backend must be 'ranger' or 'randomForest'")
    if parallelize not in {"no", "variables", "forests"}:
        raise ValueError("parallelize must be 'no', 'variables', or 'forests'")
    if nodesize is not None and len(list(nodesize)) != 2:
        raise ValueError("nodesize must be a length-2 sequence, matching the R package")

    prepared = _prepare_input_frame(xmis, xtrue, categorical)
    xtrue_for_r = prepared.xtrue_for_r

    kept_cols = prepared.internal_colnames
    classwt_norm = _normalize_per_column_arg(classwt, kept_cols, "classwt", prepared.name_map_internal_to_original)
    cutoff_norm = _normalize_per_column_arg(cutoff, kept_cols, "cutoff", prepared.name_map_internal_to_original)
    strata_norm = _normalize_per_column_arg(strata, kept_cols, "strata", prepared.name_map_internal_to_original)
    sampsize_norm = _normalize_per_column_arg(sampsize, kept_cols, "sampsize", prepared.name_map_internal_to_original)
    nodesize_norm = list(nodesize) if nodesize is not None else None

    r_code = _build_r_script(
        prepared,
        xtrue_present=xtrue_for_r is not None,
        maxiter=maxiter,
        ntree=ntree,
        variablewise=variablewise,
        decreasing=decreasing,
        verbose=verbose,
        mtry=mtry,
        replace=replace,
        classwt=classwt_norm,
        cutoff=cutoff_norm,
        strata=strata_norm,
        sampsize=sampsize_norm,
        nodesize=nodesize_norm,
        maxnodes=maxnodes,
        parallelize=parallelize,
        num_threads=num_threads,
        backend=backend,
    )

    temp_ctx = tempfile.TemporaryDirectory(dir=workdir) if not keep_tempfiles else None
    temp_root = Path(workdir) if keep_tempfiles and workdir is not None else Path(temp_ctx.name if temp_ctx else tempfile.mkdtemp())
    temp_root.mkdir(parents=True, exist_ok=True)

    script_path = temp_root / "run_missforest_wrapper.R"
    xmis_path = temp_root / "xmis.csv"
    xtrue_path = temp_root / "xtrue.csv"
    ximp_path = temp_root / "ximp.csv"
    oob_path = temp_root / "oob.csv"
    err_path = temp_root / "error.csv"
    removed_path = temp_root / "removed.csv"

    script_path.write_text(r_code, encoding="utf-8")
    _write_dataframe_csv(prepared.df_for_r, xmis_path)
    if xtrue_for_r is not None:
        _write_dataframe_csv(xtrue_for_r, xtrue_path)
        xtrue_arg = str(xtrue_path)
    else:
        xtrue_arg = "__NONE__"

    cmd = [rscript, str(script_path), str(xmis_path), xtrue_arg, str(ximp_path), str(oob_path), str(err_path), str(removed_path)]

    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Could not find Rscript executable {rscript!r}. Install R and the missForest package, or pass rscript=..."
        ) from exc

    if completed.returncode != 0:
        raise RuntimeError(
            "R missForest subprocess failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Return code: {completed.returncode}\n"
            f"STDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )

    imputed = pd.read_csv(ximp_path)
    imputed.index = xmis.index

    for col in prepared.factor_cols:
        spec = prepared.factor_specs[col]
        if col in imputed.columns:
            imputed[col] = _decode_factor_series(imputed[col], spec)
    for col in prepared.numeric_cols:
        if col in imputed.columns:
            imputed[col] = pd.to_numeric(imputed[col], errors="coerce")

    imputed.columns = [prepared.name_map_internal_to_original[c] for c in imputed.columns]

    removed_df = pd.read_csv(removed_path)
    removed_internal_runtime = removed_df["name"].tolist() if not removed_df.empty else []
    removed_internal = list(dict.fromkeys(prepared.removed_internal + removed_internal_runtime))
    removed_original = [prepared.name_map_internal_to_original[c] for c in removed_internal]

    oob = _read_named_numeric_csv(oob_path)
    err = _read_named_numeric_csv(err_path)

    if temp_ctx is not None:
        temp_ctx.cleanup()

    return MissForestRResult(
        ximp=imputed,
        OOBerror=oob,
        error=err,
        removed_columns=removed_original,
        r_command=cmd,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _result_to_jsonable(result: MissForestRResult) -> dict[str, Any]:
    return {
        "OOBerror": None if result.OOBerror is None else dict(result.OOBerror),
        "error": None if result.error is None else dict(result.error),
        "removed_columns": [str(c) for c in result.removed_columns],
        "r_command": result.r_command,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def _write_report_json(result: MissForestRResult, path: str | os.PathLike[str]) -> None:
    Path(path).write_text(json.dumps(_result_to_jsonable(result), indent=2, ensure_ascii=False), encoding="utf-8")


def _build_fake_rscript(path: Path) -> None:
    script = r'''#!/usr/bin/env python3
import pathlib
import sys
import pandas as pd


def main() -> int:
    if len(sys.argv) < 8:
        print("fake Rscript expected at least 8 argv entries", file=sys.stderr)
        return 2

    # argv[1] is the generated R script.
    r_script_path = pathlib.Path(sys.argv[1])
    xmis_path = pathlib.Path(sys.argv[2])
    xtrue_path = sys.argv[3]
    ximp_path = pathlib.Path(sys.argv[4])
    oob_path = pathlib.Path(sys.argv[5])
    err_path = pathlib.Path(sys.argv[6])
    removed_path = pathlib.Path(sys.argv[7])

    text = r_script_path.read_text(encoding="utf-8")
    assert "missForest::missForest" in text
    assert "backend" in text

    df = pd.read_csv(xmis_path, dtype=str, keep_default_na=False)
    removed = [c for c in df.columns if (df[c] == "").all()]
    df = df.drop(columns=removed)

    for col in df.columns:
        nonempty = [v for v in df[col].tolist() if v != ""]
        fill = nonempty[0] if nonempty else ""
        df[col] = [v if v != "" else fill for v in df[col].tolist()]

    df.to_csv(ximp_path, index=False)
    pd.DataFrame({"name": ["NRMSE", "PFC"], "value": [0.12, 0.03]}).to_csv(oob_path, index=False)
    if xtrue_path != "__NONE__":
        pd.DataFrame({"name": ["NRMSE", "PFC"], "value": [0.21, 0.07]}).to_csv(err_path, index=False)
    else:
        pd.DataFrame({"name": [], "value": []}).to_csv(err_path, index=False)
    pd.DataFrame({"name": removed}).to_csv(removed_path, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        fake_rscript = tmpdir / "Rscript"
        _build_fake_rscript(fake_rscript)

        df = pd.DataFrame(
            {
                "age": [25.0, np.nan, 41.0, 33.0],
                "group": pd.Categorical(["A", None, "B", "A"], categories=["A", "B", "C"]),
                "code": [1, np.nan, 2, 1],
                "flag": [True, None, False, True],
                "all_missing": [np.nan, np.nan, np.nan, np.nan],
            }
        )
        xtrue = pd.DataFrame(
            {
                "age": [25.0, 29.0, 41.0, 33.0],
                "group": pd.Categorical(["A", "C", "B", "A"], categories=["A", "B", "C"]),
                "code": [1, 2, 2, 1],
                "flag": [True, False, False, True],
                "all_missing": [np.nan, np.nan, np.nan, np.nan],
            }
        )

        result = miss_forest_r(
            df,
            xtrue=xtrue,
            categorical=["code"],
            ntree=50,
            backend="ranger",
            rscript=str(fake_rscript),
            workdir=tmpdir,
        )

        assert result.removed_columns == ["all_missing"], result.removed_columns
        assert result.OOBerror == OrderedDict([("NRMSE", 0.12), ("PFC", 0.03)])
        assert result.error == OrderedDict([("NRMSE", 0.21), ("PFC", 0.07)])
        assert set(result.ximp.columns) == {"age", "group", "code", "flag"}
        assert result.ximp.isna().sum().sum() == 0
        assert isinstance(result.ximp["group"].dtype, pd.CategoricalDtype)
        assert isinstance(result.ximp["code"].dtype, pd.CategoricalDtype)
        assert isinstance(result.ximp["flag"].dtype, pd.CategoricalDtype)
        assert result.ximp.loc[1, "code"] in [1, 2]
        assert result.ximp.loc[1, "flag"] in [True, False]
        assert list(result.ximp["group"].cat.categories) == ["A", "B", "C"]

        input_xlsx = tmpdir / "input.xlsx"
        output_xslx = tmpdir / "output.xslx"
        output_csv = tmpdir / "output.csv"
        output_xlsx = tmpdir / "output.xlsx"
        report_json = tmpdir / "report.json"
        df.to_excel(input_xlsx, index=False)

        cli = subprocess.run(
            [
                sys.executable,
                __file__,
                str(input_xlsx),
                str(output_xslx),
                "--categorical",
                "code",
                "--rscript",
                str(fake_rscript),
                "--report-json",
                str(report_json),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if cli.returncode != 0:
            raise RuntimeError(f"CLI self-test failed\nSTDOUT:\n{cli.stdout}\nSTDERR:\n{cli.stderr}")

        out_df_csv = pd.read_csv(output_csv)
        out_df_xlsx = pd.read_excel(output_xlsx)
        report = json.loads(report_json.read_text(encoding="utf-8"))
        assert out_df_csv.shape == (4, 4)
        assert out_df_xlsx.shape == (4, 4)
        assert report["removed_columns"] == ["all_missing"]

        print("mocked subprocess self-test passed")
        print("programmatic API returned columns:", ", ".join(result.ximp.columns.astype(str)))
        print("removed columns:", result.removed_columns)
        print("OOBerror:", dict(result.OOBerror or {}))
        print("error:", dict(result.error or {}))
        print("CLI CSV output shape:", out_df_csv.shape)
        print("CLI XLSX output shape:", out_df_xlsx.shape)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the real R missForest package from Python via Rscript")
    parser.add_argument("input_csv", nargs="?", help="Input .csv or .xlsx file with missing values")
    parser.add_argument(
        "output_csv",
        nargs="?",
        help="Output path or stem. The script writes both .csv and .xlsx using the same stem.",
    )
    parser.add_argument("--xtrue", help="Optional complete-data .csv or .xlsx file to obtain the true error from R")
    parser.add_argument("--categorical", nargs="*", default=None, help="Columns to force as categorical/factor")
    parser.add_argument("--maxiter", type=int, default=10)
    parser.add_argument("--ntree", type=int, default=100)
    parser.add_argument("--variablewise", action="store_true")
    parser.add_argument("--decreasing", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--mtry", type=int, default=None)
    parser.add_argument("--replace", dest="replace", action="store_true", default=True)
    parser.add_argument("--no-replace", dest="replace", action="store_false")
    parser.add_argument("--nodesize", nargs=2, type=int, default=None)
    parser.add_argument("--maxnodes", type=int, default=None)
    parser.add_argument("--parallelize", choices=["no", "variables", "forests"], default="no")
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--backend", choices=["ranger", "randomForest"], default="ranger")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--report-json", default=None, help="Optional JSON report with OOBerror/error/removed columns")
    parser.add_argument("--self-test", action="store_true", help="Run a mocked end-to-end self-test without requiring R")
    args = parser.parse_args(argv)

    if not args.self_test:
        if not args.input_csv or not args.output_csv:
            parser.error("input_csv and output_csv are required unless --self-test is used")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.self_test:
        _run_self_test()
        return 0

    xmis = _read_input_table(args.input_csv)
    xtrue = _read_input_table(args.xtrue) if args.xtrue else None

    result = miss_forest_r(
        xmis,
        xtrue=xtrue,
        categorical=args.categorical,
        maxiter=args.maxiter,
        ntree=args.ntree,
        variablewise=args.variablewise,
        decreasing=args.decreasing,
        verbose=args.verbose,
        mtry=args.mtry,
        replace=args.replace,
        nodesize=args.nodesize,
        maxnodes=args.maxnodes,
        parallelize=args.parallelize,
        num_threads=args.num_threads,
        backend=args.backend,
        rscript=args.rscript,
    )

    output_csv_path, output_xlsx_path = _write_output_tables(result.ximp, args.output_csv)
    if args.report_json:
        _write_report_json(result, args.report_json)

    summary = _result_to_jsonable(result)
    summary["output_files"] = {"csv": str(output_csv_path), "xlsx": str(output_xlsx_path)}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
