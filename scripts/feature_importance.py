#!/usr/bin/env python3
"""Grouped permutation feature importance of the parametrized multi-class DNN.

No retraining: the trained fold ensembles are evaluated on out-of-fold events (each event by the
model of the fold that did not see it, EventNumber % n_folds == fold_index), once with the nominal
inputs and once per (feature group, repeat) with the columns of that group permuted jointly
(same permutation for all columns of a group, so e.g. a four-vector stays internally consistent).
Importance metrics (all from the same predictions):
  auc        drop of the weighted HH-vs-(TT+DY) AUC of the HH score
  rel_1mauc  ratio of misordered pair fractions (1 - AUC_perm) / (1 - AUC_nom), useful when AUC ~ 1
  loss       increase of the categorical cross-entropy (physical weights, classes normalized to equal
             weight like the training batch composition)
Uncertainties: spread over permutation repeats (std of the mean) and a paired Poisson bootstrap over
events (same replica weights for nominal and permuted), added in quadrature.

Stages (subcommands):
  cache     read skims once, build model inputs exactly as EvaluateSkims does, select
            baseline_os_iso, subsample and store per-year npz files
  validate  compare baseline scores on cached events with the EvaluateSkims outputs (input order check)
  evaluate  permutation loop per hypothesis (spin, mass), results as json per hypothesis
  plot      writes plot_data.json/.csv (all plotted numbers) and draws bar charts per hypothesis and
            group x mass heatmaps per spin; --from-plot-data redraws from plot_data.json only

Permutation is done across the whole event pool of a hypothesis (signal + TT + DY, all folds,
channels and years) so that permuted features carry no class information. Year, spin and mass
inputs are never permuted. Note: masked objects (e.g. bjet2_masked_* in events without a second
b-jet) hold default values, so for such groups the importance partly measures object presence.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from operator import mul

import awkward as ak
import numpy as np
import uproot
from tqdm import tqdm

import tautaunn.config as cfg
from tautaunn.cat_selectors import channels
from tautaunn.util import calc_new_columns

from plot_dnn_performance import (
    DEFAULT_CATEGORIES, EVAL_DIRECTORY, INDEX_COLUMNS, YEARS, _mpl, _save, cms_header, get_selectors,
    make_lumi_label, training_samples,
)


# model definition (must match the EvaluateSkims outputs in EVAL_DIRECTORY)
MODEL_DIRECTORY = (
    "/data/dust/user/riegerma/taunn_data/store/ExportEnsemble/prod3/"
    "hbtres_PSnew_baseline_LSmulti3_SSdefault_FSdefault_daurot_composite-default_extended_pair_"
    "ED10_LU8x128_CTdense_ACTelu_BNy_LT50_DO0_BS4096_OPadamw_LR1.0e-03_YEARy_SPINy_MASSy_"
    "RSv6_fi80_lbn_ft_lt20_lr1_LBdefault_daurot_fatjet_composite_FI{fold}_SDx5"
)
N_FOLDS = 5
CONT_FEATURE_SET = "default_daurot_composite"
CAT_FEATURE_SET = "default_extended_pair"
REGRESSION_SET = "v6"
LBN_SET = "default_daurot_fatjet_composite"

DEFAULT_POINTS = ["0:400", "0:800", "0:1500", "2:400", "2:800", "2:1500"]
CACHE_VERSION = 1


def p4(prefix: str) -> list[str]:
    return [f"{prefix}_px", f"{prefix}_py", f"{prefix}_pz", f"{prefix}_e"]


def btag(prefix: str) -> list[str]:
    return [f"{prefix}_btag_deepFlavor", f"{prefix}_CvsB", f"{prefix}_CvsL", f"{prefix}_HHbtag"]


# feature groups, ordered; each value is a list of input column names
GROUPS: dict[str, list[str]] = {
    r"$\tau_1$ p4": p4("dau1"),
    r"$\tau_2$ p4": p4("dau2"),
    r"b-jet 1 p4": p4("bjet1_masked"),
    r"b-jet 2 p4": p4("bjet2_masked"),
    r"b-jet 1 b-tag": btag("bjet1_masked"),
    r"b-jet 2 b-tag": btag("bjet2_masked"),
    r"fat jet p4": p4("fatjet_masked"),
    r"MET": ["met_px", "met_py"],
    r"MET cov.": ["met_cov00", "met_cov01", "met_cov11"],
    r"$H_{\tau\tau}$ p4": p4("htt"),
    r"$H_{bb}$ p4": p4("hbb_masked"),
    r"$H_{\tau\tau}+H_{bb}$ p4": p4("htthbb_masked"),
    r"$H_{\tau\tau}$+fat jet p4": p4("httfatjet_masked"),
    r"pairType": ["pairType"],
    r"$\tau_1$ decay mode": ["dau1_decayMode"],
    r"$\tau_2$ decay mode": ["dau2_decayMode"],
    r"$\tau_1$ charge": ["dau1_charge"],
    r"$\tau_2$ charge": ["dau2_charge"],
    r"isBoosted": ["isBoosted"],
    r"has b-jet pair": ["has_bjet_pair"],
}


def input_names() -> tuple[list[str], list[str]]:
    """Continuous and categorical input names in the order used by EvaluateSkims, without the
    year/spin/mass columns that are appended at evaluation time."""
    cont = list(cfg.cont_feature_sets[CONT_FEATURE_SET])
    cat = list(cfg.cat_feature_sets[CAT_FEATURE_SET])
    reg = cfg.regression_sets[REGRESSION_SET]
    for name in cfg.cont_feature_sets[reg.cont_feature_set]:
        if name not in cont:
            cont.append(name)
    for name in cfg.cat_feature_sets[reg.cat_feature_set]:
        if name not in cat:
            cat.append(name)
    for name in cfg.lbn_sets[LBN_SET].input_features:
        if name and name not in cont:
            cont.append(name)
    return cont, cat


def group_indices(cont_names: list[str], cat_names: list[str]) -> dict[str, tuple[list[int], list[int]]]:
    out = {}
    covered = set()
    for group, cols in GROUPS.items():
        unknown = set(cols) - set(cont_names) - set(cat_names)
        if unknown:
            raise ValueError(f"group {group} has unknown columns {unknown}")
        out[group] = (
            [cont_names.index(c) for c in cols if c in cont_names],
            [cat_names.index(c) for c in cols if c in cat_names],
        )
        covered |= set(cols)
    missing = (set(cont_names) | set(cat_names)) - covered
    if missing:
        raise ValueError(f"inputs not covered by any group: {sorted(missing)}")
    return out


def parse_points(points: list[str]) -> list[tuple[int, int]]:
    return [tuple(int(v) for v in p.split(":")) for p in points]


# ---------------------------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------------------------

def columns_to_read(cat_selectors: dict) -> tuple[set[str], list[str]]:
    cont_names, cat_names = input_names()
    cols = set(cont_names) | set(cat_names)
    for sels in cat_selectors.values():
        for sel in sels:
            cols |= set(sel.flat_columns)
    cols |= {"pairType"}
    # expand dynamic columns like EvaluateSkims
    all_dyn = set(cfg.dynamic_columns)
    dyn = set()
    while (to_expand := cols & all_dyn):
        for name in to_expand:
            cols |= set(cfg.dynamic_columns[name][0])
        cols -= to_expand
        dyn |= to_expand
    dyn = sorted(dyn, key=list(cfg.dynamic_columns.keys()).index)
    cols |= set(cfg.klub_weight_columns) | set(INDEX_COLUMNS)
    return cols - {"year_flag"}, dyn


def read_file(skim_path: str, year: str, year_flag: int, categories: list[str]) -> tuple[dict, float]:
    """Reads one skim file, returns the selected events (baseline category, all channels) and the
    sum of generator weights of the file."""
    cont_names, cat_names = input_names()
    chs = list(channels)
    selectors = get_selectors(categories, chs)
    cols, dyn = columns_to_read(selectors)
    f = uproot.open(skim_path)
    sum_gen = float(f["h_eff"].values()[0])
    arr = f["HTauTauTree"].arrays(list(cols), aliases=cfg.klub_aliases, library="ak")
    if len(arr) == 0:
        return {}, sum_gen
    arr = ak.with_field(arr, year_flag, "year_flag")
    arr = calc_new_columns(arr, {name: cfg.dynamic_columns[name] for name in dyn})

    pair_type = np.asarray(arr["pairType"])
    flags = np.zeros(len(arr), dtype=np.int32)
    for i, cat in enumerate(categories):
        cat_mask = np.zeros(len(arr), dtype=bool)
        for ch, sel in zip(chs, selectors[cat]):
            cat_mask |= np.asarray(sel(arr, year=year), dtype=bool) & (pair_type == channels[ch])
        flags |= cat_mask.astype(np.int32) << i

    weight = np.asarray(reduce(mul, (arr[c] for c in cfg.klub_weight_columns)), dtype=np.float64)
    cont = np.stack([np.asarray(arr[c], dtype=np.float32) for c in cont_names], axis=1)
    cat = np.stack([np.asarray(arr[c], dtype=np.int32) for c in cat_names], axis=1)
    seen = np.ones(len(arr), dtype=bool)
    for i, name in enumerate(cat_names):
        seen &= np.isin(cat[:, i], np.unique(cfg.embedding_expected_inputs[name]))

    # keep events in the first (inclusive) category that the model evaluated
    keep = ((flags & 1) > 0) & seen & np.isfinite(weight)
    out = {
        "cont": cont[keep],
        "cat": cat[keep],
        "weight": weight[keep],
        "flags": flags[keep],
        "pair_type": pair_type[keep].astype(np.int32),
        "fold": (np.asarray(arr["EventNumber"]) % N_FOLDS).astype(np.int32)[keep],
    }
    for c in INDEX_COLUMNS:
        out[c] = np.asarray(arr[c]).astype(np.int64)[keep]
    return out, sum_gen


def _read_file_mp(args):
    return args[-1], read_file(*args[:-1])


def concat(parts: list[dict]) -> dict:
    parts = [p for p in parts if p]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def subsample(data: dict, n: int, rng: np.random.Generator) -> dict:
    n_tot = len(data["weight"])
    if n_tot <= n:
        return data
    idx = np.sort(rng.choice(n_tot, size=n, replace=False))
    out = {k: v[idx] for k, v in data.items()}
    out["weight"] = out["weight"] * (n_tot / n)
    return out


def cache(args) -> None:
    rng = np.random.default_rng(args.seed)
    points = parse_points(args.points)
    os.makedirs(args.cache_directory, exist_ok=True)
    year_flags = {y: cfg.Sample("x", year=y).year_flag for y in YEARS}

    for year in args.years:
        path = os.path.join(args.cache_directory, f"cache_{year}.npz")
        if os.path.exists(path) and not args.overwrite:
            print(f"{path} exists, skipping")
            continue
        samples = training_samples([year])
        sel_samples = [
            s for s in samples
            if s[2] > 0 or (s[3], s[4]) in points
        ]
        sample_names = [s[1] for s in sel_samples]
        missing = set(points) - {(s[3], s[4]) for s in sel_samples if s[2] == 0}
        if missing:
            raise ValueError(f"no signal samples for points {missing} in {year}")

        # choose files
        jobs = []
        for si, (_, name, label, spin, mass) in enumerate(sel_samples):
            files = sorted(glob.glob(os.path.join(os.environ[f"TN_SKIMS_{year}"], name, "output_*.root")))
            if label > 0 and args.file_fraction < 1:
                n = min(len(files), max(args.min_files, int(round(len(files) * args.file_fraction))))
                files = sorted(rng.choice(files, size=n, replace=False).tolist())
            for fp in files:
                num = int(os.path.basename(fp)[len("output_"):-len(".root")])
                jobs.append((fp, year, year_flags[year], DEFAULT_CATEGORIES, (si, num)))
        print(f"{year}: reading {len(jobs)} files of {len(sel_samples)} samples")

        per_sample: dict[int, list[dict]] = {i: [] for i in range(len(sel_samples))}
        sum_gen: dict[int, float] = {i: 0.0 for i in range(len(sel_samples))}
        with ProcessPoolExecutor(args.n_parallel) as ex:
            for (si, num), (res, sg) in tqdm(ex.map(_read_file_mp, jobs, chunksize=1), total=len(jobs), desc=year):
                sum_gen[si] += sg
                if res:
                    res["sample"] = np.full(len(res["weight"]), si, dtype=np.int32)
                    res["file_num"] = np.full(len(res["weight"]), num, dtype=np.int32)
                    per_sample[si].append(res)

        # normalize per sample and merge per class / signal point
        per_class: dict[tuple, list[dict]] = {}
        for si, (_, name, label, spin, mass) in enumerate(sel_samples):
            if not per_sample[si]:
                print(f"warning: no selected events in {year}/{name}")
                continue
            d = concat(per_sample[si])
            d["weight"] = d["weight"] * cfg.luminosities[year] / sum_gen[si]
            key = (label, spin, mass) if label == 0 else (label, -1, -1)
            per_class.setdefault(key, []).append(d)
        merged = []
        for (label, spin, mass), parts in sorted(per_class.items()):
            d = concat(parts)
            n_before = len(d["weight"])
            d = subsample(d, args.n_sig if label == 0 else args.n_bkg, rng)
            print(f"  label {label} spin {spin} mass {mass}: {n_before} -> {len(d['weight'])} events, "
                  f"sum w {d['weight'].sum():.2f}")
            d["label"] = np.full(len(d["weight"]), label, dtype=np.int32)
            d["spin"] = np.full(len(d["weight"]), spin, dtype=np.int32)
            d["mass"] = np.full(len(d["weight"]), mass, dtype=np.int32)
            merged.append(d)
        data = concat(merged)
        data["year_flag"] = np.full(len(data["weight"]), year_flags[year], dtype=np.int32)
        np.savez(
            path, **data, sample_names=np.array(sample_names), year=np.array(year),
            version=np.array(CACHE_VERSION), categories=np.array(DEFAULT_CATEGORIES),
        )
        print(f"saved {path}")


def load_cache(cache_directory: str, years: list[str]) -> dict:
    parts = []
    for year in years:
        with np.load(os.path.join(cache_directory, f"cache_{year}.npz")) as f:
            assert int(f["version"]) == CACHE_VERSION
            d = {k: f[k] for k in f.files if k not in ("sample_names", "year", "version", "categories")}
            d["sample_names"] = f["sample_names"]
            parts.append(d)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "sample_names"}
    out["sample_names_per_year"] = [p["sample_names"] for p in parts]
    return out


# ---------------------------------------------------------------------------------------------
# model evaluation
# ---------------------------------------------------------------------------------------------

def load_models(threads: int) -> list:
    import tensorflow as tf
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    models = []
    for fold in range(N_FOLDS):
        t = time.perf_counter()
        models.append(tf.saved_model.load(MODEL_DIRECTORY.format(fold=fold)))
        print(f"loaded model of fold {fold} in {time.perf_counter() - t:.1f}s")
    return models


def model_inputs(data: dict, idx: np.ndarray, spin: int, mass: int) -> tuple[np.ndarray, np.ndarray]:
    """Full model inputs (cont + mass, cat + year + spin) for events idx."""
    n = len(idx)
    cont = np.concatenate([data["cont"][idx], np.full((n, 1), float(mass), dtype=np.float32)], axis=1)
    cat = np.concatenate([
        data["cat"][idx],
        data["year_flag"][idx, None],
        np.full((n, 1), int(spin), dtype=np.int32),
    ], axis=1)
    return cont, cat


# note: large batches make the LBN/ensemble intermediates big; above ~50k events per call the kernel time for
# memory allocation dominates (and with several parallel processes on a shared node it stalls completely)
PREDICT_BATCH = 20_000
BOOT_CHUNK = 10


def predict(models: list, cont: np.ndarray, cat: np.ndarray, fold: np.ndarray, batch: int | None = None) -> np.ndarray:
    batch = batch or PREDICT_BATCH
    out = np.zeros((len(cont), 3), dtype=np.float32)
    for f, model in enumerate(models):
        idx = np.where(fold == f)[0]
        for start in range(0, len(idx), batch):
            b = idx[start:start + batch]
            out[b] = np.asarray(model([cont[b], cat[b]], training=False))
    return out


def weighted_auc(score: np.ndarray, is_sig: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Exact weighted ROC AUC (cut scanned from high to low score, ties handled per threshold).
    weight can be 1D or 2D (events x bootstrap replicas), the result has the trailing shape."""
    order = np.argsort(-score, kind="stable")
    s, y = score[order], is_sig[order]
    w = weight[order].astype(np.float64)
    ys = y.reshape((-1,) + (1,) * (w.ndim - 1))
    tp = np.cumsum(np.where(ys, w, 0.0), axis=0)
    fp = np.cumsum(np.where(ys, 0.0, w), axis=0)
    last = np.r_[s[1:] != s[:-1], True]
    zero = np.zeros((1,) + w.shape[1:])
    tpr = np.concatenate([zero, tp[last]]) / tp[-1]
    fpr = np.concatenate([zero, fp[last]]) / fp[-1]
    return np.trapz(tpr, fpr, axis=0)


def class_balanced_ce(probs: np.ndarray, label: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Categorical cross-entropy with event weights normalized such that each class contributes
    equally (like the batch composition in training). weight can be 1D or 2D (events x replicas)."""
    ce = -np.log(np.clip(probs[np.arange(len(label)), label], 1e-7, 1.0)).astype(np.float64)
    w = weight.astype(np.float64)
    ce = ce.reshape((-1,) + (1,) * (w.ndim - 1))
    classes = np.unique(label)
    out = 0.0
    for c in classes:
        m = label == c
        out = out + (w[m] * ce[m]).sum(axis=0) / w[m].sum(axis=0)
    return out / len(classes)


def metrics(probs, label, weight, flags, boot, categories) -> dict[str, dict]:
    """AUC (HH vs TT+DY, HH score) and class-balanced loss per category, nominal and per bootstrap
    replica (boot: events x replicas Poisson weights, shared between baseline and permutations so
    that differences are paired)."""
    out = {}
    is_sig = label == 0
    for i, cat in enumerate(categories):
        m = (flags & (1 << i)) > 0
        if not (is_sig[m].any() and (~is_sig[m]).any()):
            continue
        w = weight[m]
        bm = boot[m]
        auc = [weighted_auc(probs[m, 0], is_sig[m], w)[None]]
        loss = [np.atleast_1d(class_balanced_ce(probs[m], label[m], w))]
        # bootstrap replicas in chunks to limit memory (events x chunk float64 temporaries)
        for start in range(0, bm.shape[1], BOOT_CHUNK):
            wb = w[:, None] * bm[:, start:start + BOOT_CHUNK]
            auc.append(weighted_auc(probs[m, 0], is_sig[m], wb))
            loss.append(class_balanced_ce(probs[m], label[m], wb))
        auc, loss = np.concatenate(auc), np.concatenate(loss)
        out[cat] = {
            "auc": float(auc[0]), "loss": float(loss[0]),
            "auc_boot": auc[1:].tolist(), "loss_boot": loss[1:].tolist(),
        }
    return out


def validate(args) -> None:
    """Compare baseline scores on cached events to the EvaluateSkims outputs."""
    rng = np.random.default_rng(args.seed)
    data = load_cache(args.cache_directory, [args.year])
    names = data["sample_names_per_year"][0]
    points = parse_points(args.points)
    models = load_models(args.threads)
    worst = 0.0
    for label in (0, 1, 2):
        cand = np.where(data["label"] == label)[0]
        idx = np.sort(rng.choice(cand, size=min(args.n_events, len(cand)), replace=False))
        # signal: evaluate at its own point, background: at the first point
        spin, mass = (int(data["spin"][idx[0]]), int(data["mass"][idx[0]])) if label == 0 else points[0]
        if label == 0:
            idx = idx[(data["spin"][idx] == spin) & (data["mass"][idx] == mass)]
        cont, cat = model_inputs(data, idx, spin, mass)
        scores = predict(models, cont, cat, data["fold"][idx])
        ref = np.full((len(idx), 2), np.nan)
        for si, num in sorted(set(zip(data["sample"][idx], data["file_num"][idx]))):
            sel = np.where((data["sample"][idx] == si) & (data["file_num"][idx] == num))[0]
            path = os.path.join(args.eval_directory, args.year, str(names[si]), f"output_{num}_nominal.root")
            t = uproot.open(path)["hbtres"].arrays(
                INDEX_COLUMNS + [f"pdnn_m{mass}_s{spin}_hh", f"pdnn_m{mass}_s{spin}_tt"], library="np",
            )
            lookup = {k: i for i, k in enumerate(zip(t["EventNumber"], t["RunNumber"], t["lumi"]))}
            for j in sel:
                k = (data["EventNumber"][idx[j]], data["RunNumber"][idx[j]], data["lumi"][idx[j]])
                if k in lookup:
                    ref[j] = (t[f"pdnn_m{mass}_s{spin}_hh"][lookup[k]], t[f"pdnn_m{mass}_s{spin}_tt"][lookup[k]])
        matched = np.isfinite(ref[:, 0])
        diff = np.abs(scores[matched, :2] - ref[matched])
        worst = max(worst, float(diff.max()) if diff.size else np.inf)
        print(f"label {label} (spin {spin}, mass {mass}): {matched.sum()}/{len(idx)} events matched, "
              f"max |diff| {diff.max() if diff.size else float('nan'):.2e}, mean |diff| "
              f"{diff.mean() if diff.size else float('nan'):.2e}")
    print(f"worst max |diff|: {worst:.2e} -> {'OK' if worst < 1e-4 else 'MISMATCH'}")


def evaluate(args) -> None:
    """Fold-outer loop: only one fold ensemble (~1.2 GB) is in memory at a time. For each fold, the
    baseline and all (group, repeat) permutations are evaluated on the events of that fold; the
    permutations are drawn over the whole pool from seeds keyed on (point, group, repeat), so all folds
    see the same permutation. Per-fold predictions are stored in a partial file, so a restarted job
    skips finished folds. Metrics are computed once all folds are done."""
    import tensorflow as tf
    if args.threads:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    global PREDICT_BATCH
    PREDICT_BATCH = args.batch_size
    rng = np.random.default_rng(args.seed)
    data = load_cache(args.cache_directory, args.years)
    cont_names, cat_names = input_names()
    all_groups = group_indices(cont_names, cat_names)
    group_ids = {g: i for i, g in enumerate(all_groups)}  # stable ids for permutation seeds
    groups = {g: v for g, v in all_groups.items() if not args.groups or g in args.groups}
    os.makedirs(args.output_directory, exist_ok=True)
    partial_dir = os.path.join(args.output_directory, "partial")
    os.makedirs(partial_dir, exist_ok=True)

    for spin, mass in parse_points(args.points):
        path = os.path.join(args.output_directory, f"importance_s{spin}_m{mass}.json")
        if os.path.exists(path) and not args.overwrite:
            print(f"{path} exists, skipping (use --overwrite to redo)")
            continue
        pool = np.where((data["label"] > 0) | ((data["spin"] == spin) & (data["mass"] == mass)))[0]
        if args.max_events and len(pool) > args.max_events:
            pool = np.sort(rng.choice(pool, size=args.max_events, replace=False))
        n = len(pool)
        label = data["label"][pool]
        is_sig = label == 0
        weight = data["weight"][pool]
        flags = data["flags"][pool]
        fold = data["fold"][pool]
        cont, cat = model_inputs(data, pool, spin, mass)
        # configurations: baseline + (group, repeat)
        configs = [("baseline", -1)] + [(g, r) for g in groups for r in range(args.n_repeats)]
        config_keys = np.array([f"{g}|{r}" for g, r in configs])

        def permutation(group: str, repeat: int) -> np.ndarray:
            return np.random.default_rng([args.seed, spin, mass, group_ids[group], repeat]).permutation(n)

        # per-event predictions: [config, event, (p_HH, p_true_class)]
        preds = np.full((len(configs), n, 2), np.nan, dtype=np.float32)
        print(f"spin {spin} mass {mass}: {n} events ({is_sig.sum()} signal), {len(configs)} configurations", flush=True)
        for f in range(N_FOLDS):
            idx = np.where(fold == f)[0]
            ppath = os.path.join(partial_dir, f"s{spin}_m{mass}_fold{f}.npz")
            if os.path.exists(ppath) and not args.overwrite:
                with np.load(ppath) as p:
                    if p["config_keys"].tolist() == config_keys.tolist() and p["n"] == n:
                        preds[:, idx] = p["preds"]
                        print(f"  fold {f}: loaded from {ppath}", flush=True)
                        continue
            t = time.perf_counter()
            model = tf.saved_model.load(MODEL_DIRECTORY.format(fold=f))
            print(f"  fold {f}: model loaded in {time.perf_counter() - t:.1f}s, {len(idx)} events", flush=True)
            for ic, (group, repeat) in enumerate(tqdm(configs, desc=f"s{spin} m{mass} fold {f}", mininterval=30)):
                c, k = cont[idx], cat[idx]
                if group != "baseline":
                    ci, ki = groups[group]
                    src = permutation(group, repeat)[idx]
                    if ci:
                        c[:, ci] = cont[src][:, ci]
                    if ki:
                        k[:, ki] = cat[src][:, ki]
                out = np.zeros((len(idx), 3), dtype=np.float32)
                for start in range(0, len(idx), PREDICT_BATCH):
                    sl = slice(start, start + PREDICT_BATCH)
                    out[sl] = np.asarray(model([c[sl], k[sl]], training=False))
                preds[ic, idx, 0] = out[:, 0]
                preds[ic, idx, 1] = out[np.arange(len(idx)), label[idx]]
            np.savez(ppath + ".tmp.npz", preds=preds[:, idx], config_keys=config_keys, n=n)
            os.replace(ppath + ".tmp.npz", ppath)
            del model
            tf.keras.backend.clear_session()
            print(f"  fold {f}: done in {time.perf_counter() - t:.0f}s", flush=True)

        # metrics
        print(f"spin {spin} mass {mass}: computing metrics", flush=True)
        boot = np.random.default_rng([args.seed, spin, mass]).poisson(1.0, size=(n, args.n_boot)).astype(np.float32)
        probs = np.zeros((n, 3), dtype=np.float32)

        def config_metrics(ic: int) -> dict:
            probs[:] = 0.0
            probs[:, 0] = preds[ic, :, 0]
            probs[np.arange(n), label] = preds[ic, :, 1]
            return metrics(probs, label, weight, flags, boot, DEFAULT_CATEGORIES)

        result = {
            "spin": spin, "mass": mass, "years": args.years, "n_events": int(n),
            "n_signal": int(is_sig.sum()), "categories": DEFAULT_CATEGORIES, "n_boot": args.n_boot,
            "n_repeats": args.n_repeats, "seed": args.seed,
            "metrics": {"auc": "weighted AUC, HH score, HH vs TT+DY",
                        "loss": "categorical cross-entropy, physical weights, classes normalized to equal weight"},
            "baseline": config_metrics(0), "groups": {},
        }
        for ic, (group, repeat) in enumerate(configs[1:], start=1):
            result["groups"].setdefault(group, []).append(config_metrics(ic))
        with open(path + ".tmp", "w") as fh:
            json.dump(result, fh)
        os.replace(path + ".tmp", path)
        for f in range(N_FOLDS):
            ppath = os.path.join(partial_dir, f"s{spin}_m{mass}_fold{f}.npz")
            if os.path.exists(ppath):
                os.remove(ppath)
        b0 = result["baseline"][DEFAULT_CATEGORIES[0]]
        print(f"saved {path} (baseline AUC {b0['auc']:.5f}, loss {b0['loss']:.4f})", flush=True)


# ---------------------------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------------------------

CATEGORY_LABELS = {
    "baseline_os_iso": "inclusive",
    "resolved1b_noak8_os_iso": "res1b",
    "resolved2b_first_os_iso": "res2b",
    "boosted_notres2b_os_iso": "boosted",
}
SPIN_NAMES = {0: "Radion", 2: "Graviton"}
# importance definitions: f(baseline, permuted) -> importance (larger = more important)
METRICS = {
    "auc": (lambda b, p: b - p, r"$\Delta$AUC = AUC$_{nom}$ $-$ AUC$_{perm}$"),
    "rel_1mauc": (lambda b, p: np.divide(1.0 - np.asarray(p), 1.0 - np.asarray(b),
                                         out=np.full(np.shape(p), np.nan), where=np.asarray(1.0 - b) > 0), r"(1$-$AUC$_{perm}$) / (1$-$AUC$_{nom}$)"),
    "loss": (lambda b, p: p - b, r"$\Delta$loss = CE$_{perm}$ $-$ CE$_{nom}$"),
}
GRID_COLUMNS = 3
METRIC_REFERENCE = {"auc": 0.0, "rel_1mauc": 1.0, "loss": 0.0}


def importance(res: dict, cat: str, metric: str) -> dict[str, dict]:
    """Importance per group: value (mean over permutation repeats), unc_perm (std of the mean over
    repeats), unc_boot (std over paired bootstrap replicas of the repeat-mean), unc (quadrature sum)."""
    f, _ = METRICS[metric]
    key = "loss" if metric == "loss" else "auc"
    base = res["baseline"].get(cat)
    if base is None:
        return {}
    out = {}
    for group, reps in res["groups"].items():
        reps = [r[cat] for r in reps if cat in r]
        if not reps:
            continue
        vals = np.array([f(base[key], r[key]) for r in reps])
        boot = np.array([f(np.array(base[f"{key}_boot"]), np.array(r[f"{key}_boot"])) for r in reps])
        if not np.isfinite(vals).all():
            continue  # e.g. rel_1mauc with a perfectly separated baseline (1 - AUC = 0)
        boot = boot[:, np.isfinite(boot).all(axis=0)]
        unc_perm = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        unc_boot = float(boot.mean(axis=0).std(ddof=1)) if boot.shape[1] > 1 else 0.0
        out[group] = {
            "value": float(vals.mean()), "unc": float(np.hypot(unc_perm, unc_boot)),
            "unc_perm": unc_perm, "unc_boot": unc_boot, "n_repeats": len(vals),
        }
    return out


def summarize(output_directory: str) -> dict:
    results = []
    for path in sorted(glob.glob(os.path.join(output_directory, "importance_s*_m*.json"))):
        with open(path) as f:
            results.append(json.load(f))
    if not results:
        raise FileNotFoundError(f"no results in {output_directory}")
    points = []
    for res in results:
        point = {
            "spin": res["spin"], "mass": res["mass"], "n_events": res["n_events"], "n_signal": res["n_signal"],
            "baseline": {c: {"auc": v["auc"], "loss": v["loss"]} for c, v in res["baseline"].items()},
            "importance": {
                metric: {cat: importance(res, cat, metric) for cat in res["baseline"]}
                for metric in METRICS
            },
        }
        points.append(point)
    return {
        "years": results[0]["years"], "groups": list(GROUPS), "categories": DEFAULT_CATEGORIES,
        "metrics": {m: label for m, (_, label) in METRICS.items()}, "points": points,
    }


def write_csv(summary: dict, path: str) -> None:
    with open(path, "w") as f:
        f.write("spin,mass,category,metric,group,value,unc,unc_perm,unc_boot,baseline_auc,baseline_loss\n")
        for p in summary["points"]:
            for metric, per_cat in p["importance"].items():
                for cat, per_group in per_cat.items():
                    b = p["baseline"][cat]
                    for group, v in per_group.items():
                        f.write(f"{p['spin']},{p['mass']},{cat},{metric},\"{group}\",{v['value']:.6e},{v['unc']:.6e},"
                                f"{v['unc_perm']:.6e},{v['unc_boot']:.6e},{b['auc']:.8f},{b['loss']:.6f}\n")


def plot(args) -> None:
    plot_data = os.path.join(args.output_directory, "plot_data.json")
    if args.from_plot_data:
        with open(plot_data) as f:
            summary = json.load(f)
    else:
        summary = summarize(args.output_directory)
        with open(plot_data, "w") as f:
            json.dump(summary, f, indent=1)
        write_csv(summary, os.path.join(args.output_directory, "plot_data.csv"))
        print(f"plot data written to {plot_data} (+ .csv)")

    matplotlib, plt, hep = _mpl()
    lumi_label = make_lumi_label(summary["years"])
    plot_dir = os.path.join(args.output_directory, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    groups_all = [g for g in summary["groups"] if g not in (args.exclude_groups or [])]

    for metric in args.metrics:
        label = summary["metrics"][metric]
        ref = METRIC_REFERENCE[metric]
        # bar charts of all hypotheses in one grid per category, ordered by (spin, mass), wrapped into
        # rows of at most GRID_COLUMNS panels
        by_point = {(p["spin"], p["mass"]): p for p in summary["points"]}
        keys = sorted(by_point)
        ncols = min(GRID_COLUMNS, len(keys))
        nrows = -(-len(keys) // ncols)
        for cat in args.categories:
            ds = {k: p["importance"][metric].get(cat, {}) for k, p in by_point.items()}
            groups = [g for g in groups_all if any(g in d for d in ds.values())]
            if not groups:
                continue
            # common order in all panels: least important at the bottom (mean over all hypotheses)
            groups = sorted(groups, key=lambda g: np.nanmean([d[g]["value"] for d in ds.values() if g in d]))
            y = np.arange(len(groups))
            fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols + 3, 10 * nrows), sharey=True, squeeze=False)
            for i, ax in enumerate(axes.flat):
                d = ds.get(keys[i], {}) if i < len(keys) else {}
                if not d:
                    ax.set_visible(False)
                    continue
                spin, mass = keys[i]
                vals = np.array([d[g]["value"] if g in d else np.nan for g in groups])
                errs = np.array([d[g]["unc"] if g in d else 0.0 for g in groups])
                ax.barh(y, vals - ref, left=ref, xerr=errs, color="#3f90da",
                        error_kw=dict(ecolor="black", capsize=3))
                ax.axvline(ref, color="black", lw=1)
                ax.set_yticks(y, groups, fontsize=18)
                ax.set_xlabel(label, fontsize=20)
                if metric == "rel_1mauc":
                    ax.set_xscale("log")
                b = by_point[(spin, mass)]["baseline"][cat]
                ax.text(0.97, 0.03, f"{SPIN_NAMES[spin]}, $m_X$ = {mass} GeV\nAUC = {b['auc']:.4f}",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=18)
                cms_header(hep, ax, lumi_label)
            _save(plt, fig, plot_dir, f"importance_{metric}_grid_{cat}", args.format)

        # heatmap group x mass per spin and category
        for spin in sorted({p["spin"] for p in summary["points"]}):
            ps = sorted((p for p in summary["points"] if p["spin"] == spin), key=lambda p: p["mass"])
            if len(ps) < 2:
                continue
            for cat in args.categories:
                ds = [p["importance"][metric].get(cat, {}) for p in ps]
                groups = [g for g in groups_all if all(g in d for d in ds)]
                if not groups:
                    continue
                groups = sorted(groups, key=lambda g: -np.mean([d[g]["value"] for d in ds]))
                vals = np.array([[d[g]["value"] for d in ds] for g in groups])
                # minimum width so that the CMS header and lumi label fit above the axes
                fig, ax = plt.subplots(figsize=(max(15.0, 7 + 1.6 * len(ps)), 12))
                if metric == "rel_1mauc":
                    shown = np.log10(np.clip(vals, 1e-3, None))
                    cbar_label = r"log$_{10}$ " + label
                else:
                    shown = vals
                    cbar_label = label
                vmax = max(np.abs(shown).max(), 1e-9)
                im = ax.imshow(shown, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
                for i in range(vals.shape[0]):
                    for j in range(vals.shape[1]):
                        ax.text(j, i, f"{vals[i, j]:.3g}", ha="center", va="center", fontsize=13,
                                color="white" if abs(shown[i, j]) > 0.6 * vmax else "black")
                ax.set_xticks(range(len(ps)), [str(p["mass"]) for p in ps], fontsize=16)
                ax.set_yticks(range(len(groups)), groups, fontsize=16)
                ax.set_xlabel(r"$m_X$ [GeV]")
                ax.minorticks_off()
                fig.colorbar(im, ax=ax, label=cbar_label, pad=0.02)
                cms_header(hep, ax, lumi_label)
                _save(plt, fig, plot_dir, f"importance_{metric}_heatmap_s{spin}_{cat}", args.format)
    print(f"plots written to {plot_dir}")

# ---------------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p, years=True):
        p.add_argument("--cache-directory", default=os.path.join(os.environ["TN_DATA_DIR"], "feature_importance", "cache"))
        p.add_argument("--points", nargs="+", default=DEFAULT_POINTS, help="spin:mass hypotheses")
        p.add_argument("--seed", type=int, default=42)
        if years:
            p.add_argument("--years", nargs="+", default=["2018"], choices=YEARS)

    p = sub.add_parser("cache")
    common(p)
    p.add_argument("--file-fraction", type=float, default=0.1, help="fraction of background files to read")
    p.add_argument("--min-files", type=int, default=3)
    p.add_argument("--n-bkg", type=int, default=500_000, help="events per background class and year")
    p.add_argument("--n-sig", type=int, default=50_000, help="events per signal point and year")
    p.add_argument("--n-parallel", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("validate")
    common(p, years=False)
    p.add_argument("--year", default="2018", choices=YEARS)
    p.add_argument("--eval-directory", default=EVAL_DIRECTORY)
    p.add_argument("--n-events", type=int, default=3000)
    p.add_argument("--threads", type=int, default=8)

    p = sub.add_parser("evaluate")
    common(p)
    p.add_argument("--output-directory", default=os.path.join(os.environ["TN_DATA_DIR"], "feature_importance"))
    p.add_argument("--n-repeats", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=50, help="number of Poisson bootstrap replicas")
    p.add_argument("--batch-size", type=int, default=PREDICT_BATCH, help="events per model call")
    p.add_argument("--groups", nargs="+", default=None, help="subset of groups (default: all)")
    p.add_argument("--max-events", type=int, default=0, help="subsample the pool (for tests)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("plot")
    p.add_argument("--output-directory", default=os.path.join(os.environ["TN_DATA_DIR"], "feature_importance"))
    p.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    p.add_argument("--metrics", nargs="+", default=["rel_1mauc", "loss"], choices=list(METRICS))
    p.add_argument("--exclude-groups", nargs="+", default=None, help="groups to leave out of the plots")
    p.add_argument("--from-plot-data", action="store_true",
                   help="only redraw from plot_data.json, without re-reading the per-point results")
    p.add_argument("--format", nargs="+", default=["pdf"])

    args = parser.parse_args()
    {"cache": cache, "validate": validate, "evaluate": evaluate, "plot": plot}[args.cmd](args)


if __name__ == "__main__":
    main()
