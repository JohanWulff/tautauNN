#!/usr/bin/env python3
"""Plot ROC curves, AUCs and confusion matrices of the parametrized multi-class DNN.

The scores are read from the EvaluateSkims outputs. Every event there was evaluated by the fold
model that did not see it during training (EventNumber % n_folds == fold_index), so all numbers
are out-of-fold. Only samples that were used in training (sample set "default", label set
"multi3": HH (Rad/Grav), TT, DY) are considered.

To keep memory low, each eval file is reduced to fine-binned (logit-spaced) histograms of the
three class scores plus a weighted confusion-matrix row, per category / spin / mass. These are
summed per (year, sample), normalized to luminosity (MC_weight * SFs / sum of gen weights * lumi)
and cached. ROC curves and AUCs are then computed from the histograms.

Conventions:
- "HH vs bkg": HH score, signal = HH sample at that (spin, mass), background = TT + DY with their
  physical (cross section x lumi) mix.
- one-vs-rest ROC for class k (macro style): score k, positives = class k, negatives = the other
  two classes, each normalized to unit total weight (independent of the arbitrary signal xsec).
- confusion matrix: prediction = argmax of the three scores, weighted, rows (true class)
  normalized to 1.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pickle
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import reduce
from operator import mul

import awkward as ak
import numpy as np
import uproot
from tqdm import tqdm

import tautaunn.config as cfg
from tautaunn.cat_selectors import category_factory, channels
from tautaunn.util import match


EVAL_DIRECTORY = (
    "/data/dust/user/riegerma/taunn_data/store/EvaluateSkims/"
    "hbtres_PSnew_baseline_LSmulti3_SSdefault_FSdefault_daurot_composite-default_extended_pair_"
    "ED10_LU8x128_CTdense_ACTelu_BNy_LT50_DO0_BS4096_OPadamw_LR1.0e-03_YEARy_SPINy_MASSy_"
    "RSv6_fi80_lbn_ft_lt20_lr1_LBdefault_daurot_fatjet_composite_FIx5_SDx5/prod9/"
)

DEFAULT_CATEGORIES = [
    "baseline_os_iso",
    "resolved1b_noak8_os_iso",
    "resolved2b_first_os_iso",
    "boosted_notres2b_os_iso",
]

CLASS_NAMES = ["HH", "TT", "DY"]
HH_CURVES = ["HH_vs_bkg", "HH_vs_TT", "HH_vs_DY"]
OVR_CURVES = ["HH_vs_rest", "TT_vs_rest", "DY_vs_rest"]
ALL_CURVES = HH_CURVES + OVR_CURVES
CURVE_STYLES = {
    "HH_vs_bkg": dict(color="#3f90da", ls="-"),
    "HH_vs_TT": dict(color="#ffa90e", ls="-"),
    "HH_vs_DY": dict(color="#bd1f01", ls="-"),
    "HH_vs_rest": dict(color="#94a4a2", ls="-"),
    "TT_vs_rest": dict(color="#832db6", ls="-"),
    "DY_vs_rest": dict(color="#a96b59", ls="-"),
}
PLOT_TYPES = ["roc", "confusion", "summary", "breakdown", "comparison"]
CHANNELS = list(channels)  # mutau, etau, tautau (mutually exclusive via pairType)
ALL_CHANNELS = "all"
CHANNEL_LABELS = {"mutau": r"$\mu\tau_h$", "etau": r"$e\tau_h$", "tautau": r"$\tau_h\tau_h$", "all": "all channels"}
CATEGORY_STYLES = {
    "baseline_os_iso": dict(color="black", ls="-"),
    "resolved1b_noak8_os_iso": dict(color="#3f90da", ls="-"),
    "resolved2b_first_os_iso": dict(color="#bd1f01", ls="-"),
    "boosted_notres2b_os_iso": dict(color="#ffa90e", ls="-"),
}
CHANNEL_STYLES = {
    "all": dict(color="black", ls="-"),
    "mutau": dict(color="#3f90da", ls="-"),
    "etau": dict(color="#bd1f01", ls="-"),
    "tautau": dict(color="#832db6", ls="-"),
}
MASS_TICKS = (250, 300, 400, 500, 700, 1000, 1500, 2000, 3000)
# order of the per-point arrays returned by process_file
DATA_NAMES = ["hists", "sumw2", "hists_neg", "confs", "confs_neg"]
NEG_WEIGHT_MODES = ["keep", "drop", "abs"]
LABEL_SET = "multi3"
SAMPLE_SET = "default"
YEARS = ["2016APV", "2016", "2017", "2018"]
INDEX_COLUMNS = ["EventNumber", "RunNumber", "lumi"]
CACHE_VERSION = 3  # 2: per-channel histograms + sum of squared weights, 3: + negative-weight histograms


def score_edges(n_bins: int) -> np.ndarray:
    # logit-spaced edges, dense close to 0 and 1 where the interesting cuts live
    inner = 1.0 / (1.0 + np.exp(-np.linspace(-14.0, 14.0, n_bins - 1)))
    return np.concatenate([[0.0], inner, [1.0 + 1e-6]])


def training_samples(years: list[str]) -> list[tuple[str, str, int, int, int]]:
    """Returns (year, name, label, spin, mass) of all samples used in training."""
    result = []
    for sample in cfg.sample_sets[SAMPLE_SET]:
        if sample.year not in years:
            continue
        for label, data in cfg.label_sets[LABEL_SET].items():
            if any(match(sample.skim_name, p) for p in data["sample_patterns"]):
                result.append((sample.year, sample.name, label, int(sample.spin), int(sample.mass)))
                break
    return result


def get_selectors(category_names: list[str], channel_names: list[str]) -> dict[str, list]:
    selectors = {}
    for cat in category_names:
        selectors[cat] = [category_factory(channel=ch)[cat] for ch in channel_names]
    return selectors


def process_file(
    eval_path: str,
    skim_path: str,
    year: str,
    label: int,
    points: list[tuple[int, int]],
    category_names: list[str],
    channel_names: list[str],
    n_bins: int,
) -> tuple[dict, float]:
    """Reduce one eval file to histograms.
    Returns ({(cat, ch, spin, mass): (hists, sumw2, hists_neg, conf, conf_neg)}, sum_gen_weights).
    "_neg" arrays only contain the (negative) contributions of negative-weight events."""
    selectors = get_selectors(category_names, channel_names)
    edges = score_edges(n_bins)

    # columns
    sel_columns = set()
    for sels in selectors.values():
        for sel in sels:
            sel_columns |= set(sel.flat_columns)
    sel_columns.add("pairType")
    dnn_columns = []
    for spin, mass in points:
        dnn_columns += [f"pdnn_m{mass}_s{spin}_hh", f"pdnn_m{mass}_s{spin}_tt"]

    eval_tree = uproot.open(eval_path)["hbtres"]
    available = set(eval_tree.keys())
    from_skim = sel_columns - available
    read = list((sel_columns & available) | set(cfg.klub_weight_columns) | set(INDEX_COLUMNS) | set(dnn_columns))
    arr = eval_tree.arrays(read)

    # sum of generator weights and columns missing in the eval file from the skim
    skim_file = uproot.open(skim_path)
    sum_gen = float(skim_file["h_eff"].values()[0])
    if from_skim and len(arr):
        skim = skim_file["HTauTauTree"].arrays(list(from_skim) + INDEX_COLUMNS, library="np")
        lookup = {
            key: i for i, key in enumerate(zip(skim["EventNumber"], skim["RunNumber"], skim["lumi"]))
        }
        try:
            idx = np.array([
                lookup[key] for key in zip(
                    ak.to_numpy(arr.EventNumber), ak.to_numpy(arr.RunNumber), ak.to_numpy(arr.lumi),
                )
            ], dtype=np.int64)
        except KeyError as e:
            raise RuntimeError(f"could not match event {e} of {eval_path} to {skim_path}")
        for col in from_skim:
            arr = ak.with_field(arr, skim[col][idx], col)

    out = {}
    if len(arr) == 0:
        return out, sum_gen

    weight = np.asarray(reduce(mul, (arr[c] for c in cfg.klub_weight_columns)), dtype=np.float64)
    finite = np.isfinite(weight)

    pair_type = np.asarray(arr["pairType"])
    # masks per (category, channel), channels are exclusive (pairType) so their sum is the inclusive selection
    masks = {}
    for cat, sels in selectors.items():
        for ch, sel in zip(channel_names, sels):
            masks[(cat, ch)] = np.asarray(sel(arr, year=year), dtype=bool) & (pair_type == channels[ch]) & finite

    for spin, mass in points:
        hh = np.asarray(arr[f"pdnn_m{mass}_s{spin}_hh"], dtype=np.float64)
        tt = np.asarray(arr[f"pdnn_m{mass}_s{spin}_tt"], dtype=np.float64)
        # -1 marks events not evaluated (unseen categorical inputs)
        evaluated = (hh >= 0) & (tt >= 0)
        for (cat, ch), mask in masks.items():
            m = mask & evaluated
            scores = np.stack([hh[m], tt[m], np.clip(1.0 - hh[m] - tt[m], 0.0, 1.0)], axis=1)
            w = weight[m]
            hists = np.stack([np.histogram(scores[:, k], bins=edges, weights=w)[0] for k in range(3)])
            sumw2 = np.stack([np.histogram(scores[:, k], bins=edges, weights=w**2)[0] for k in range(3)])
            # contribution of negative-weight events alone, to evaluate dropping them or using |w| later
            w_neg = np.minimum(w, 0.0)
            hists_neg = np.stack([np.histogram(scores[:, k], bins=edges, weights=w_neg)[0] for k in range(3)])
            pred = np.argmax(scores, axis=1)
            conf = np.bincount(pred, weights=w, minlength=3) if len(w) else np.zeros(3)
            conf_neg = np.bincount(pred, weights=w_neg, minlength=3) if len(w) else np.zeros(3)
            out[(cat, ch, spin, mass)] = (hists, sumw2, hists_neg, conf, conf_neg)
    return out, sum_gen


def _process_file_mp(args):
    return process_file(*args)


def load_sample(
    year: str,
    name: str,
    label: int,
    points: list[tuple[int, int]],
    eval_directory: str,
    category_names: list[str],
    channel_names: list[str],
    n_bins: int,
    cache_directory: str,
    executor: ProcessPoolExecutor,
) -> dict:
    """Returns {(cat, ch, spin, mass): (hists [3 scores, n_bins], sumw2, hists_neg, conf [3], conf_neg)}
    normalized to lumi."""
    h = hashlib.sha256(json.dumps([
        CACHE_VERSION, os.path.realpath(eval_directory), year, name, points,
        category_names, channel_names, n_bins,
    ]).encode()).hexdigest()[:10]
    cache_path = os.path.join(cache_directory, f"{year}_{name}_{h}.pkl") if cache_directory else ""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    eval_files = sorted(glob.glob(os.path.join(eval_directory, year, name, "output_*_nominal.root")))
    if not eval_files:
        raise FileNotFoundError(f"no eval files found for {year}/{name} in {eval_directory}")
    skim_dir = os.path.join(os.environ[f"TN_SKIMS_{year}"], name)
    jobs = []
    for eval_path in eval_files:
        num = os.path.basename(eval_path)[len("output_"):-len("_nominal.root")]
        skim_path = os.path.join(skim_dir, f"output_{num}.root")
        jobs.append((eval_path, skim_path, year, label, points, category_names, channel_names, n_bins))

    total = {}
    sum_gen = 0.0
    # keep futures in a set and drop each one once consumed, otherwise every finished future keeps
    # its (~150 MB) result alive until all files are done
    futures = {executor.submit(_process_file_mp, job) for job in jobs}
    pbar = tqdm(total=len(futures), desc=f"{year} {name}", leave=False)
    while futures:
        done, futures = wait(futures, return_when=FIRST_COMPLETED)
        for fut in done:
            res, sg = fut.result()
            pbar.update(1)
            _accumulate(total, res)
            sum_gen += sg
        del done, fut, res
    pbar.close()

    scale = cfg.luminosities[year] / sum_gen
    total = {
        key: (h * scale, w2 * scale**2, hn * scale, c * scale, cn * scale)
        for key, (h, w2, hn, c, cn) in total.items()
    }

    if cache_path:
        os.makedirs(cache_directory, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(total, f)
    return total


def _accumulate(total: dict, res: dict) -> None:
    for key, arrays in res.items():
        if key in total:
            for t, a in zip(total[key], arrays):
                t[...] += a
        else:
            total[key] = tuple(a.copy() for a in arrays)


def roc_from_hists(sig: np.ndarray, bkg: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Cut-based ROC from score histograms (cut scanned from high to low score)."""
    s = np.concatenate([[0.0], np.cumsum(sig[::-1])])
    b = np.concatenate([[0.0], np.cumsum(bkg[::-1])])
    tpr = s / s[-1]
    fpr = b / b[-1]
    # negative weights can make the curves locally non-monotonic, keep them in [0, 1]
    tpr, fpr = np.clip(tpr, 0, 1), np.clip(fpr, 0, 1)
    auc = float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def efficiency_error(h: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """MC stat. uncertainty of the cumulative (high to low score) efficiency of a weighted histogram, treating
    passing and failing events as independent: var = ((1 - eff)^2 sum_pass w^2 + eff^2 sum_fail w^2) / (sum w)^2.
    For unit weights this is the binomial error sqrt(eff (1 - eff) / N)."""
    total, total_w2 = h.sum(), w2.sum()
    if total == 0:
        return np.zeros(len(h) + 1)
    eff = np.concatenate([[0.0], np.cumsum(h[::-1])]) / total
    pass_w2 = np.concatenate([[0.0], np.cumsum(w2[::-1])])
    var = ((1.0 - eff) ** 2 * pass_w2 + eff**2 * (total_w2 - pass_w2)) / total**2
    return np.sqrt(np.clip(var, 0.0, None))


def evaluate_point(hists: np.ndarray, conf: np.ndarray, sumw2: np.ndarray | None = None) -> dict:
    """hists: [true class, score class, bins], conf: [true class, pred class] (lumi weighted).
    With sumw2 (same shape as hists), uncertainties of fpr and tpr per cut are added under "roc_err"."""
    result = {"roc": {}, "auc": {}, "roc_err": {}}

    def add(name, sig, bkg, sig_w2=None, bkg_w2=None):
        fpr, tpr, auc = roc_from_hists(sig, bkg)
        result["roc"][name] = (fpr, tpr)
        result["auc"][name] = auc
        if sig_w2 is not None:
            result["roc_err"][name] = (efficiency_error(bkg, bkg_w2), efficiency_error(sig, sig_w2))

    w2 = sumw2 if sumw2 is not None else None
    # HH vs physical background mix
    add("HH_vs_bkg", hists[0, 0], hists[1, 0] + hists[2, 0],
        *((w2[0, 0], w2[1, 0] + w2[2, 0]) if w2 is not None else ()))
    # one-vs-one for the HH score
    for k in (1, 2):
        add(f"HH_vs_{CLASS_NAMES[k]}", hists[0, 0], hists[k, 0], *((w2[0, 0], w2[k, 0]) if w2 is not None else ()))
    # one-vs-rest with class-balanced rest
    norm = hists.sum(axis=2, keepdims=True)
    norm[norm == 0] = 1.0
    balanced = hists / norm
    balanced_w2 = w2 / norm**2 if w2 is not None else None
    for k, name in enumerate(CLASS_NAMES):
        others = [j for j in range(3) if j != k]
        add(f"{name}_vs_rest", balanced[k, k], sum(balanced[j, k] for j in others),
            *((balanced_w2[k, k], sum(balanced_w2[j, k] for j in others)) if w2 is not None else ()))
    row = conf.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    result["confusion"] = conf / row
    result["confusion_raw"] = conf
    return result


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    hep.style.use("CMS")
    return matplotlib, plt, hep


def make_lumi_label(years: list[str]) -> str:
    lumi = sum(cfg.luminosities[y] for y in years) / 1000.0
    if set(years) == set(YEARS):
        return f"Run 2, {lumi:.0f} fb$^{{-1}}$ (13 TeV)"
    return f"{', '.join(years)}, {lumi:.1f} fb$^{{-1}}$ (13 TeV)"


def cms_header(hep, ax, lumi_label: str) -> None:
    # use the experiment label helper without custom font sizes so that "CMS", "Private work" and the lumi
    # text share the style defaults and a common baseline
    hep.cms.label(llabel="Private work", rlabel=lumi_label, ax=ax, loc=0)


def format_mass_axis(matplotlib, ax, masses: list[int]) -> None:
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
    ax.set_xscale("log")
    ticks = [m for m in MASS_TICKS if min(masses) <= m <= max(masses)]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$m_{X}$ [GeV]")


def cat_label(cat: str) -> str:
    """Short category name for plots, e.g. resolved1b_noak8_os_iso -> resolved1b."""
    for suffix in ("_os_iso", "_noak8", "_first", "_notres2b"):
        cat = cat.replace(suffix, "")
    return cat


def point_title(spin: int, mass: int, cat: str, ch: str) -> str:
    resonance = "Radion" if spin == 0 else "Graviton"
    return f"{resonance}, m = {mass} GeV\n{cat_label(cat)}, {CHANNEL_LABELS[ch]}"


def auc_uncertainties(hists: np.ndarray, sumw2: np.ndarray, conf: np.ndarray, n_toys: int = 100) -> dict:
    """MC statistical uncertainty of each AUC: std over toys in which every bin is varied by a gaussian
    with width sqrt(sum w^2) (bins are independent within one score histogram)."""
    rng = np.random.default_rng(42)
    sigma = np.sqrt(np.clip(sumw2, 0.0, None))
    toys = {c: [] for c in ALL_CURVES}
    for _ in range(n_toys):
        res = evaluate_point(hists + rng.standard_normal(hists.shape) * sigma, conf)
        for c in ALL_CURVES:
            toys[c].append(res["auc"][c])
    return {c: float(np.std(v)) for c, v in toys.items()}


def draw_roc(ax, res: dict, key: str, misid: bool, label: str, style: dict) -> None:
    """Draws one curve of res, as mis-id rate vs HH efficiency (misid) or classic ROC, with its 1 sigma band."""
    fpr, tpr = res["roc"][key]
    x, y = (tpr, fpr) if misid else (fpr, tpr)
    ax.plot(x, y, lw=2, label=label, **style)
    if key in res.get("roc_err", {}):
        dfpr, dtpr = res["roc_err"][key]
        dx, dy = (dtpr, dfpr) if misid else (dfpr, dtpr)
        # 1 sigma region, bounded by the curve shifted to (x - dx, y + dy) and (x + dx, y - dy)
        ax.fill(
            np.clip(np.concatenate([x - dx, (x + dx)[::-1]]), 0, 1),
            np.clip(np.concatenate([y + dy, (y - dy)[::-1]]), 1e-7, 1),
            color=style["color"], alpha=0.2, lw=0,
        )


def style_roc_axis(ax, misid: bool) -> str:
    """Axis ranges and labels for draw_roc, returns the preferred legend location."""
    if misid:
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        ax.set_ylim(1e-5, 1)
        ax.set_xlabel("HH efficiency")
        ax.set_ylabel("Background mis-identification rate")
        ax.grid(alpha=0.3, which="both")
        return "upper left"
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("False positive rate (background efficiency)")
    ax.set_ylabel("True positive rate (HH efficiency)")
    ax.grid(alpha=0.3)
    return "lower right"


def auc_label(res: dict, key: str, name: str) -> str:
    return f"{name} (AUC = {res['auc'][key]:.4f})"


def plot_roc_comparison(
    results: dict,
    spin: int,
    mass: int,
    key: str,
    categories: list[str],
    chs: list[str],
    lumi_label: str,
    output_dir: str,
    fmt: list[str],
    inclusive_category: str = "baseline_os_iso",
    misid: bool = True,
) -> None:
    """One curve (key) compared across channels (in the inclusive category, left) and across categories (all
    channels, right)."""
    matplotlib, plt, hep = _mpl()
    resonance = "Radion" if spin == 0 else "Graviton"
    panels = [
        (
            cat_label(inclusive_category),
            [((inclusive_category, ch, spin, mass), CHANNEL_LABELS[ch], CHANNEL_STYLES[ch]) for ch in chs],
        ),
        (
            CHANNEL_LABELS[ALL_CHANNELS],
            [((cat, ALL_CHANNELS, spin, mass), cat_label(cat), CATEGORY_STYLES.get(cat, {"color": None}))
             for cat in categories],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    drawn = False
    for ax, (subtitle, entries) in zip(axes, panels):
        for point, name, style in entries:
            if point in results:
                draw_roc(ax, results[point], key, misid, auc_label(results[point], key, name), style)
                drawn = True
        loc = style_roc_axis(ax, misid)
        ax.legend(loc=loc, fontsize="x-small", title_fontsize="x-small",
                  title=f"{resonance}, m = {mass} GeV, {key.replace('_', ' ')}\n{subtitle}")
        cms_header(hep, ax, lumi_label)
    if drawn:
        _save(plt, fig, os.path.join(output_dir, "roc_comparison"), f"roc_comparison_{key}_s{spin}_m{mass}", fmt)
    else:
        plt.close(fig)


def plot_point(
    res: dict,
    spin: int,
    mass: int,
    cat: str,
    ch: str,
    lumi_label: str,
    output_dir: str,
    fmt: list[str],
    curves: list[str] = HH_CURVES,
    plots: list[str] = PLOT_TYPES,
):
    matplotlib, plt, hep = _mpl()
    title = point_title(spin, mass, cat, ch)
    stem = f"{cat}_{ch}_s{spin}_m{mass}"

    # HH score curves, shown as mis-id rate vs HH efficiency (log y) and as classic ROC curve (linear)
    keys = [c for c in HH_CURVES if c in curves]
    if "roc" in plots and keys:
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        for ax, misid in zip(axes, (True, False)):
            for key in keys:
                draw_roc(ax, res, key, misid, auc_label(res, key, key.replace("_", " ")), CURVE_STYLES[key])
            loc = style_roc_axis(ax, misid)
            ax.legend(loc=loc, fontsize="x-small", title=f"{title}\nHH score", title_fontsize="x-small")
            cms_header(hep, ax, lumi_label)
        fig.tight_layout()
        for ext in fmt:
            fig.savefig(os.path.join(output_dir, "roc", f"roc_{stem}.{ext}"), bbox_inches="tight")
        plt.close(fig)

    if "confusion" in plots:
        fig, ax = plt.subplots(figsize=(11, 10))
        cm = res["confusion"]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:.3f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(3), CLASS_NAMES)
        ax.set_yticks(range(3), CLASS_NAMES)
        ax.set_xlabel("Predicted class (argmax)")
        ax.set_ylabel("True class")
        ax.minorticks_off()
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fraction of true class")
        cms_header(hep, ax, lumi_label)
        fig.tight_layout()
        for ext in fmt:
            fig.savefig(os.path.join(output_dir, "confusion", f"confusion_{stem}.{ext}"), bbox_inches="tight")
        plt.close(fig)


def _draw_auc_lines(ax, series: list[tuple[str, dict, list, list, list]]) -> list[int]:
    """series: (label, style, masses, aucs, uncs or None). Returns all masses."""
    all_masses = []
    for label, style, masses, vals, uncs in series:
        if not masses:
            continue
        ax.errorbar(masses, vals, yerr=uncs, marker="o", ms=5, lw=2, capsize=0, label=label, **style)
        all_masses += masses
    return all_masses


def _collect(aucs: dict, uncs: dict, cat: str, ch: str, spin: int, key: str):
    pts = sorted(m for (c, h, s, m) in aucs if (c, h, s) == (cat, ch, spin))
    vals = [aucs[(cat, ch, spin, m)][key] for m in pts]
    errs = [uncs[(cat, ch, spin, m)][key] for m in pts] if uncs else None
    return pts, vals, errs


def _save(plt, fig, output_dir: str, name: str, fmt: list[str]) -> None:
    fig.tight_layout()
    for ext in fmt:
        fig.savefig(os.path.join(output_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def plot_summary(aucs, uncs, cat, ch, spins, lumi_label, output_dir, fmt, curves=ALL_CURVES):
    """AUC vs mass of all curves for one category and channel, one panel per spin."""
    matplotlib, plt, hep = _mpl()
    keys = [c for c in ALL_CURVES if c in curves]
    fig, axes = plt.subplots(1, len(spins), figsize=(11 * len(spins), 10), squeeze=False)
    for ax, spin in zip(axes[0], spins):
        series = []
        for key in keys:
            pts, vals, errs = _collect(aucs, uncs, cat, ch, spin, key)
            series.append((key.replace("_", " "), CURVE_STYLES[key], pts, vals, errs))
        masses = _draw_auc_lines(ax, series)
        if not masses:
            continue
        format_mass_axis(matplotlib, ax, masses)
        ax.set_ylabel("AUC")
        ax.grid(alpha=0.3, which="both")
        resonance = "Radion" if spin == 0 else "Graviton"
        ax.legend(loc="lower right", fontsize="x-small", title=f"{resonance}, {cat_label(cat)}, {CHANNEL_LABELS[ch]}",
                  title_fontsize="x-small")
        cms_header(hep, ax, lumi_label)
    _save(plt, fig, os.path.join(output_dir, "auc_vs_mass"), f"auc_vs_mass_{cat}_{ch}", fmt)


def plot_breakdown(aucs, uncs, spins, categories, chs, key, lumi_label, output_dir, fmt):
    """Compare one AUC (key) across categories (inclusive in channels) and across channels per category."""
    matplotlib, plt, hep = _mpl()

    # 1) categories, all channels
    fig, axes = plt.subplots(1, len(spins), figsize=(11 * len(spins), 10), squeeze=False)
    for ax, spin in zip(axes[0], spins):
        series = []
        for cat in categories:
            pts, vals, errs = _collect(aucs, uncs, cat, ALL_CHANNELS, spin, key)
            series.append((cat_label(cat), CATEGORY_STYLES.get(cat, {}), pts, vals, errs))
        masses = _draw_auc_lines(ax, series)
        if not masses:
            continue
        format_mass_axis(matplotlib, ax, masses)
        ax.set_ylabel(f"AUC ({key.replace('_', ' ')})")
        ax.grid(alpha=0.3, which="both")
        ax.legend(loc="lower right", fontsize="x-small",
                  title=f"{'Radion' if spin == 0 else 'Graviton'}, {CHANNEL_LABELS[ALL_CHANNELS]}",
                  title_fontsize="x-small")
        cms_header(hep, ax, lumi_label)
    _save(plt, fig, output_dir, f"auc_breakdown_categories_{key}", fmt)

    # 2) channels, one row per category
    fig, axes = plt.subplots(len(categories), len(spins), figsize=(11 * len(spins), 10 * len(categories)),
                             squeeze=False)
    for row, cat in zip(axes, categories):
        for ax, spin in zip(row, spins):
            series = []
            for ch in [ALL_CHANNELS] + [c for c in chs if c != ALL_CHANNELS]:
                pts, vals, errs = _collect(aucs, uncs, cat, ch, spin, key)
                series.append((CHANNEL_LABELS[ch], CHANNEL_STYLES[ch], pts, vals, errs))
            masses = _draw_auc_lines(ax, series)
            if not masses:
                continue
            format_mass_axis(matplotlib, ax, masses)
            ax.set_ylabel(f"AUC ({key.replace('_', ' ')})")
            ax.grid(alpha=0.3, which="both")
            ax.legend(loc="lower right", fontsize="x-small",
                      title=f"{'Radion' if spin == 0 else 'Graviton'}, {cat_label(cat)}", title_fontsize="x-small")
            cms_header(hep, ax, lumi_label)
    _save(plt, fig, output_dir, f"auc_breakdown_channels_{key}", fmt)


def load_histograms(
    eval_directory: str,
    years: list[str],
    spins: list[int],
    masses: list[int],
    categories: list[str],
    channels_: list[str],
    n_bins: int,
    cache_directory: str,
    n_parallel: int,
) -> dict[str, dict]:
    """Returns {"hists", "sumw2", "hists_neg"}: [(cat, ch, spin, mass)] -> [true class, score class, bins] and
    {"confs", "confs_neg"}: [...] -> [true, pred]. ch is one of the channels or "all" (sum of the channels)."""
    requested_points = {(int(s), int(m)) for s in spins for m in masses}
    # backgrounds are always processed (and cached) for the full grid and at least the default categories, so
    # that selecting subsets reuses the cache instead of re-reading all files
    full_points = [(int(s), int(m)) for s in cfg.spins for m in cfg.masses]
    process_categories = DEFAULT_CATEGORIES + [c for c in categories if c not in DEFAULT_CATEGORIES]

    samples = [
        smp for smp in training_samples(years)
        if smp[2] != 0 or (smp[3], smp[4]) in requested_points
    ]
    print(f"using {len(samples)} samples: " + ", ".join(sorted({f'{y}_{n}' for y, n, *_ in samples})))

    data = {name: {} for name in DATA_NAMES}
    with ProcessPoolExecutor(max_workers=n_parallel) as executor:
        for year, name, label, s_spin, s_mass in tqdm(samples, desc="samples"):
            smp_points = [(s_spin, s_mass)] if label == 0 else full_points
            res = load_sample(
                year, name, label, smp_points, eval_directory, process_categories, list(channels_),
                n_bins, cache_directory, executor,
            )
            for (cat, ch, spin, mass), arrays in res.items():
                if cat not in categories or (spin, mass) not in requested_points:
                    continue
                for key in [(cat, ch, spin, mass), (cat, ALL_CHANNELS, spin, mass)]:
                    for name, a in zip(DATA_NAMES, arrays):
                        if key not in data[name]:
                            data[name][key] = np.zeros((3,) + a.shape)
                        data[name][key][label] += a
    return data


def apply_negative_weights(data: dict, mode: str) -> tuple[dict, dict, dict]:
    """Returns hists, sumw2, confs for the negative-weight treatment: keep (nominal), drop (remove negative-weight
    events) or abs (use |w|). sumw2 is unaffected by the sign and is only approximate for "drop"."""
    hists, confs = data["hists"], data["confs"]
    hneg, cneg = data.get("hists_neg"), data.get("confs_neg")
    if mode == "keep":
        return hists, data.get("sumw2"), confs
    if hneg is None:
        raise ValueError(f"negative weight mode '{mode}' needs the negative-weight histograms (not in input)")
    f = 1.0 if mode == "drop" else 2.0
    return (
        {k: v - f * hneg[k] for k, v in hists.items()},
        data.get("sumw2"),
        {k: v - f * cneg[k] for k, v in confs.items()},
    )


def evaluate_all(hists: dict, sumw2: dict | None, confs: dict, n_toys: int) -> dict:
    """Evaluates all points with every class populated, adds MC stat. AUC uncertainties if sumw2 is given."""
    results = {}
    for key in tqdm(sorted(hists), desc="evaluating"):
        if np.any(hists[key].sum(axis=(1, 2)) <= 0):
            continue
        res = evaluate_point(hists[key], confs[key], sumw2[key] if sumw2 is not None else None)
        if sumw2 is not None:
            # effective number of signal events, (sum w)^2 / sum w^2, to flag points without statistics
            w, w2 = hists[key][0, 0].sum(), sumw2[key][0, 0].sum()
            res["n_eff_signal"] = float(w**2 / w2) if w2 > 0 else 0.0
        if sumw2 is not None and n_toys > 0:
            res["auc_unc"] = auc_uncertainties(hists[key], sumw2[key], confs[key], n_toys)
        results[key] = res
    return results


def save_plot_data(path: str, data: dict, results: dict, edges: np.ndarray, years: list[str], neg_weights: str):
    """Stores everything entering the plots: merged lumi-normalized score histograms (+ sum of squared weights)
    and confusion matrices (the raw inputs), plus the derived ROC curves, AUCs and AUC uncertainties."""
    keys = sorted(data["hists"])
    n = len(edges) - 1
    roc_fpr = np.full((len(keys), len(ALL_CURVES), n + 1), np.nan, dtype=np.float32)
    roc_tpr = np.full_like(roc_fpr, np.nan)
    roc_fpr_err = np.full_like(roc_fpr, np.nan)
    roc_tpr_err = np.full_like(roc_fpr, np.nan)
    auc = np.full((len(keys), len(ALL_CURVES)), np.nan)
    auc_unc = np.full_like(auc, np.nan)
    conf_norm = np.full((len(keys), 3, 3), np.nan)
    for i, key in enumerate(keys):
        if key not in results:
            continue
        res = results[key]
        for j, curve in enumerate(ALL_CURVES):
            roc_fpr[i, j], roc_tpr[i, j] = res["roc"][curve]
            if curve in res.get("roc_err", {}):
                roc_fpr_err[i, j], roc_tpr_err[i, j] = res["roc_err"][curve]
            auc[i, j] = res["auc"][curve]
            if "auc_unc" in res:
                auc_unc[i, j] = res["auc_unc"][curve]
        conf_norm[i] = res["confusion"]
    np.savez_compressed(
        path,
        # one entry per point, see "points"
        points=np.array([f"{c}__{h}__s{s}__m{m}" for c, h, s, m in keys]),
        categories=np.array([k[0] for k in keys]),
        channels=np.array([k[1] for k in keys]),  # mutau / etau / tautau / all
        spins=np.array([k[2] for k in keys]),
        masses=np.array([k[3] for k in keys]),
        # raw inputs (nominal weights), independent of --negative-weights:
        hists=np.stack([data["hists"][k] for k in keys]),  # [point, true class, score class, bin], sum of weights
        sumw2=np.stack([data["sumw2"][k] for k in keys]),  # same, sum of squared weights
        hists_neg=np.stack([data["hists_neg"][k] for k in keys]),  # same, only negative-weight events
        confusion=np.stack([data["confs"][k] for k in keys]),  # [point, true class, predicted class], weighted
        confusion_neg=np.stack([data["confs_neg"][k] for k in keys]),  # same, only negative-weight events
        # derived quantities below use the --negative-weights mode stored in "negative_weights"
        negative_weights=np.array(neg_weights),
        confusion_row_normalized=conf_norm,
        curves=np.array(ALL_CURVES),
        roc_fpr=roc_fpr,  # [point, curve, cut], NaN for points where a class is empty
        roc_tpr=roc_tpr,
        roc_fpr_err=roc_fpr_err,  # MC stat. uncertainties per cut
        roc_tpr_err=roc_tpr_err,
        auc=auc,  # [point, curve]
        auc_unc=auc_unc,  # [point, curve], MC statistical (toys)
        edges=edges,
        classes=np.array(CLASS_NAMES),
        years=np.array(list(years)),
    )


def load_plot_data(path: str) -> tuple[dict, list[str]]:
    """Returns the raw inputs in the format of load_histograms (missing arrays of older files are skipped)."""
    npz_names = {"hists": "hists", "sumw2": "sumw2", "hists_neg": "hists_neg", "confs": "confusion",
                 "confs_neg": "confusion_neg"}
    # access each array of the npz only once, every d[...] decompresses the full array again
    with np.load(path) as d:
        cats, spins, masses = d["categories"], d["spins"], d["masses"]
        chs = d["channels"] if "channels" in d.files else np.full(len(cats), ALL_CHANNELS)
        arrays = {name: d[npz] for name, npz in npz_names.items() if npz in d.files}
        years = [str(y) for y in d["years"]]
    keys = [(str(c), str(h), int(s), int(m)) for c, h, s, m in zip(cats, chs, spins, masses)]
    data = {name: {key: a[i] for i, key in enumerate(keys)} for name, a in arrays.items()}
    return data, years


def make_plots(
    results: dict,
    output_directory: str,
    lumi_label: str,
    years: list[str],
    formats: list[str],
    curves: list[str],
    plots: list[str],
    point_channels: list[str],
    breakdown_curves: list[str],
    min_signal_neff: float = 0.0,
) -> None:
    for sub in ("roc", "confusion"):
        if sub in plots:
            os.makedirs(os.path.join(output_directory, sub), exist_ok=True)
    os.makedirs(os.path.join(output_directory, "auc_vs_mass"), exist_ok=True)

    # points with too few effective signal events are left out of the AUC vs mass, breakdown and comparison plots
    # (per-point roc / confusion plots are still made, summary.json flags them)
    low_stats = {k for k, r in results.items() if r.get("n_eff_signal", np.inf) < min_signal_neff}
    shown = {k: r for k, r in results.items() if k not in low_stats}
    if low_stats:
        print(f"hiding {len(low_stats)} points with signal N_eff < {min_signal_neff:g} in AUC vs mass / comparison plots")
    aucs = {k: r["auc"] for k, r in shown.items()}
    uncs = {k: r["auc_unc"] for k, r in shown.items()} if all("auc_unc" in r for r in shown.values()) else None
    cats = [c for c in DEFAULT_CATEGORIES if any(k[0] == c for k in results)]
    cats += sorted({k[0] for k in results} - set(cats))
    chs = [c for c in [ALL_CHANNELS] + CHANNELS if any(k[1] == c for k in results)]
    spins = sorted({k[2] for k in results})

    if "roc" in plots or "confusion" in plots:
        for (cat, ch, spin, mass), res in tqdm(sorted(results.items()), desc="point plots"):
            if ch in point_channels:
                plot_point(res, spin, mass, cat, ch, lumi_label, output_directory, formats, curves, plots)

    if "summary" in plots:
        for cat in cats:
            for ch in chs:
                plot_summary(aucs, uncs, cat, ch, spins, lumi_label, output_directory, formats, curves)

    if "breakdown" in plots:
        for key in breakdown_curves:
            plot_breakdown(aucs, uncs, spins, cats, chs, key, lumi_label, output_directory, formats)

    if "comparison" in plots:
        os.makedirs(os.path.join(output_directory, "roc_comparison"), exist_ok=True)
        points = sorted({(s, m) for _, _, s, m in results})
        for key in breakdown_curves:
            for spin, mass in tqdm(points, desc=f"roc comparison {key}"):
                plot_roc_comparison(shown, spin, mass, key, cats, chs, lumi_label, output_directory, formats)

    summary = {}
    for (cat, ch, spin, mass), res in sorted(results.items()):
        entry = {
            "auc": res["auc"],
            "confusion_row_normalized": res["confusion"].tolist(),
            "confusion_weighted": res["confusion_raw"].tolist(),
        }
        if "auc_unc" in res:
            entry["auc_mc_stat_unc"] = res["auc_unc"]
        if "n_eff_signal" in res:
            entry["n_eff_signal"] = res["n_eff_signal"]
            entry["low_stats"] = (cat, ch, spin, mass) in low_stats
        summary.setdefault(cat, {}).setdefault(ch, {}).setdefault(f"spin{spin}", {})[str(mass)] = entry
    with open(os.path.join(output_directory, "summary.json"), "w") as f:
        json.dump({"classes": CLASS_NAMES, "years": list(years), "results": summary}, f, indent=2)


def main(
    output_directory: str,
    eval_directory: str = EVAL_DIRECTORY,
    years: list[str] = YEARS,
    spins: list[int] = tuple(cfg.spins),
    masses: list[int] = tuple(cfg.masses),
    categories: list[str] = DEFAULT_CATEGORIES,
    channels_: list[str] = tuple(channels),
    n_bins: int = 4000,
    cache_directory: str | None = None,
    n_parallel: int = 8,
    formats: list[str] = ("pdf",),
    curves: list[str] = tuple(HH_CURVES),
    plots: list[str] = tuple(PLOT_TYPES),
    point_channels: list[str] = (ALL_CHANNELS,),
    breakdown_curves: list[str] = ("HH_vs_bkg",),
    n_toys: int = 100,
    min_signal_neff: float = 100.0,
    negative_weights: str = "keep",
    from_plot_data: str | None = None,
) -> None:
    os.makedirs(output_directory, exist_ok=True)
    spins, masses, categories = [int(s) for s in spins], [int(m) for m in masses], list(categories)

    if from_plot_data:
        # replot only: no cache or eval files needed, optionally restricted to a subset of points
        data, years = load_plot_data(from_plot_data)
        keep = lambda k: k[0] in categories and k[2] in spins and k[3] in masses  # noqa: E731
        data = {name: {k: v for k, v in d.items() if keep(k)} for name, d in data.items()}
        if not data["hists"]:
            raise ValueError(f"no points in {from_plot_data} match the requested categories/spins/masses")
        results = evaluate_all(*apply_negative_weights(data, negative_weights), n_toys)
    else:
        if cache_directory is None:
            cache_directory = os.path.join(os.environ["TN_DATA_DIR"], "dnn_performance_cache")
        data = load_histograms(
            eval_directory, list(years), spins, masses, categories, list(channels_), n_bins, cache_directory,
            n_parallel,
        )
        results = evaluate_all(*apply_negative_weights(data, negative_weights), n_toys)
        save_plot_data(
            os.path.join(output_directory, "plot_data.npz"), data, results, score_edges(n_bins), list(years),
            negative_weights,
        )

    make_plots(
        results, output_directory, make_lumi_label(list(years)), list(years), list(formats), list(curves),
        list(plots), list(point_channels), list(breakdown_curves), min_signal_neff,
    )
    print(f"wrote plots and summary.json to {output_directory}" + ("" if from_plot_data else " (+ plot_data.npz)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--eval-directory", default=EVAL_DIRECTORY)
    parser.add_argument("--years", nargs="+", default=YEARS, choices=YEARS)
    parser.add_argument("--spins", nargs="+", type=int, default=list(cfg.spins))
    parser.add_argument("--masses", nargs="+", type=int, default=list(cfg.masses))
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES,
                        help="category names from cat_selectors.category_factory")
    parser.add_argument("--channels", nargs="+", default=CHANNELS, choices=CHANNELS, dest="channels_",
                        help="channels to process, 'all' is always their sum")
    parser.add_argument("--n-bins", type=int, default=4000, help="score histogram bins used for ROC/AUC")
    parser.add_argument("--cache-directory", default=None,
                        help="default: $TN_DATA_DIR/dnn_performance_cache")
    parser.add_argument("--n-parallel", type=int, default=8)
    parser.add_argument("--formats", nargs="+", default=["pdf"])
    parser.add_argument("--curves", nargs="+", default=HH_CURVES, choices=ALL_CURVES,
                        help="curves to draw in the ROC and AUC-vs-mass plots (default: the HH score curves, one-vs-rest curves are still computed and stored)")
    parser.add_argument("--plots", nargs="+", default=PLOT_TYPES, choices=PLOT_TYPES,
                        help="plot types to produce (default: all)")
    parser.add_argument("--point-channels", nargs="+", default=[ALL_CHANNELS], choices=[ALL_CHANNELS] + CHANNELS,
                        help="channels for which per-point ROC / confusion plots are made (default: all)")
    parser.add_argument("--breakdown-curves", nargs="+", default=["HH_vs_bkg"], choices=ALL_CURVES,
                        help="curves shown in the category / channel breakdown and ROC comparison plots")
    parser.add_argument("--min-signal-neff", type=float, default=100.0,
                        help="leave points with fewer effective signal events out of the AUC vs mass, breakdown and "
                        "comparison plots (0 to show all)")
    parser.add_argument("--n-toys", type=int, default=100,
                        help="toys for the MC stat. uncertainty of the AUCs, 0 to disable")
    parser.add_argument("--negative-weights", default="keep", choices=NEG_WEIGHT_MODES,
                        help="treatment of negative-weight events: keep (nominal), drop, or abs (use |w|)")
    parser.add_argument("--from-plot-data", default=None, metavar="PLOT_DATA_NPZ",
                        help="only redo the plots from a plot_data.npz written by a previous run "
                        "(--years/--eval-directory/--channels/--n-bins are then ignored)")
    args = parser.parse_args()
    main(**vars(args))
