#!/usr/bin/env python3
"""Build pass/fail transfer factors, ROOT templates, and Combine datacards with
systematic variations read from the 'template' histogram.

Copy of build_model.py extended with systematic uncertainties. The original is unchanged.

Model layout (same as build_model.py): one Combine channel per
(region, TvsQCD pass/fail, recoil bin), so every channel holds a single bin. For a
single-bin channel a `shape` nuisance only changes the normalization, and Combine
gives it the same asymmetric log-normal as `lnN kappa_down/kappa_up`. Each
systematic is therefore written as an asymmetric lnN column computed from the
template variations, per channel and process:

    kappa_up = yield(<syst>Up) / yield(nominal), kappa_down = yield(<syst>Down) / yield(nominal)

with the same nuisance name in every channel, so the variation is fully correlated
across regions, categories and recoil bins (and therefore enters the SR/CR transfer
factors through the per-bin rateParams).

Conventions:
  * theory weights (ISR, FSR, QCDscale, PDF, alphaS) are normalized per sample to the
    total cross-section with sumw_nominal / sumw_<var>: they change acceptance and shape only
    (signal cross-section stays in signal_norm);
  * ttagSF is split into CMS_ttag_top (top, signal: real top jets) and
    CMS_ttag_mistag (all other processes: mistagged jets);
  * QCDscale is decorrelated between processes (QCDscale_<process>);
  * sources in ERA_DECORRELATED get an era suffix;
  * the signal region is blinded by default (observation = background Asimov); pass
    --unblind-sr to use recorded SR data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cloudpickle
import hist
import lz4.frame
import numpy as np
import uproot

from common import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT,
    ensure_directories,
    load_config,
    signal_metadata,
    write_json,
)


BACKGROUND_SOURCES = OrderedDict(
    [
        ("top", ["TT", "ST"]),
        ("wjets", ["W ($\\ell\\nu$) + Jets"]),
        ("zjets", ["Z ($\\nu\\nu$) + Jets"]),
        ("zll", ["Z ($\\ell\\ell$) + Jets"]),
        ("gjets", ["G + Jets"]),
        ("diboson", ["WW", "WZ", "ZZ"]),
        ("qcd", ["QCD Multijet"]),
    ]
)
PROCESSES = ["signal", *BACKGROUND_SOURCES]
PROCESS_IDS = {"signal": 0, **{name: i + 1 for i, name in enumerate(BACKGROUND_SOURCES)}}
TF_DEFINITIONS = [
    ("z", "gcr", "zjets", "gjets"),
    ("z", "zmcr", "zjets", "zll"),
    ("z", "zecr", "zjets", "zll"),
    ("w", "wmcr", "wjets", "wjets"),
    ("w", "wecr", "wjets", "wjets"),
    ("top", "tmcr", "top", "top"),
    ("top", "tecr", "top", "top"),
]

DEFAULT_HISTOGRAM = "template"
NOMINAL = "nominal"
THEORY = {"ISR", "FSR", "QCDscale", "PDF", "alphaS"}
REAL_TOP_PROCESSES = {"top", "signal"}
# Sources whose uncertainty is (mostly) uncorrelated between eras: name gets _<era>.
ERA_DECORRELATED = {
    "JER",
    "btagSFbc_uncorrelated",
    "btagSFlight_uncorrelated",
    "ttagSF",
    "trig_met",
    "trig_e",
    "trig_pho",
}
# Nuisance groups for the per-source breakdown (matched on the source name).
SOURCE_GROUPS = OrderedDict(
    [
        ("theory", ["ISR", "FSR", "PDF", "alphaS", "QCDscale", "topptreweighting"]),
        ("jes_jer", ["JES", "JER"]),
        ("btag", [
            "btagSFbc_correlated",
            "btagSFbc_uncorrelated",
            "btagSFlight_correlated",
            "btagSFlight_uncorrelated",
        ]),
        ("toptag", ["ttagSF"]),
        ("lepton", ["ids_e", "reco_e", "trig_e", "ids_mu", "iso_mu"]),
        ("photon", ["ids_pho", "trig_pho"]),
        ("met_trigger", ["trig_met"]),
        ("pileup", ["pileup"]),
    ]
)
KAPPA_MIN = 1.0e-3
KAPPA_NEGLIGIBLE = 1.0e-4
# Systematic entries are left out (autoMCStats covers the bin) when the process is
# negligible in the channel or its nominal yield is dominated by MC statistics.
DEFAULT_MIN_PROCESS_FRACTION = 1.0e-3
DEFAULT_MAX_MC_REL_UNC = 0.5


def load_accumulator(path: Path) -> dict[str, Any]:
    with lz4.frame.open(path) as handle:
        return cloudpickle.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, help="Override the input .scaled file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT.parent / (DEFAULT_OUTPUT.name + "_shapes"))
    parser.add_argument(
        "--histogram",
        default=DEFAULT_HISTOGRAM,
        help="Histogram with region/systematic/recoil/TvsQCD axes (default: template)",
    )
    parser.add_argument(
        "--systematics",
        nargs="*",
        help="Only these sources (base names, e.g. JES ttagSF). Default: every Up/Down pair found",
    )
    parser.add_argument(
        "--exclude-systematics", nargs="*", default=[], help="Sources to leave out"
    )
    parser.add_argument(
        "--drop-flat-tf",
        action="store_true",
        help="Leave out the flat per-bin tf_z/tf_w/tf_top lnN nuisances",
    )
    parser.add_argument(
        "--min-process-fraction",
        type=float,
        default=DEFAULT_MIN_PROCESS_FRACTION,
        help="Skip systematics for a process below this fraction of the channel's total background",
    )
    parser.add_argument(
        "--max-mc-rel-unc",
        type=float,
        default=DEFAULT_MAX_MC_REL_UNC,
        help="Skip systematics for a process whose nominal relative MC uncertainty exceeds this",
    )
    parser.add_argument(
        "--unblind-sr",
        action="store_true",
        help="Use recorded data in the signal region (default: background Asimov)",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def channel_name(region: str, category: str, recoil_bin: int) -> str:
    tag = "p" if category == "pass" else "f"
    return f"{region}_{tag}_b{recoil_bin}"


def era_tag(config: dict[str, Any]) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", str(config["era"]))


# --------------------------------------------------------------------------- yields


class Rebinner:
    """Fold the fine recoil axis (with flow) into the datacard recoil bins."""

    def __init__(self, recoil_axis: Any, edges: list[float], fold_overflow: bool) -> None:
        source_edges = np.asarray(recoil_axis.edges, dtype=float)
        has_under = bool(recoil_axis.traits.underflow)
        has_over = bool(recoil_axis.traits.overflow)
        lows = list(source_edges[:-1])
        highs = list(source_edges[1:])
        if has_under:
            lows.insert(0, -np.inf)
            highs.insert(0, source_edges[0])
        if has_over:
            lows.append(source_edges[-1])
            highs.append(np.inf)
        lows_a, highs_a = np.asarray(lows), np.asarray(highs)
        self.masks = []
        n_bins = len(edges) - 1
        for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            if fold_overflow and i == n_bins - 1:
                mask = lows_a >= low - 1e-9
            else:
                mask = (lows_a >= low - 1e-9) & (highs_a <= high + 1e-9)
            self.masks.append(mask)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """values: (recoil_with_flow, category) -> (n_bins, category)."""
        return np.stack([values[mask].sum(axis=0) for mask in self.masks])


def theory_factor(sumw: dict[str, Any], sample: str, systematic: str) -> float:
    base = re.sub(r"(Up|Down)$", "", systematic)
    if base not in THEORY:
        return 1.0
    nominal = sumw.get("sumw_nominal", {}).get(sample)
    varied = sumw.get(f"sumw_{systematic}", {}).get(sample)
    if nominal and varied:
        return float(nominal / varied)
    raise SystemExit(f"Missing sumw_nominal or sumw_{systematic} for {sample}: cannot normalize {systematic}")


def sample_yields(
    histogram: Any,
    systematics: list[str],
    regions: list[str],
    rebin: Rebinner,
    sumw: dict[str, Any],
    sample: str,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """{systematic: {region: (values, variances)}} in datacard bins, shape (n_bins, n_categories).

    Regions not filled for the sample give zeros; a missing systematic falls back to nominal.
    """
    available_regions = set(histogram.axes["region"])
    available_systs = set(histogram.axes["systematic"])
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    zero = None
    for systematic in systematics:
        source_syst = systematic if systematic in available_systs else NOMINAL
        factor = theory_factor(sumw, sample, systematic) if source_syst != NOMINAL else 1.0
        out[systematic] = {}
        for region in regions:
            if region not in available_regions:
                if zero is None:
                    n_cat = len(histogram.axes[-1])
                    zero = np.zeros((len(rebin.masks), n_cat))
                out[systematic][region] = (zero, zero)
                continue
            selected = histogram[{"region": region, "systematic": source_syst}]
            values = np.asarray(selected.values(flow=True), dtype=float)
            variances_raw = selected.variances(flow=True)
            variances = (
                np.asarray(variances_raw, dtype=float)
                if variances_raw is not None
                else np.maximum(values, 0.0)
            )
            out[systematic][region] = (rebin(values) * factor, rebin(variances) * factor**2)
    return out


def add_yields(target: dict | None, other: dict) -> dict:
    if target is None:
        return {s: {r: (v.copy(), w.copy()) for r, (v, w) in regs.items()} for s, regs in other.items()}
    for systematic, regions in other.items():
        for region, (values, variances) in regions.items():
            tv, tw = target[systematic][region]
            target[systematic][region] = (tv + values, tw + variances)
    return target


# --------------------------------------------------------------------------- nuisances


def nuisance_name(source: str, process: str, era: str) -> str:
    if source == "ttagSF":
        name = "CMS_ttag_top" if process in REAL_TOP_PROCESSES else "CMS_ttag_mistag"
    elif source == "QCDscale":
        name = f"QCDscale_{process}"
    else:
        name = source
    if source in ERA_DECORRELATED:
        name = f"{name}_{era}"
    return name


def source_of(nuisance: str, era: str) -> str:
    name = nuisance[: -len(era) - 1] if nuisance.endswith(f"_{era}") else nuisance
    if name.startswith("CMS_ttag_"):
        return "ttagSF"
    if name.startswith("QCDscale_"):
        return "QCDscale"
    return name


def kappa_entry(nominal: float, up: float, down: float, record: dict[str, Any]) -> str:
    """Asymmetric lnN entry 'kd/ku', '-' if negligible or nominal not positive."""
    if nominal <= 0.0:
        return "-"
    k_up, k_down = up / nominal, down / nominal
    record["kappa_up_raw"], record["kappa_down_raw"] = k_up, k_down
    clamped = False
    if k_up < KAPPA_MIN:
        k_up, clamped = KAPPA_MIN, True
    if k_down < KAPPA_MIN:
        k_down, clamped = KAPPA_MIN, True
    record["clamped"] = clamped
    if abs(k_up - 1.0) < KAPPA_NEGLIGIBLE and abs(k_down - 1.0) < KAPPA_NEGLIGIBLE:
        return "-"
    return f"{k_down:.4f}/{k_up:.4f}"


def build_kappas(
    yields_by_process: dict[str, dict],
    sources: list[str],
    channel_index: list[tuple[str, str, int, int, str]],
    era: str,
    channel_totals: dict[str, float],
    min_fraction: float,
    max_mc_rel_unc: float,
) -> tuple[dict[str, dict[tuple[str, str], str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """{nuisance: {(channel, process): entry}}, one validation row per entry, and the skipped
    low-statistics (channel, process) pairs."""
    kappas: dict[str, dict[tuple[str, str], str]] = OrderedDict()
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for process, yields in yields_by_process.items():
        for channel, region, cat_index, recoil_bin, _category in channel_index:
            nominal_v, nominal_w = yields[NOMINAL][region]
            nominal = float(nominal_v[recoil_bin, cat_index])
            if nominal <= 0.0:
                continue
            fraction = nominal / channel_totals[channel] if channel_totals[channel] > 0 else 0.0
            mc_rel = math.sqrt(max(float(nominal_w[recoil_bin, cat_index]), 0.0)) / nominal
            if fraction < min_fraction or mc_rel > max_mc_rel_unc:
                skipped.append(
                    {"channel": channel, "process": process, "nominal": nominal,
                     "fraction_of_background": fraction, "mc_rel_unc": mc_rel}
                )
    skip_set = {(r["channel"], r["process"]) for r in skipped}
    for source in sources:
        for process, yields in yields_by_process.items():
            name = nuisance_name(source, process, era)
            for channel, region, cat_index, recoil_bin, _category in channel_index:
                if (channel, process) in skip_set:
                    continue
                nominal_v, nominal_w = yields[NOMINAL][region]
                nominal = float(nominal_v[recoil_bin, cat_index])
                up = float(yields[f"{source}Up"][region][0][recoil_bin, cat_index])
                down = float(yields[f"{source}Down"][region][0][recoil_bin, cat_index])
                record: dict[str, Any] = {
                    "nuisance": name,
                    "source": source,
                    "channel": channel,
                    "process": process,
                    "nominal": nominal,
                    "mc_rel_unc": (
                        math.sqrt(max(float(nominal_w[recoil_bin, cat_index]), 0.0)) / nominal
                        if nominal > 0
                        else None
                    ),
                }
                entry = kappa_entry(nominal, up, down, record)
                if entry == "-":
                    continue
                kappas.setdefault(name, {})[(channel, process)] = entry
                record["entry"] = entry
                rows.append(record)
    return kappas, rows, skipped


# --------------------------------------------------------------------------- datacard


def make_weight_histogram(value: float, variance: float) -> hist.Hist:
    output = hist.Hist(
        hist.axis.Regular(1, 0.0, 1.0, name="count"),
        storage=hist.storage.Weight(),
    )
    view = output.view()
    view.value[...] = max(value, 1e-6)
    view.variance[...] = max(variance, 1e-12)
    return output


def nuisance_line(
    name: str,
    kind: str,
    columns: list[tuple[str, str]],
    selector: Any,
) -> str:
    entries = [selector(channel, process) for channel, process in columns]
    return f"{name:<34} {kind:<6} " + " ".join(entries)


def build_datacard(
    *,
    path: Path,
    signal: dict[str, Any],
    channels: list[str],
    config: dict[str, Any],
    background_kappas: dict[str, dict[tuple[str, str], str]],
    signal_kappas: dict[str, dict[tuple[str, str], str]],
    flat_tf: bool,
) -> None:
    era = era_tag(config)
    lumi_nuisance_name = f"lumi_{era}"
    columns = [(channel, process) for channel in channels for process in PROCESSES]
    template_relpath = "../templates/templates.root"
    lines = [
        f"imax {len(channels)}",
        f"jmax {len(BACKGROUND_SOURCES)}",
        "kmax *",
        "------------",
        (
            f"shapes signal * {template_relpath} "
            f"$CHANNEL/{signal['template_name']}"
        ),
        (
            f"shapes * * {template_relpath} "
            "$CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC"
        ),
        "------------",
        "bin " + " ".join(channels),
        "observation " + " ".join(["-1"] * len(channels)),
        "------------",
        "bin " + " ".join(channel for channel, _ in columns),
        "process " + " ".join(process for _, process in columns),
        "process " + " ".join(str(PROCESS_IDS[process]) for _, process in columns),
        "rate " + " ".join(["-1"] * len(columns)),
        "------------",
    ]

    nuisances = config["nuisances"]
    lines.append(
        nuisance_line(
            lumi_nuisance_name,
            "lnN",
            columns,
            lambda _c, p: (
                f"{nuisances[lumi_nuisance_name]:.3f}"
                if p in {"signal", "diboson", "qcd"}
                else "-"
            ),
        )
    )
    for name, process in [("signal_norm", "signal"), ("diboson_norm", "diboson"), ("qcd_norm", "qcd")]:
        lines.append(
            nuisance_line(
                name,
                "lnN",
                columns,
                lambda _c, p, n=name, target=process: f"{nuisances[n]:.3f}" if p == target else "-",
            )
        )

    tf_nuisance_names: list[str] = []
    recoil_edges = config["recoil_edges_gev"]
    if flat_tf:
        for category in config["top_categories"]:
            tag = "p" if category == "pass" else "f"
            for recoil_bin in range(len(recoil_edges) - 1):
                sr_channel = channel_name("sr", category, recoil_bin)
                for family, process in [("z", "zjets"), ("w", "wjets"), ("top", "top")]:
                    nuisance_name_ = f"tf_{family}_{tag}_b{recoil_bin}"
                    tf_nuisance_names.append(nuisance_name_)
                    value = nuisances[f"tf_{family}"]
                    lines.append(
                        nuisance_line(
                            nuisance_name_,
                            "lnN",
                            columns,
                            lambda c, p, target_c=sr_channel, target_p=process, v=value: (
                                f"{v:.3f}" if c == target_c and p == target_p else "-"
                            ),
                        )
                    )

    # systematic variations (asymmetric lnN, equivalent to single-bin shapes)
    syst_names = list(OrderedDict.fromkeys([*background_kappas, *signal_kappas]))
    for name in syst_names:
        bkg = background_kappas.get(name, {})
        sig = signal_kappas.get(name, {})
        lines.append(
            nuisance_line(
                name,
                "lnN",
                columns,
                lambda c, p, b=bkg, s=sig: (s if p == "signal" else b).get((c, p), "-"),
            )
        )

    lines.append("------------")
    for category in config["top_categories"]:
        tag = "p" if category == "pass" else "f"
        for recoil_bin in range(len(recoil_edges) - 1):
            relevant_channels = [
                channel_name(region, category, recoil_bin)
                for region in config["regions"]
            ]
            parameter_targets = {
                f"z_norm_{tag}_b{recoil_bin}": ["zjets", "zll", "gjets"],
                f"w_norm_{tag}_b{recoil_bin}": ["wjets"],
                f"top_norm_{tag}_b{recoil_bin}": ["top"],
            }
            for parameter, processes in parameter_targets.items():
                for channel in relevant_channels:
                    for process in processes:
                        lines.append(
                            f"{parameter:<34} rateParam {channel} {process} 1.0 [0,5]"
                        )

    threshold = int(config["auto_mc_stats_threshold"])
    lines.append(f"* autoMCStats {threshold}")
    lines.append(
        f"normalization group = {lumi_nuisance_name} signal_norm diboson_norm qcd_norm"
    )
    if tf_nuisance_names:
        lines.append("transfer group = " + " ".join(tf_nuisance_names))
    grouped: dict[str, list[str]] = OrderedDict((g, []) for g in SOURCE_GROUPS)
    for name in syst_names:
        source = source_of(name, era)
        for group, members in SOURCE_GROUPS.items():
            if source in members:
                grouped[group].append(name)
    for group, names in grouped.items():
        if names:
            lines.append(f"{group} group = " + " ".join(names))
    if syst_names:
        lines.append("systematics group = " + " ".join(syst_names))
    lines.append("")
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- main


def discover_sources(histogram: Any) -> list[str]:
    names = set(histogram.axes["systematic"])
    return sorted(
        name[:-2] for name in names if name.endswith("Up") and f"{name[:-2]}Down" in names
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.input is not None:
        input_path = args.input.expanduser().resolve()
    else:
        configured_input = Path(config["input"]).expanduser()
        input_path = (
            configured_input.resolve()
            if configured_input.is_absolute()
            else (args.config.expanduser().resolve().parent / configured_input).resolve()
        )
    if not input_path.is_file():
        raise SystemExit(f"Input file does not exist: {input_path}")
    output = args.output.resolve()
    template_dir = output / "templates"
    datacard_dir = output / "datacards"
    validation_dir = output / "validation"
    ensure_directories([template_dir, datacard_dir, validation_dir])

    era = era_tag(config)
    accumulator = load_accumulator(input_path)
    histogram_name = args.histogram
    background_histograms = accumulator["bkg"][histogram_name]
    signal_histograms = accumulator["sig"][histogram_name]
    data_histograms = accumulator["data"][histogram_name]
    regions = list(config["regions"])
    data_availability_by_region = {
        region: (
            config["data_streams"][region] in data_histograms
            and region in list(data_histograms[config["data_streams"][region]].axes["region"])
        )
        for region in regions
    }
    blinded_regions = [] if args.unblind_sr else ["sr"]
    signals = sorted(
        (signal_metadata(name) for name in signal_histograms),
        key=lambda item: (item["mphi"], item["mchi"]),
    )

    # systematic sources: Up/Down pairs present in every background sample
    source_sets = [set(discover_sources(h)) for h in background_histograms.values()]
    sources = sorted(set.union(*source_sets))
    if args.systematics:
        unknown = set(args.systematics) - set(sources)
        if unknown:
            raise SystemExit(f"Unknown systematics: {sorted(unknown)}; available: {sources}")
        sources = [s for s in sources if s in args.systematics]
    sources = [s for s in sources if s not in set(args.exclude_systematics)]
    variations = [NOMINAL, *[f"{s}{d}" for s in sources for d in ("Up", "Down")]]

    edges = [float(value) for value in config["recoil_edges_gev"]]
    fold_overflow = bool(config["fold_recoil_overflow"])
    any_hist = next(iter(background_histograms.values()))
    rebin = Rebinner(any_hist.axes["recoil"], edges, fold_overflow)
    categories = dict(config["top_categories"])

    # ---- yields per process for every variation
    bkg_sumw = accumulator["bkg"]
    process_yields: dict[str, dict] = OrderedDict()
    for process, samples in BACKGROUND_SOURCES.items():
        total = None
        for sample in samples:
            total = add_yields(
                total,
                sample_yields(background_histograms[sample], variations, regions, rebin, bkg_sumw, sample),
            )
        process_yields[process] = total

    sig_sumw = accumulator["sig"]
    signal_process_yields: dict[str, dict] = OrderedDict()
    for signal in signals:
        name = str(signal["source_name"])
        signal_process_yields[name] = sample_yields(
            signal_histograms[name], variations, regions, rebin, sig_sumw, name
        )

    channels: list[str] = []
    channel_index: list[tuple[str, str, int, int, str]] = []
    for category, category_index in categories.items():
        for recoil_bin in range(len(edges) - 1):
            for region in regions:
                channel = channel_name(region, category, recoil_bin)
                channels.append(channel)
                channel_index.append((channel, region, category_index, recoil_bin, category))

    # ---- nominal yields, data and validation table
    yields: dict[str, dict[str, tuple[float, float]]] = {}
    validation_rows: list[dict[str, Any]] = []
    for channel, region, category_index, recoil_bin, category in channel_index:
        low, high = edges[recoil_bin], edges[recoil_bin + 1]
        channel_yields: dict[str, tuple[float, float]] = {}
        for process in BACKGROUND_SOURCES:
            v, w = process_yields[process][NOMINAL][region]
            channel_yields[process] = (float(v[recoil_bin, category_index]), max(float(w[recoil_bin, category_index]), 0.0))
        if data_availability_by_region[region] and region not in blinded_regions:
            data_hist = data_histograms[config["data_streams"][region]]
            selected = data_hist[{"region": region, "systematic": NOMINAL}]
            data_v = rebin(np.asarray(selected.values(flow=True), dtype=float))
            channel_yields["data_obs"] = (float(data_v[recoil_bin, category_index]), 0.0)
        else:
            asimov_yield = sum(channel_yields[process][0] for process in BACKGROUND_SOURCES)
            channel_yields["data_obs"] = (max(asimov_yield, 0.0), 0.0)
        yields[channel] = channel_yields
        for process, (value, variance) in channel_yields.items():
            validation_rows.append(
                {
                    "channel": channel,
                    "region": region,
                    "top_category": category,
                    "recoil_low_gev": low,
                    "recoil_high_gev": high,
                    "process": process,
                    "yield": value,
                    "mc_variance": variance,
                }
            )

    signal_yields: dict[str, dict[str, tuple[float, float]]] = {}
    for signal in signals:
        source_name = str(signal["source_name"])
        signal_yields[source_name] = {}
        for channel, region, category_index, recoil_bin, category in channel_index:
            v, w = signal_process_yields[source_name][NOMINAL][region]
            value_variance = (float(v[recoil_bin, category_index]), max(float(w[recoil_bin, category_index]), 0.0))
            signal_yields[source_name][channel] = value_variance
            validation_rows.append(
                {
                    "channel": channel,
                    "region": region,
                    "top_category": category,
                    "recoil_low_gev": edges[recoil_bin],
                    "recoil_high_gev": edges[recoil_bin + 1],
                    "process": signal["template_name"],
                    "yield": value_variance[0],
                    "mc_variance": value_variance[1],
                }
            )

    # ---- systematic kappas
    channel_totals = {
        channel: sum(yields[channel][process][0] for process in BACKGROUND_SOURCES)
        for channel in channels
    }
    kappa_options = dict(
        channel_totals=channel_totals,
        min_fraction=args.min_process_fraction,
        max_mc_rel_unc=args.max_mc_rel_unc,
    )
    background_kappas, kappa_rows, skipped_low_stat = build_kappas(
        process_yields, sources, channel_index, era, **kappa_options
    )
    signal_kappas_by_point: dict[str, dict] = {}
    benchmark = str(config["benchmark_signal"])
    for signal in signals:
        name = str(signal["source_name"])
        kappas, rows, skipped = build_kappas(
            {"signal": signal_process_yields[name]}, sources, channel_index, era, **kappa_options
        )
        signal_kappas_by_point[name] = kappas
        if name == benchmark:
            kappa_rows.extend(rows)
            skipped_low_stat.extend(skipped)

    # ---- templates (nominal only: systematics live in the datacard as lnN)
    template_path = template_dir / "templates.root"
    clipped: list[dict[str, Any]] = []
    with uproot.recreate(template_path) as root_file:
        for channel in channels:
            data_value = max(0.0, yields[channel]["data_obs"][0])
            root_file[f"{channel}/data_obs"] = (
                np.asarray([data_value], dtype=np.float64),
                np.asarray([0.0, 1.0], dtype=np.float64),
            )
            for process in BACKGROUND_SOURCES:
                value, variance = yields[channel][process]
                if value <= 0.0:
                    clipped.append({"channel": channel, "process": process, "original": value})
                root_file[f"{channel}/{process}"] = make_weight_histogram(value, variance)
            for signal in signals:
                value, variance = signal_yields[str(signal["source_name"])][channel]
                if value <= 0.0:
                    clipped.append(
                        {"channel": channel, "process": signal["template_name"], "original": value}
                    )
                root_file[f"{channel}/{signal['template_name']}"] = make_weight_histogram(value, variance)

    # ---- transfer factors (nominal, as in build_model.py)
    flat_tf = not args.drop_flat_tf
    transfer_rows: list[dict[str, Any]] = []
    for category in categories:
        for recoil_bin, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            sr_channel = channel_name("sr", category, recoil_bin)
            for family, control_region, numerator_process, denominator_process in TF_DEFINITIONS:
                control_channel = channel_name(control_region, category, recoil_bin)
                numerator, numerator_var = yields[sr_channel][numerator_process]
                denominator, denominator_var = yields[control_channel][denominator_process]
                if numerator > 0.0 and denominator > 0.0:
                    transfer_factor = numerator / denominator
                    relative_var = numerator_var / numerator**2 + denominator_var / denominator**2
                    mcstat = transfer_factor * math.sqrt(max(relative_var, 0.0))
                else:
                    transfer_factor = None
                    mcstat = None
                transfer_rows.append(
                    {
                        "family": family,
                        "top_category": category,
                        "recoil_bin": recoil_bin,
                        "recoil_low_gev": low,
                        "recoil_high_gev": high,
                        "signal_region": "sr",
                        "control_region": control_region,
                        "numerator_process": numerator_process,
                        "denominator_process": denominator_process,
                        "numerator_yield": numerator,
                        "denominator_yield": denominator,
                        "transfer_factor": transfer_factor,
                        "mcstat_uncertainty": mcstat,
                        "assigned_relative_systematic": (
                            float(config["nuisances"][f"tf_{family}"]) - 1.0 if flat_tf else 0.0
                        ),
                    }
                )

    transfer_json = output / "transfer_factors.json"
    transfer_csv = output / "transfer_factors.csv"
    write_json(transfer_json, transfer_rows)
    with transfer_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(transfer_rows[0]))
        writer.writeheader()
        writer.writerows(transfer_rows)

    validation_csv = validation_dir / "yields.csv"
    with validation_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(validation_rows[0]))
        writer.writeheader()
        writer.writerows(validation_rows)
    write_json(validation_dir / "clipped_bins.json", clipped)

    kappa_fields = [
        "nuisance", "source", "channel", "process", "nominal", "mc_rel_unc",
        "kappa_down_raw", "kappa_up_raw", "clamped", "entry",
    ]
    with (validation_dir / "systematic_kappas.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=kappa_fields)
        writer.writeheader()
        writer.writerows(kappa_rows)
    large = [
        r for r in kappa_rows
        if r["clamped"] or max(abs(math.log(max(r["kappa_up_raw"], KAPPA_MIN))),
                               abs(math.log(max(r["kappa_down_raw"], KAPPA_MIN)))) > math.log(1.5)
    ]
    write_json(validation_dir / "large_kappas.json", large)
    write_json(validation_dir / "skipped_low_stat.json", skipped_low_stat)

    # ---- datacards
    total_background_sr = sum(
        value
        for channel, process_yields_ in yields.items()
        if channel.startswith("sr_")
        for process, (value, _variance) in process_yields_.items()
        if process in BACKGROUND_SOURCES
    )
    manifest_signals: list[dict[str, Any]] = []
    expected_card_names: set[str] = set()
    for signal in signals:
        source_name = str(signal["source_name"])
        card_name = f"datacard_{signal['label']}.txt"
        expected_card_names.add(card_name)
        card_path = datacard_dir / card_name
        build_datacard(
            path=card_path,
            signal=signal,
            channels=channels,
            config=config,
            background_kappas=background_kappas,
            signal_kappas=signal_kappas_by_point[source_name],
            flat_tf=flat_tf,
        )
        sr_signal = sum(
            value
            for channel, (value, _variance) in signal_yields[source_name].items()
            if channel.startswith("sr_")
        )
        approximate_rmax = (
            max(10.0, 50.0 * math.sqrt(max(total_background_sr, 1.0)) / sr_signal)
            if sr_signal > 0.0
            else 1.0e7
        )
        manifest_signals.append(
            {
                **signal,
                "datacard": str(card_path.relative_to(output)),
                "sr_signal_yield": sr_signal,
                "recommended_rmax": min(1.0e7, approximate_rmax),
            }
        )

    for stale_card in datacard_dir.glob("datacard_*.txt"):
        if stale_card.name not in expected_card_names:
            stale_card.unlink()

    syst_nuisances = sorted(set(background_kappas) | {n for k in signal_kappas_by_point.values() for n in k})
    manifest = {
        "analysis": config["analysis"],
        "era": config["era"],
        "luminosity_fb": float(config["luminosity_fb"]),
        "input": str(input_path),
        "input_sha256": file_sha256(input_path),
        "histogram": histogram_name,
        "recoil_edges_gev": edges,
        "fold_recoil_overflow": fold_overflow,
        "channels": channels,
        "processes": PROCESSES,
        "template": str(template_path.relative_to(output)),
        "transfer_factors": str(transfer_json.relative_to(output)),
        "benchmark_signal": config["benchmark_signal"],
        "data_available_by_region": data_availability_by_region,
        "observation_mode_by_region": {
            region: (
                "recorded_data"
                if data_availability_by_region[region] and region not in blinded_regions
                else "background_asimov"
            )
            for region in regions
        },
        "systematic_sources": sources,
        "systematic_nuisances": syst_nuisances,
        "flat_transfer_factor_nuisances": flat_tf,
        "systematics_skip_rule": {
            "min_process_fraction": args.min_process_fraction,
            "max_mc_rel_unc": args.max_mc_rel_unc,
        },
        "signals": manifest_signals,
        "model_scope": (
            f"{config['era']} model with pass/fail categories, per-bin control-region rate "
            "parameters, MC statistical uncertainties, assigned normalization nuisances, "
            + ("flat transfer-factor nuisances, " if flat_tf else "")
            + f"and {len(sources)} systematic sources from the '{histogram_name}' histogram "
            "as per-channel asymmetric lnN (single-bin shapes); theory normalized to the "
            "total cross-section via sumw."
        ),
    }
    write_json(output / "manifest.json", manifest)

    print(f"Built {len(channels)} channels and {len(signals)} signal datacards")
    print(f"Systematic sources ({len(sources)}): {' '.join(sources)}")
    print(f"Systematic nuisances ({len(syst_nuisances)}): {' '.join(syst_nuisances)}")
    print(f"Observation: {manifest['observation_mode_by_region']}")
    print(f"Flat TF nuisances: {flat_tf}; kappas > 1.5 or clamped: {len(large)} (validation/large_kappas.json)")
    print(
        f"Low-statistics (channel, process) pairs without systematics: {len(skipped_low_stat)} "
        "(backgrounds + benchmark signal, validation/skipped_low_stat.json)"
    )
    print(f"Templates: {template_path}")
    print(f"Manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
