"""Produce one comparison table for an extended Gaussian sigma sweep."""

from __future__ import annotations

import numpy as np

from core import figure_layout, study_layout
from corrections.dead_time import dtcf_densite_empreinte as line
from corrections.dead_time.analyze_sigma_candidates import analyze_cycle, lookup_key
from corrections.dead_time.audit_density_dtcf_fov import aligned_table, fmt, fmt_gap
from corrections.dead_time.compare_density_methods import DECIMAL

import matplotlib.pyplot as plt


SIGMAS_CM = (2.5, 5, 7.5, 10, 12, 13, 14, 14.5, 15, 15.5, 16, 17, 18, 20, 22.5, 25, 27.5, 30)
CANDIDATES = {f"gaussienne_{sigma:g}": sigma for sigma in SIGMAS_CM}
HEADER = ("σ (cm)", "FOV 1", "FOV 2", "FOV 3", "Moyenne des FOV", "Crop entier", "Après CTAC")


def summarize(fields: list[dict], totals: list[dict]) -> tuple[np.ndarray, int]:
    """Compare every width on the same acquisitions with usable CTAC."""
    usable = {lookup_key(r) for r in totals if r["methode"] == "siemens"
              and np.isfinite(r["gain_activite_pct"])}
    if not usable:
        raise ValueError("Aucune acquisition avec Siemens et CTAC exploitables.")
    results = []
    for method in CANDIDATES:
        fov_errors = []
        for i in (1, 2, 3):
            records = {lookup_key(r): r["ecart_vs_siemens_origine_pp"] for r in fields
                       if r["methode"] == method and r["fov"] == i and lookup_key(r) in usable}
            if records.keys() != usable or not np.isfinite(list(records.values())).all():
                raise ValueError(f"FOV {i} incomplet : {method}")
            fov_errors.append(float(np.mean(np.abs(list(records.values())))))
        total = {lookup_key(r): r for r in totals if r["methode"] == method and lookup_key(r) in usable}
        if total.keys() != usable:
            raise ValueError(f"Total incomplet : {method}")
        crop_errors = [r["ecart_gain_comptes_vs_siemens_pp"] for r in total.values()]
        ctac_errors = [r["ecart_gain_activite_vs_siemens_pp"] for r in total.values()]
        if not np.isfinite([crop_errors, ctac_errors]).all():
            raise ValueError(f"Gains non finis : {method}")
        results.append([*fov_errors, np.mean(fov_errors), np.mean(np.abs(crop_errors)),
                        np.mean(np.abs(ctac_errors))])
    return np.asarray(results), len(usable)


def plot_sweep(results: np.ndarray, out) -> None:
    """Show regional and whole-crop errors on a shared vertical scale."""
    fig, (regional, total) = plt.subplots(1, 2, sharey=True, figsize=(11.5, 4.9), layout="constrained")
    styles = (("#0072B2", "-", "o"), ("#D55E00", "--", "s"), ("#009E73", "-.", "^"))
    for ax, title, columns in (
        (regional, "Écart par FOV", range(3)),
        (total, "Écart moyen et sur le crop entier", range(3, 6)),
    ):
        for j, (color, ls, marker) in zip(columns, styles, strict=True):
            values = results[:, j]
            label = HEADER[j + 1]
            if ax is total:
                i = int(np.argmin(values))
                sigma = f"{SIGMAS_CM[i]:g}".replace(".", ",")
                label = f"{label}, min. à {sigma} cm"
            ax.plot(SIGMAS_CM, values, color=color, linestyle=ls, marker=marker,
                    linewidth=1.9, markersize=4.6, markerfacecolor="white",
                    markeredgewidth=1.2, label=label)
        ax.set_title(title, fontsize=16, fontweight="bold")
        ax.set_xlabel("σ (cm)", fontsize=15)
        ax.set_xticks([2.5, 5, 10, 15, 20, 25, 30])
        ax.set_xlim(1.7, 30.8)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(DECIMAL)
        ax.yaxis.set_major_formatter(DECIMAL)
        ax.tick_params(labelsize=12)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(loc="upper right", frameon=False, fontsize=11)
    regional.set_ylabel("Écart absolu moyen (points de %)", fontsize=15)
    fig.suptitle("Écart à Siemens selon la largeur gaussienne", fontsize=21, fontweight="bold")
    line._save(fig, out)


def main() -> None:
    fields, totals, qc = [], [], []
    for dataset in study_layout.discover_cycles():
        records, fov, total = analyze_cycle(dataset, qc, candidates=CANDIDATES)
        fields.extend(fov)
        totals.extend(total)
        print(f"{dataset.patient} {dataset.cycle} : {len(records)} acquisitions appariées", flush=True)
    results, n = summarize(fields, totals)
    text = [
        "# Variation de σ et accord avec Siemens",
        "",
        f"{len(SIGMAS_CM)} valeurs de σ, de {fmt(SIGMAS_CM[0], 1)} à {SIGMAS_CM[-1]} cm. "
        f"Même ensemble de {n} acquisitions appariées pour toutes les colonnes.",
        "",
        "Toutes les cellules numériques sauf σ sont des écarts absolus moyens à Siemens, "
        "en points de pourcentage (pt %). Plus petit = accord plus proche.",
        "",
    ]
    table = [HEADER, *((f"{sigma:g}".replace(".", ","), *(fmt_gap(x) for x in metrics))
                       for sigma, metrics in zip(SIGMAS_CM, results, strict=True))]
    text.extend(aligned_table(table))
    text.extend(["", "Minimum parmi les valeurs testées :", ""])
    for j, label in enumerate(HEADER[4:], start=3):
        i = int(np.argmin(results[:, j]))
        text.append(f"- {label} : σ = {str(SIGMAS_CM[i]).replace('.', ',')} cm, "
                    f"écart de {fmt(results[i, j], 3)} point.")
    text.extend([
        "",
        "Par FOV, référence au DTCF Siemens d’origine, avec partage des rangées en chevauchement.",
        "Sur le crop entier et après CTAC, référence à la carte Siemens appliquée sur le même crop.",
        "La dernière colonne compare les gains relatifs d’activité entre méthodes, avec une carte CTAC identique.",
        "Ce tableau mesure un accord avec Siemens, pas une validation physique de σ.",
        "",
    ])
    if qc:
        text.extend(["Acquisitions non retenues :", "", *(f"- {msg}" for msg in qc), ""])
    out = figure_layout.analysis_dir(line.__file__) / "comparaison_methodes" / "shared"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tableau_variation_sigma_2p5_a_30_cm.md"
    path.write_text("\n".join(text), encoding="utf-8")
    print(path, flush=True)
    plot = out / "ecart_a_siemens_en_fonction_de_sigma.png"
    plot_sweep(results, plot)
    print(plot, flush=True)


if __name__ == "__main__":
    main()
