"""Regenerate the README charts and caption metrics from original examples."""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from numlab.interpolation import barycentric
from numlab.low_rank import svd_approximation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
MARKER = "<!-- generated:results -->"
TEAL = "#007c74"
RUST = "#b45236"
INK = "#192c45"


def experiments():
    result = subprocess.run(
        ["octave-cli", "--quiet", "--eval", "addpath('scripts'); octave_metrics"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    raw = dict((line.split()[0], line.split()[1:]) for line in result.stdout.splitlines())
    data = {
        "root": {
            "tolerance": float(raw["tolerance"][0]),
            **{k: list(map(float, raw[k])) for k in ("bisection", "newton")},
        },
        "ode": {
            "steps": list(map(int, raw["steps"])),
            **{k: list(map(float, raw[k])) for k in ("euler", "rk4")},
        },
    }
    ode = data["ode"]
    h = 1 / np.asarray(ode["steps"])
    for method in ("euler", "rk4"):
        ode[f"{method}_order"] = float(np.polyfit(np.log(h), np.log(ode[method]), 1)[0])

    probe = np.linspace(-1, 1, 3001)

    def signal(x):
        return np.exp(-12 * (x - 0.21) ** 2) + 0.12 * np.cos(6 * x)

    counts = [7, 11, 15, 19, 23]
    errors = {"uniform": [], "chebyshev": []}
    for n in counts:
        grids = (np.linspace(-1, 1, n), np.cos(np.pi * (np.arange(n) + 0.5) / n))
        for name, nodes in zip(errors, grids):
            errors[name].append(float(np.max(np.abs(
                barycentric(nodes, signal(nodes), probe) - signal(probe),
            ))))
    data["interpolation"] = {"nodes": counts, **errors}

    y, x = np.mgrid[-1:1:90j, -1:1:130j]
    image = (
        np.exp(-9 * (y - 0.36 * np.sin(4 * x)) ** 2) * (0.7 + 0.3 * np.cos(5 * x))
        + 0.7 * np.exp(-22 * ((y + 0.5 - 0.35 * x) ** 2 + (x - 0.3) ** 2))
        + 0.09 * np.cos(44 * x * y) * np.exp(-2 * (x**2 + y**2))
    )
    ranks = [1, 2, 4, 6, 10, 16, 24]
    reconstructions = {rank: svd_approximation(image, rank) for rank in ranks}
    data["svd"] = {
        "ranks": ranks,
        "errors": [float(np.linalg.norm(image - reconstructions[r]) / np.linalg.norm(image))
                   for r in ranks],
    }
    return data, image, reconstructions[10]


def chart(title, xlabel, ylabel, *, logx=False, logy=True):
    fig, ax = plt.subplots(figsize=(8.6, 4.1), layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(color="#e0e7ee")
    ax.spines[["right", "top"]].set_visible(False)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=240, facecolor="white")
    plt.close(fig)


def plot(data, image, reconstruction):
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK,
    })
    fig, ax = chart("A bracket keeps both root solvers on track", "Function evaluations in trace",
                    "Absolute residual")
    root = data["root"]
    for key, label, color in (("bisection", "Bisection", TEAL), ("newton", "Safeguarded Newton", RUST)):
        values = root[key]
        ax.plot(np.arange(1, len(values) + 1), np.maximum(values, np.finfo(float).eps),
                ".-", label=label, color=color)
    ax.axhline(root["tolerance"], color="#63748a", ls=":", label="Residual tolerance")
    ax.legend(frameon=False)
    save(fig, "root-convergence")

    fig, ax = chart("RK4 error falls faster as the time step shrinks", "Step size",
                    "Endpoint error (2-norm)", logx=True)
    ode = data["ode"]
    h = 1 / np.asarray(ode["steps"])
    ax.plot(h, ode["euler"], "o-", color=TEAL, label=f"Euler · slope {ode['euler_order']:.2f}")
    ax.plot(h, ode["rk4"], "s-", color=RUST, label=f"RK4 · slope {ode['rk4_order']:.2f}")
    ax.legend(frameon=False)
    save(fig, "ode-convergence")

    fig, ax = chart("Node placement changes interpolation error", "Number of nodes",
                    "Maximum absolute grid error")
    inter = data["interpolation"]
    ax.plot(inter["nodes"], inter["uniform"], "o-", color=RUST, label="Uniform")
    ax.plot(inter["nodes"], inter["chebyshev"], "s-", color=TEAL, label="Chebyshev")
    ax.set_xticks(inter["nodes"])
    ax.legend(frameon=False)
    save(fig, "interpolation-error")

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1.25]})
    fig.suptitle("Low-rank SVD preserves the broad features of a synthetic field",
                 color=INK, weight="bold", fontsize=15)
    for ax, field, name in zip(axes[:2], (image, reconstruction), ("Synthetic field", "Rank 10")):
        ax.imshow(field, cmap="cividis", vmin=image.min(), vmax=image.max())
        ax.set_title(name, fontsize=11)
        ax.set_axis_off()
    ax = axes[2]
    ax.plot(data["svd"]["ranks"], np.array(data["svd"]["errors"]) * 100, "o-", color=TEAL)
    ax.set(xlabel="Rank", ylabel="Relative error (%)", yscale="log")
    ax.set_axisbelow(True)
    ax.grid(color="#e0e7ee")
    ax.spines[["right", "top"]].set_visible(False)
    save(fig, "svd-reconstruction")


def captions(data):
    root, ode, inter, svd = (data[k] for k in ("root", "ode", "interpolation", "svd"))
    return [
        ("root-convergence", "Residual traces for two bracketed root solvers",
         f"For the synthetic root problem, safeguarded Newton took {len(root['newton'])} "
         f"trace steps versus {len(root['bisection'])} for bisection at an absolute residual "
         f"tolerance of {root['tolerance']:.0e}. Endpoint checks are not included in these counts."),
        ("ode-convergence", "Endpoint errors for Euler and RK4",
         f"Against the analytic endpoint of a planar rotation, fitted log–log slopes were "
         f"{ode['euler_order']:.2f} for Euler and {ode['rk4_order']:.2f} for RK4."),
        ("interpolation-error", "Maximum grid error by node placement",
         f"At {inter['nodes'][-1]} nodes on the synthetic signal, maximum grid error was "
         f"{inter['uniform'][-1]:.2e} for uniform and {inter['chebyshev'][-1]:.2e} for Chebyshev nodes."),
        ("svd-reconstruction", "Synthetic field, rank-ten approximation and reconstruction error",
         f"Rank 10 retained the main structure with "
         f"{100 * svd['errors'][svd['ranks'].index(10)]:.2f}% relative Frobenius error."),
    ]


def update_readme(data, check):
    path = ROOT / "README.md"
    intro = path.read_text(encoding="utf-8").split(MARKER)[0].rstrip()
    blocks = [intro, MARKER, "## Convergence and approximation"]
    for file, alt, text in captions(data):
        blocks.extend([f"![{alt}](docs/figures/{file}.png)", text])
    expected = "\n\n".join(blocks) + "\n"
    metrics = OUT / "metrics.json"
    if check:
        if path.read_text(encoding="utf-8") != expected:
            raise SystemExit("README captions do not match the regenerated metrics")
        pairs = [(json.loads(metrics.read_text()), data)]
        while pairs:
            saved, current = pairs.pop()
            if isinstance(current, dict):
                if saved.keys() != current.keys():
                    raise SystemExit("Metric keys changed")
                pairs.extend((saved[k], v) for k, v in current.items())
            elif not np.allclose(saved, current, rtol=1e-7, atol=1e-13):
                raise SystemExit("Checked-in plot metrics do not match regeneration")
        print("README captions: 4 figures checked against regenerated metrics; 0 mismatches.")
    else:
        path.write_text(expected, encoding="utf-8")
        metrics.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the captions without rewriting")
    args = parser.parse_args()
    matplotlib.use("Agg")
    data, image, reconstruction = experiments()
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
        plot(data, image, reconstruction)
    update_readme(data, args.check)


if __name__ == "__main__":
    main()
