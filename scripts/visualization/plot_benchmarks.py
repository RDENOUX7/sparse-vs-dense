
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_csv(path: Path) -> list[dict[str, str]]:
    """Load experimental results from a CSV file."""
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def plot_performance(
    results: list[dict[str, str]],
    output_path: Path,
) -> None:
    """Plot dense and CSR execution times according to matrix density."""
    fig, ax = plt.subplots(figsize=(10, 7))

    sizes = sorted({int(row["size"]) for row in results})

    for size in sizes:
        size_results = [
            row for row in results
            if int(row["size"]) == size
        ]

        densities = [
            float(row["real_density"]) * 100
            for row in size_results
        ]

        dense_times = [
            float(row["dense_time_s"]) * 1000
            for row in size_results
        ]

        csr_times = [
            float(row["csr_time_s"]) * 1000
            for row in size_results
        ]

        ax.plot(
            densities,
            dense_times,
            marker="o",
            label=f"Dense {size} × {size}",
        )

        ax.plot(
            densities,
            csr_times,
            marker="s",
            linestyle="--",
            label=f"CSR {size} × {size}",
        )

    ax.set_title("Temps de multiplication matrice-vecteur")
    ax.set_xlabel("Densité de la matrice (%)")
    ax.set_ylabel("Temps d'exécution (ms)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)



def plot_memory(
    results: list[dict[str, str]],
    output_path: Path,
) -> None:
    """Plot memory usage of dense and sparse formats."""
    sizes = sorted({int(row["size"]) for row in results})

    formats = {
        "dense_bytes": "Dense",
        "coo_bytes": "COO",
        "csr_bytes": "CSR",
        "csc_bytes": "CSC",
    }

    fig = plt.figure(figsize=(18, 6))

    for index, size in enumerate(sizes):
        ax = fig.add_subplot(1, len(sizes), index + 1)

        size_results = [
            row for row in results
            if int(row["size"]) == size
        ]

        densities = [
            float(row["real_density"]) * 100
            for row in size_results
        ]

        for column, label in formats.items():
            memory_mib = [
                int(row[column]) / (1024**2)
                for row in size_results
            ]

            ax.plot(
                densities,
                memory_mib,
                marker="o",
                label=label,
            )

        ax.set_title(f"Matrice {size} × {size}")
        ax.set_xlabel("Densité (%)")
        ax.set_ylabel("Mémoire (MiB)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle("Mémoire utilisée selon la densité", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    output_directory = Path("docs/figures")
    output_directory.mkdir(parents=True, exist_ok=True)

    performance_results = load_csv(
        Path("data/processed/benchmark_performance.csv")
    )

    plot_performance(
        performance_results,
        output_directory / "benchmark_performance.png",
    )

    memory_results = load_csv(
        Path("data/processed/benchmark_memory.csv")
    )

    plot_memory(
        memory_results,
        output_directory / "benchmark_memory.png",
    )

    print("Graphique des performances et de la mémoire enregistrés.")
