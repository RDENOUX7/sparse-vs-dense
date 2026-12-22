import csv
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import cast

import numpy as np
from scipy.sparse import csr_matrix

from sparse_vs_dense.csr_implementation import (
    csr_matvec,
    csr_matvec_vectorized,
)


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, int | float]],
) -> None:
    """Write experimental results to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_sparse_matrix(
    size: int,
    density: float,
    seed: int = 42,
) -> tuple[np.ndarray, csr_matrix]:
    """Generate a reproducible sparse matrix and its CSR representation."""
    if size <= 0:
        raise ValueError("Matrix size must be positive.")

    if not 0.0 <= density <= 1.0:
        raise ValueError("Density must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    dense_matrix = rng.random((size, size))
    mask = rng.random((size, size)) < density

    dense_matrix *= mask

    sparse_matrix = csr_matrix(dense_matrix)

    return dense_matrix, sparse_matrix


def measure_sparse_memory(
    sparse_matrix: csr_matrix,
) -> dict[str, int]:
    """Measure the memory used by sparse matrix data arrays.

    Args:
        sparse_matrix: Sparse matrix in CSR format.

    Returns:
        Memory usage in bytes for COO, CSR and CSC formats.
    """
    coo = sparse_matrix.tocoo()
    csr = sparse_matrix.tocsr()
    csc = sparse_matrix.tocsc()

    return {
        "coo": int(
            coo.data.nbytes
            + coo.row.nbytes
            + coo.col.nbytes
        ),
        "csr": int(
            csr.data.nbytes
            + csr.indices.nbytes
            + csr.indptr.nbytes
        ),
        "csc": int(
            csc.data.nbytes
            + csc.indices.nbytes
            + csc.indptr.nbytes
        ),
    }


def compare_memory_usage(
    dense_matrix: np.ndarray,
    sparse_matrix: csr_matrix,
) -> dict[str, int]:
    """Compare memory usage of dense and sparse matrix formats.

    Args:
        dense_matrix: Dense matrix.
        sparse_matrix: Sparse matrix in CSR format.

    Returns:
        Memory usage in bytes for all four formats.
    """
    sparse_memory = measure_sparse_memory(sparse_matrix)

    return {
        "dense": int(dense_matrix.nbytes),
        **sparse_memory,
    }


def run_memory_experiment() -> list[dict[str, int | float]]:
    """Compare memory usage across matrix sizes and densities."""
    sizes = [500, 1000, 2000]
    densities = [0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0]

    results: list[dict[str, int | float]] = []

    print("\nMemory usage comparison")
    print(
        f"{'Size':>8} "
        f"{'Density':>10} "
        f"{'Dense (MiB)':>14} "
        f"{'COO (MiB)':>12} "
        f"{'CSR (MiB)':>12} "
        f"{'CSC (MiB)':>12}"
    )

    for size in sizes:
        for density in densities:
            dense_matrix, sparse_matrix = generate_sparse_matrix(
                size,
                density,
            )

            memory = compare_memory_usage(
                dense_matrix,
                sparse_matrix,
            )

            real_density = sparse_matrix.nnz / dense_matrix.size

            results.append(
                {
                    "size": size,
                    "real_density": real_density,
                    "dense_bytes": memory["dense"],
                    "coo_bytes": memory["coo"],
                    "csr_bytes": memory["csr"],
                    "csc_bytes": memory["csc"],
                }
            )

            mib = 1024**2

            print(
                f"{size:>8} "
                f"{real_density:>9.2%} "
                f"{memory['dense'] / mib:>14.3f} "
                f"{memory['coo'] / mib:>12.3f} "
                f"{memory['csr'] / mib:>12.3f} "
                f"{memory['csc'] / mib:>12.3f}"
            )

    return results


def benchmark_function(
    function: Callable[[], object],
    warmup: int = 3,
    repetitions: int = 10,
) -> float:
    """Measure a function execution time and return its median in seconds."""
    if warmup < 0:
        raise ValueError("Warmup must be non-negative.")

    if repetitions <= 0:
        raise ValueError("Repetitions must be positive.")

    for _ in range(warmup):
        function()

    execution_times: list[float] = []

    for _ in range(repetitions):
        start = perf_counter()
        function()
        end = perf_counter()

        execution_times.append(end - start)

    return median(execution_times)


def benchmark_csr(
    dense_matrix: np.ndarray,
    sparse_matrix: csr_matrix,
    seed: int = 123,
) -> dict[str, float]:
    """Compare Python, NumPy and SciPy CSR matrix-vector multiplication."""
    rng = np.random.default_rng(seed)
    vector = np.array(
    	[rng.random() for _ in range(dense_matrix.shape[1])],
    	dtype=float,
    )

    data = sparse_matrix.data.tolist()
    indices = sparse_matrix.indices.tolist()
    indptr = sparse_matrix.indptr.tolist()
    vector_list = [float(value) for value in vector]

    def python_function() -> list[float]:
    	return csr_matvec(data, indices, indptr, vector_list)


    def numpy_function() -> list[float]:
    	return csr_matvec_vectorized(data, indices, indptr, vector_list)


    def scipy_function() -> np.ndarray:
    	return np.asarray(sparse_matrix.dot(vector)).ravel()

    def dense_function() -> np.ndarray:
    	return cast(np.ndarray, dense_matrix @ vector)

    expected = dense_matrix @ vector

    python_result = python_function()
    numpy_result = numpy_function()
    scipy_result = scipy_function()
    dense_result = dense_function()

    if not np.allclose(python_result, expected, atol=1e-12):
        raise AssertionError("Python implementation gives incorrect results.")

    if not np.allclose(numpy_result, expected, atol=1e-12):
        raise AssertionError("NumPy implementation gives incorrect results.")

    if not np.allclose(scipy_result, expected, atol=1e-12):
        raise AssertionError("SciPy implementation gives incorrect results.")

    if not np.allclose(dense_result, expected, atol=1e-12):
    	raise AssertionError("Dense implementation gives incorrect results.")

    return {
	"dense": benchmark_function(dense_function),
        "python": benchmark_function(python_function),
        "numpy": benchmark_function(numpy_function),
        "scipy": benchmark_function(scipy_function),
    }


def benchmark_dense_vs_scipy(
    dense_matrix: np.ndarray,
    sparse_matrix: csr_matrix,
    seed: int = 123,
) -> dict[str, float]:
    """Compare dense and SciPy CSR matrix-vector multiplication."""
    rng = np.random.default_rng(seed)

    vector = np.array(
        [rng.random() for _ in range(dense_matrix.shape[1])],
        dtype=float,
    )

    def dense_function() -> np.ndarray:
        return cast(np.ndarray, dense_matrix @ vector)

    def scipy_function() -> np.ndarray:
        return cast(np.ndarray, sparse_matrix.dot(vector))

    expected = dense_function()

    if not np.allclose(scipy_function(), expected, atol=1e-12):
        raise AssertionError("Dense and SciPy results do not match.")

    for _ in range(5):
    	dense_function()
    	scipy_function()

    dense_times: list[float] = []
    scipy_times: list[float] = []

    for repetition in range(50):
    	if repetition % 2 == 0:
        	start = perf_counter()
        	dense_function()
        	dense_times.append(perf_counter() - start)

        	start = perf_counter()
        	scipy_function()
        	scipy_times.append(perf_counter() - start)
    	else:
        	start = perf_counter()
        	scipy_function()
        	scipy_times.append(perf_counter() - start)

        	start = perf_counter()
        	dense_function()
        	dense_times.append(perf_counter() - start)

    return {
    	"dense": median(dense_times),
    	"scipy": median(scipy_times),
    }


if __name__ == "__main__":
    sizes = [500, 1000, 2000]
    densities = [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22]

    performance_results: list[dict[str, int | float]] = []

    print("=" * 75)
    print("BENCHMARK : DENSE VS CSR SCIPY SELON LA DENSITE")
    print("=" * 75)

    for size in sizes:
        print(f"\n{'=' * 75}")
        print(f"MATRICES {size} x {size}")
        print("=" * 75)

        for density in densities:
            dense, sparse = generate_sparse_matrix(size, density)

            timings = benchmark_dense_vs_scipy(dense, sparse)
            real_density = sparse.nnz / dense.size

            performance_results.append(
                {
                    "size": size,
                    "real_density": real_density,
                    "dense_time_s": timings["dense"],
                    "csr_time_s": timings["scipy"],
                }
            )

            print(
                f"Densité : {real_density:6.2%} | "
                f"NNZ : {sparse.nnz:8d} | "
                f"Dense : {timings['dense'] * 1000:9.4f} ms | "
                f"CSR : {timings['scipy'] * 1000:9.4f} ms"
            )

    write_csv(
        Path("data/processed/benchmark_performance.csv"),
        [
            "size",
            "real_density",
            "dense_time_s",
            "csr_time_s",
        ],
        performance_results,
    )

    print(
        "\nRésultats temporels enregistrés dans "
        "data/processed/benchmark_performance.csv"
    )

    # Deuxième expérience : comparaison de la mémoire
    memory_results = run_memory_experiment()

    write_csv(
        Path("data/processed/benchmark_memory.csv"),
        [
            "size",
            "real_density",
            "dense_bytes",
            "coo_bytes",
            "csr_bytes",
            "csc_bytes",
        ],
        memory_results,
    )

    print(
        "\nRésultats mémoire enregistrés dans "
        "data/processed/benchmark_memory.csv"
    )
