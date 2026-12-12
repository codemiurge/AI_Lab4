from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt

DATA = np.array(
    [
        [-11, 15],
        [3, -15],
        [3, -13],
        [3, -13],
        [12, -12],
        [21, -6],
        [12, -9],
        [-10, 18],
        [-9, 18],
        [-9, -12],
        [5, -12],
        [-8, 19],
        [11, -12],
        [20, -4],
        [-7, -14],
        [-7, 17],
        [14, -8],
        [14, -9],
        [19, -6],
    ],
    dtype=float,
)

N_CLUSTERS = 4
RANDOM_STATE = 2
INITIAL_LEARNING_RATE = 0.6
LEARNING_RATE_DECAY = 0.97
MIN_LEARNING_RATE = 0.015
FATIGUE_PENALTY = 0.06
FATIGUE_DECAY = 0.90
MAX_EPOCHS = 1000
STABLE_EPOCHS_REQUIRED = 10
WEIGHT_CHANGE_TOLERANCE = 0.03
TIMING_REPEATS = 20


def normalize_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Невозможно нормировать нулевой вектор.")
    return vectors / norms


def assign_clusters(data, weights):
    distances = np.sum((data[:, None, :] - weights[None, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1)


def train_wta(data, use_fatigue):
    rng = np.random.default_rng(RANDOM_STATE)
    initial_weights = normalize_rows(rng.uniform(-1.0, 1.0, size=(N_CLUSTERS, data.shape[1])))
    weights = initial_weights.copy()
    fatigue = np.zeros(N_CLUSTERS, dtype=float)
    previous_labels = None
    stable_epochs = 0
    start_time = time.perf_counter()

    for epoch in range(MAX_EPOCHS):
        learning_rate = max(
            MIN_LEARNING_RATE,
            INITIAL_LEARNING_RATE * (LEARNING_RATE_DECAY ** epoch),
        )
        max_weight_change = 0.0

        for object_index in rng.permutation(len(data)):
            sample = data[object_index]
            distances = np.sum((weights - sample) ** 2, axis=1)

            if use_fatigue:
                winner = int(np.argmin(distances + FATIGUE_PENALTY * fatigue))
            else:
                winner = int(np.argmin(distances))

            old_weight = weights[winner].copy()
            updated_weight = old_weight + learning_rate * (sample - old_weight)
            updated_weight /= np.linalg.norm(updated_weight)
            weights[winner] = updated_weight
            max_weight_change = max(
                max_weight_change,
                float(np.linalg.norm(updated_weight - old_weight)),
            )

            if use_fatigue:
                fatigue *= FATIGUE_DECAY
                fatigue[winner] += 1.0

        labels = assign_clusters(data, weights)

        if previous_labels is not None and np.array_equal(labels, previous_labels):
            stable_epochs += 1
        else:
            stable_epochs = 0

        previous_labels = labels.copy()

        if (
            epoch >= 20
            and stable_epochs >= STABLE_EPOCHS_REQUIRED
            and max_weight_change < WEIGHT_CHANGE_TOLERANCE
        ):
            break

    elapsed = time.perf_counter() - start_time
    return {
        "initial_weights": initial_weights,
        "weights": weights,
        "labels": assign_clusters(data, weights),
        "epochs": epoch + 1,
        "elapsed": elapsed,
        "fatigue": fatigue,
    }


def measure_average_time(data, use_fatigue):
    measurements = []
    first_result = None

    for _ in range(TIMING_REPEATS):
        result = train_wta(data, use_fatigue)
        measurements.append(result["elapsed"])
        if first_result is None:
            first_result = result

    first_result["average_elapsed"] = float(np.mean(measurements))
    first_result["time_std"] = float(np.std(measurements))
    return first_result


def calculate_scaled_weights(data, labels, weights):
    centroids = np.zeros((N_CLUSTERS, data.shape[1]), dtype=float)
    scaled_weights = np.zeros_like(weights)
    scale_coefficients = np.zeros(N_CLUSTERS, dtype=float)

    for neuron_index in range(N_CLUSTERS):
        cluster_points = data[labels == neuron_index]
        if len(cluster_points) == 0:
            raise RuntimeError(f"Нейрон {neuron_index + 1} не выиграл ни одного соревнования.")

        centroid = cluster_points.mean(axis=0)
        weight = weights[neuron_index]
        coefficient = float(np.dot(centroid, weight) / np.dot(weight, weight))

        centroids[neuron_index] = centroid
        scale_coefficients[neuron_index] = coefficient
        scaled_weights[neuron_index] = coefficient * weight

    return centroids, scaled_weights, scale_coefficients


def save_and_show(fig, output_path):
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def print_training_result(title, result, data):
    print(f"\n{title}")
    print(f"Число циклов обучения: {result['epochs']}")
    print(f"Среднее время обучения ({TIMING_REPEATS} запусков): {result['average_elapsed'] * 1000:.3f} мс")
    print("Итоговые нормированные веса:")
    for neuron_index, weight in enumerate(result["weights"], start=1):
        print(
            f"  Нейрон {neuron_index}: "
            f"({weight[0]: .6f}, {weight[1]: .6f}), "
            f"норма = {np.linalg.norm(weight):.6f}"
        )

    print("Состав кластеров:")
    for neuron_index in range(N_CLUSTERS):
        object_indices = np.flatnonzero(result["labels"] == neuron_index) + 1
        print(
            f"  Нейрон {neuron_index + 1}: {len(object_indices)} объектов, "
            f"номера строк {object_indices.tolist()}"
        )


def plot_original_data(data, output_dir):
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(data[:, 0], data[:, 1], s=65, label="Объекты")

    for index, (x_value, y_value) in enumerate(data, start=1):
        ax.annotate(str(index), (x_value, y_value), xytext=(5, 5), textcoords="offset points", fontsize=9)

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_title("Вариант 8. Исходные данные и предварительная оценка: 4 кластера")
    ax.set_xlabel("Признак x₁")
    ax.set_ylabel("Признак x₂")
    ax.grid(True, alpha=0.35)
    ax.legend()
    save_and_show(fig, output_dir / "01_original_data.png")


def plot_normalized_data(data_normalized, classical, fatigue, output_dir):
    fig, ax = plt.subplots(figsize=(9, 7))
    labels = fatigue["labels"]

    for cluster_index in range(N_CLUSTERS):
        points = data_normalized[labels == cluster_index]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=65,
            label=f"Кластер {cluster_index + 1}",
        )

    for index, (x_value, y_value) in enumerate(data_normalized, start=1):
        ax.annotate(str(index), (x_value, y_value), xytext=(4, 4), textcoords="offset points", fontsize=8)

    angles = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(angles), np.sin(angles), linestyle="--", linewidth=0.8, label="Единичная окружность")

    for neuron_index, weight in enumerate(classical["weights"], start=1):
        ax.scatter(
            weight[0],
            weight[1],
            marker="X",
            s=170,
            facecolors="none",
            linewidths=2,
            label=f"WTA, нейрон {neuron_index}",
        )

    for neuron_index, weight in enumerate(fatigue["weights"], start=1):
        ax.scatter(
            weight[0],
            weight[1],
            marker="+",
            s=180,
            linewidths=2.5,
            label=f"Утомляемость, нейрон {neuron_index}",
        )

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("Нормированные объекты и веса выходных нейронов")
    ax.set_xlabel("Нормированный признак x₁")
    ax.set_ylabel("Нормированный признак x₂")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7, ncol=2)
    save_and_show(fig, output_dir / "02_normalized_data_and_weights.png")


def plot_scaled_weights(data, labels, classical, fatigue, output_dir):
    classical_centroids, classical_scaled, _ = calculate_scaled_weights(
        data,
        classical["labels"],
        classical["weights"],
    )
    fatigue_centroids, fatigue_scaled, _ = calculate_scaled_weights(
        data,
        fatigue["labels"],
        fatigue["weights"],
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    for cluster_index in range(N_CLUSTERS):
        points = data[labels == cluster_index]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=65,
            label=f"Кластер {cluster_index + 1}",
        )

    for cluster_index, centroid in enumerate(fatigue_centroids, start=1):
        ax.scatter(
            centroid[0],
            centroid[1],
            marker="D",
            s=90,
            facecolors="none",
            linewidths=2,
            label=f"Центр кластера {cluster_index}",
        )

    for neuron_index, weight in enumerate(classical_scaled, start=1):
        ax.scatter(
            weight[0],
            weight[1],
            marker="X",
            s=170,
            facecolors="none",
            linewidths=2,
            label=f"Масштабированный WTA {neuron_index}",
        )

    for neuron_index, weight in enumerate(fatigue_scaled, start=1):
        ax.scatter(
            weight[0],
            weight[1],
            marker="+",
            s=190,
            linewidths=2.5,
            label=f"Масштабированный нейрон {neuron_index}",
        )
        ax.annotate(
            f"N{neuron_index}",
            (weight[0], weight[1]),
            xytext=(5, -12),
            textcoords="offset points",
            fontsize=9,
        )
        ax.annotate(
            "",
            xy=weight,
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "linewidth": 0.8, "alpha": 0.55},
        )

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_title("Исходные объекты, центры кластеров и масштабированные веса")
    ax.set_xlabel("Признак x₁")
    ax.set_ylabel("Признак x₂")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7, ncol=2)
    save_and_show(fig, output_dir / "03_scaled_weights_on_original_data.png")

    return fatigue_centroids, fatigue_scaled


def plot_training_times(classical, fatigue, output_dir):
    names = ["Классический WTA", "WTA с утомляемостью"]
    times_ms = [classical["average_elapsed"] * 1000, fatigue["average_elapsed"] * 1000]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, times_ms)
    ax.set_title(f"Среднее время обучения ({TIMING_REPEATS} повторений)")
    ax.set_ylabel("Время, мс")
    ax.grid(axis="y", alpha=0.35)

    for bar, value in zip(bars, times_ms):
        ax.annotate(
            f"{value:.3f} мс",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )

    save_and_show(fig, output_dir / "04_training_time_comparison.png")


def main():
    output_dir = Path(__file__).resolve().parent / "results_variant8"
    output_dir.mkdir(parents=True, exist_ok=True)

    data_normalized = normalize_rows(DATA)

    print("Лабораторная работа 4. Самоорганизующиеся карты Кохонена")
    print("Вариант 8")
    print(f"Количество объектов: {len(DATA)}")
    print(f"Количество выходных нейронов: {N_CLUSTERS}")
    print("Начальное значение коэффициента обучения: 0.6")
    print("Закон уменьшения коэффициента: eta = max(0.015, 0.6 * 0.97^epoch)")
    print("\nНормированные входные векторы:")
    for index, vector in enumerate(data_normalized, start=1):
        print(f"  Объект {index:2d}: ({vector[0]: .6f}, {vector[1]: .6f})")

    classical = measure_average_time(data_normalized, use_fatigue=False)
    fatigue = measure_average_time(data_normalized, use_fatigue=True)

    print("\nНачальные случайные веса (нормы всех векторов равны 1):")
    for neuron_index, weight in enumerate(classical["initial_weights"], start=1):
        print(f"  Нейрон {neuron_index}: ({weight[0]: .6f}, {weight[1]: .6f})")

    print_training_result("Классический алгоритм «Победитель забирает всё»", classical, data_normalized)
    print_training_result("Алгоритм с механизмом утомляемости", fatigue, data_normalized)

    if np.array_equal(classical["labels"], fatigue["labels"]):
        print("\nОба алгоритма получили одинаковое разбиение объектов на кластеры.")
    else:
        print("\nРазбиения алгоритмов отличаются; на графиках показаны их собственные веса.")

    fatigue_centroids, fatigue_scaled = plot_scaled_weights(
        DATA,
        fatigue["labels"],
        classical,
        fatigue,
        output_dir,
    )

    print("\nМасштабирование весов для алгоритма с утомляемостью:")
    print("alpha = (centroid · weight) / (weight · weight)")
    print("scaled_weight = alpha * weight")
    for neuron_index in range(N_CLUSTERS):
        print(
            f"  Нейрон {neuron_index + 1}: "
            f"центр = ({fatigue_centroids[neuron_index, 0]: .6f}, {fatigue_centroids[neuron_index, 1]: .6f}), "
            f"масштабированный вес = ({fatigue_scaled[neuron_index, 0]: .6f}, "
            f"{fatigue_scaled[neuron_index, 1]: .6f})"
        )

    print("\nСравнение времени:")
    print(
        f"  Классический WTA: {classical['average_elapsed'] * 1000:.3f} мс, "
        f"{classical['epochs']} циклов"
    )
    print(
        f"  С утомляемостью: {fatigue['average_elapsed'] * 1000:.3f} мс, "
        f"{fatigue['epochs']} циклов"
    )

    plot_original_data(DATA, output_dir)
    plot_normalized_data(data_normalized, classical, fatigue, output_dir)
    plot_training_times(classical, fatigue, output_dir)

    print(f"\nГрафики сохранены в папку: {output_dir}")


if __name__ == "__main__":
    main()
