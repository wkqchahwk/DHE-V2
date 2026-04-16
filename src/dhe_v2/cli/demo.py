from __future__ import annotations

from array import array
import math

from ..core.config import DHEConfig, ESNConfig, SchedulerConfig
from ..runtime.scheduler import DHEEngine


def generate_sequence(length: int, input_dim: int):
    base = [2.0 * math.pi * index / max(1, input_dim - 1) for index in range(input_dim)]
    for tick in range(length):
        signal = array("f", (math.sin(value + tick * 0.25) for value in base))
        modulation = 0.15 * math.cos(tick * 0.5)
        for index in range(0, input_dim, 7):
            signal[index] += modulation

        if tick % 9 == 0:
            for index in range(0, input_dim, 11):
                signal[index] = 0.0

        if tick % 13 == 0:
            for index in range(5, input_dim, 13):
                signal[index] += 0.4

        yield signal


def main() -> None:
    config = DHEConfig(
        esn=ESNConfig(input_dim=2048, reservoir_dim=96),
        scheduler=SchedulerConfig(phase_buckets=4),
    )
    engine = DHEEngine(config)
    sequence = generate_sequence(length=24, input_dim=config.encoder.input_dim)

    print("DHE-v2 MVP demo")
    print(f"clusters={len(config.clusters)} sdr_size={config.encoder.sdr_size} active_bits={config.encoder.active_bits}")
    print("-" * 72)

    for tick, dense_input in enumerate(sequence):
        metrics = engine.step(dense_input, tick)
        print(
            f"tick={metrics.tick:02d} phase={metrics.phase_tag} "
            f"active={metrics.active_bits:02d} clusters={metrics.active_clusters:02d} "
            f"workspace={metrics.workspace_bits:02d} "
            f"surprise={metrics.surprise_mean:.3f} replay={metrics.replay_size:02d}"
        )
        if metrics.auto_sleep_triggered:
            print(f"  notice={metrics.sleep_notification}")

    replay = engine.replay_summary()
    print("-" * 72)
    print(
        f"replay_events={int(replay['events'])} "
        f"mean_surprise={replay['mean_surprise']:.3f}"
    )


if __name__ == "__main__":
    main()
