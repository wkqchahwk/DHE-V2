import unittest

from dhe_v2.runtime.answering_stack import AnsweringStack
from dhe_v2.core.config import ClusterConfig, DHEConfig
from dhe_v2.datasets.data import iter_training_records, validate_dataset
from dhe_v2.cli.colab_run import run_colab_pipeline
from dhe_v2.cli.demo import generate_sequence
from dhe_v2.adapters.encoder import DenseToSDREncoder
from dhe_v2.memory.hippocampus import HippocampusBuffer
from dhe_v2.runtime.scheduler import DHEEngine
from dhe_v2.adapters.text_adapter import build_text_adapter
from dhe_v2.core.types import ReplayEvent
from dhe_v2.memory.white_matter import WhiteMatterESN


class DHESmokeTest(unittest.TestCase):
    def test_demo_loop_runs_and_stores_replay(self) -> None:
        config = DHEConfig()
        engine = DHEEngine(config)
        sequence = generate_sequence(length=5, input_dim=config.encoder.input_dim)

        metrics = [engine.step(item, tick) for tick, item in enumerate(sequence)]

        self.assertEqual(len(metrics), 5)
        self.assertEqual(metrics[-1].replay_size, 5)
        self.assertEqual(metrics[-1].active_bits, config.encoder.active_bits)
        self.assertGreaterEqual(metrics[-1].active_clusters, 1)
        self.assertLessEqual(metrics[-1].active_clusters, len(config.clusters))
        self.assertGreaterEqual(metrics[-1].workspace_bits, 0)
        self.assertLessEqual(metrics[-1].workspace_bits, config.encoder.sdr_size)

    def test_scheduler_skips_dormant_clusters(self) -> None:
        config = DHEConfig()
        config.scheduler.min_active_clusters = 1
        config.scheduler.dormant_recheck_interval = 1000
        engine = DHEEngine(config)
        dense = [0.0] * config.encoder.input_dim
        dense[3] = 1.0
        dense[9] = 0.5

        first = engine.step(dense, 0)
        second = engine.step(dense, 1)

        self.assertGreaterEqual(first.active_clusters, 1)
        self.assertGreaterEqual(second.active_clusters, 1)
        self.assertLess(second.active_clusters, len(config.clusters))

    def test_dataset_workspace_validates_and_loads(self) -> None:
        summary = validate_dataset("data\\inbox")
        records = list(iter_training_records("data\\inbox"))

        self.assertEqual(summary.errors, 0)
        self.assertGreaterEqual(summary.files_scanned, 3)
        self.assertGreater(len(records), 0)
        self.assertTrue(any(record.record_type == "qa" for record in records))
        self.assertTrue(any(record.record_type == "textbook" for record in records))

    def test_text_adapter_builds_supported_backend(self) -> None:
        config = DHEConfig()

        adapter = build_text_adapter(config)

        self.assertIn(adapter.backend_name, {"llama32", "hashed"})
        self.assertEqual(adapter.output_dim, config.encoder.input_dim)
        self.assertEqual(len(adapter.encode("thalamic workspace memory")), config.encoder.input_dim)

    def test_encoder_sparse_threshold_keeps_sdr_shape(self) -> None:
        config = DHEConfig()
        config.encoder.sparse_input_threshold = 0.1
        encoder = DenseToSDREncoder(config.encoder)
        dense = [0.0] * config.encoder.input_dim
        dense[2] = 1.0
        dense[15] = 0.5
        dense[31] = 0.09

        encoded = encoder.encode(dense)

        self.assertEqual(len(encoded), config.encoder.active_bits)
        self.assertEqual(tuple(sorted(encoded)), encoded)

    def test_encoder_numpy_backend_matches_python_backend(self) -> None:
        config_numpy = DHEConfig()
        config_numpy.encoder.backend = "numpy"
        config_numpy.encoder.sparse_input_threshold = 0.1
        config_python = DHEConfig()
        config_python.encoder.backend = "python"
        config_python.encoder.sparse_input_threshold = 0.1

        encoder_numpy = DenseToSDREncoder(config_numpy.encoder)
        encoder_python = DenseToSDREncoder(config_python.encoder)
        dense = [0.0] * config_numpy.encoder.input_dim
        dense[1] = 1.0
        dense[7] = -0.75
        dense[31] = 0.2

        self.assertEqual(encoder_numpy.encode(dense), encoder_python.encode(dense))

    def test_esn_numpy_backend_matches_python_backend(self) -> None:
        config_numpy = DHEConfig()
        config_numpy.esn.backend = "numpy"
        config_numpy.esn.reservoir_dim = 32
        config_numpy.esn.recurrent_fan_in = 8
        config_python = DHEConfig()
        config_python.esn.backend = "python"
        config_python.esn.reservoir_dim = 32
        config_python.esn.recurrent_fan_in = 8

        esn_numpy = WhiteMatterESN(config_numpy.esn)
        esn_python = WhiteMatterESN(config_python.esn)
        active = (2, 8, 15, 31)

        norm_numpy = esn_numpy.step(active)
        norm_python = esn_python.step(active)

        self.assertAlmostEqual(norm_numpy, norm_python, places=5)

    def test_hippocampus_pattern_separation_and_completion(self) -> None:
        hippocampus = HippocampusBuffer(DHEConfig().hippocampus)
        prediction_bundle = {0: (10, 20, 30), 1: (20, 30, 40)}

        for tick in range(4):
            hippocampus.store(
                ReplayEvent(
                    tick=tick,
                    phase_tag=tick % 4,
                    input_sdr=(10, 20, 30, 40),
                    workspace_sdr=(100, 110),
                    reservoir_norm=1.0,
                    surprise_mean=0.2,
                    completed_sdr=(10, 20, 30, 40),
                ),
                cluster_predictions=prediction_bundle,
            )

        hippocampus.store(
            ReplayEvent(
                tick=10,
                phase_tag=2,
                input_sdr=(10, 20, 30, 41),
                workspace_sdr=(120, 130),
                reservoir_norm=1.0,
                surprise_mean=0.3,
                completed_sdr=(10, 20, 30, 41),
            ),
            cluster_predictions={0: (10, 20, 41)},
        )

        completion = hippocampus.complete_pattern(
            cue_sdr=(10, 20),
            workspace_sdr=(100,),
            cluster_predictions=prediction_bundle,
            target_bits=4,
        )

        self.assertIsNotNone(completion.matched_clone_id)
        self.assertEqual(len(completion.completed_sdr), 4)
        self.assertTrue(30 in completion.completed_sdr or 40 in completion.completed_sdr)
        self.assertGreaterEqual(len(completion.recalled_pattern_ids), 1)

    def test_hippocampus_index_survives_capacity_eviction(self) -> None:
        config = DHEConfig()
        config.hippocampus.capacity = 3
        config.hippocampus.indexed_recent_events = 2
        hippocampus = HippocampusBuffer(config.hippocampus)

        for tick in range(5):
            hippocampus.store(
                ReplayEvent(
                    tick=tick,
                    phase_tag=tick % 4,
                    input_sdr=(tick, tick + 1, tick + 2),
                    workspace_sdr=(100 + tick,),
                    reservoir_norm=1.0,
                    surprise_mean=0.1,
                    completed_sdr=(tick, tick + 1, tick + 2),
                ),
                cluster_predictions={0: (tick, tick + 1)},
            )

        completion = hippocampus.complete_pattern(
            cue_sdr=(4, 5),
            workspace_sdr=(104,),
            cluster_predictions={0: (4, 5, 6)},
            target_bits=3,
        )

        self.assertEqual(len(hippocampus.buffer), 3)
        self.assertEqual(len(hippocampus.event_lookup), 3)
        self.assertEqual(len(completion.completed_sdr), 3)

    def test_hippocampus_bit_posting_index_recalls_without_anchor_match(self) -> None:
        config = DHEConfig()
        config.hippocampus.indexed_recent_events = 0
        config.hippocampus.observation_anchor_bits = 3
        config.hippocampus.input_posting_bits = 4
        config.hippocampus.candidate_pool_size = 8
        hippocampus = HippocampusBuffer(config.hippocampus)

        hippocampus.store(
            ReplayEvent(
                tick=0,
                phase_tag=0,
                input_sdr=(1, 2, 3, 88),
                workspace_sdr=(200,),
                reservoir_norm=1.0,
                surprise_mean=0.1,
                completed_sdr=(1, 2, 3, 88),
            ),
            cluster_predictions={0: (1, 2, 3, 88)},
        )
        hippocampus.store(
            ReplayEvent(
                tick=1,
                phase_tag=1,
                input_sdr=(50, 51, 52, 99),
                workspace_sdr=(201,),
                reservoir_norm=1.0,
                surprise_mean=0.1,
                completed_sdr=(50, 51, 52, 99),
            ),
            cluster_predictions={0: (50, 51, 52, 99)},
        )

        completion = hippocampus.complete_pattern(
            cue_sdr=(99, 70),
            workspace_sdr=(),
            cluster_predictions={0: (99, 50, 51)},
            target_bits=4,
        )

        self.assertIn(99, completion.completed_sdr)
        self.assertTrue(50 in completion.completed_sdr or 51 in completion.completed_sdr)
        self.assertGreaterEqual(len(completion.source_event_ticks), 1)

    def test_sleep_cycle_reinforces_transition_mass(self) -> None:
        config = DHEConfig()
        engine = DHEEngine(config)
        sequence = generate_sequence(length=8, input_dim=config.encoder.input_dim)

        for tick, dense_input in enumerate(sequence):
            engine.step(dense_input, tick)

        before_mass = sum(cluster.transition_mass() for cluster in engine.clusters)
        sleep_metrics = engine.sleep_cycle()
        after_mass = sum(cluster.transition_mass() for cluster in engine.clusters)

        self.assertGreaterEqual(sleep_metrics.replay_sequences, 1)
        self.assertGreaterEqual(sleep_metrics.replay_transitions, 1)
        self.assertGreater(after_mass, before_mass)
        self.assertGreaterEqual(sleep_metrics.strengthened_edges, 1)

    def test_sleep_cycle_applies_structural_plasticity(self) -> None:
        config = DHEConfig()
        config.clusters = tuple(
            ClusterConfig(
                cluster_id=cluster_cfg.cluster_id,
                permanence_decay=cluster_cfg.permanence_decay,
                learning_rate=cluster_cfg.learning_rate,
                prediction_top_k=cluster_cfg.prediction_top_k,
                sleep_prune_threshold=10.0,
                sleep_max_transitions_per_bit=cluster_cfg.sleep_max_transitions_per_bit,
            )
            for cluster_cfg in config.clusters
        )
        engine = DHEEngine(config)
        sequence = generate_sequence(length=6, input_dim=config.encoder.input_dim)

        for tick, dense_input in enumerate(sequence):
            engine.step(dense_input, tick)

        sleep_metrics = engine.sleep_cycle()

        self.assertGreaterEqual(sleep_metrics.pruned_transitions, 1)
        self.assertGreaterEqual(sleep_metrics.updated_gate_floor, 0.0)

    def test_hippocampal_pressure_can_request_sleep(self) -> None:
        config = DHEConfig()
        config.hippocampus.max_clones_per_anchor = 1
        config.hippocampus.pressure_window = 4
        config.hippocampus.sleep_request_threshold = 0.15
        config.hippocampus.observation_anchor_bits = 2
        hippocampus = HippocampusBuffer(config.hippocampus)

        hippocampus.store(
            ReplayEvent(
                tick=0,
                phase_tag=0,
                input_sdr=(1, 2, 10, 11),
                workspace_sdr=(100,),
                reservoir_norm=1.0,
                surprise_mean=0.1,
                completed_sdr=(1, 2, 10, 11),
            ),
            cluster_predictions={0: (1, 2, 10, 11)},
        )
        hippocampus.store(
            ReplayEvent(
                tick=1,
                phase_tag=1,
                input_sdr=(1, 2, 200, 201),
                workspace_sdr=(300,),
                reservoir_norm=1.0,
                surprise_mean=0.1,
                completed_sdr=(1, 2, 200, 201),
            ),
            cluster_predictions={0: (1, 2, 200, 201)},
        )

        pressure = hippocampus.separation_pressure()

        self.assertGreater(pressure.pressure_score, 0.0)
        self.assertGreaterEqual(pressure.saturation_rate, 0.5)
        self.assertGreaterEqual(pressure.forced_reuse_rate, 0.5)
        self.assertTrue(pressure.should_request_sleep)

    def test_engine_surfaces_sleep_request_when_pressure_rises(self) -> None:
        config = DHEConfig()
        config.hippocampus.max_clones_per_anchor = 1
        config.hippocampus.pressure_window = 4
        config.hippocampus.sleep_request_threshold = 0.15
        config.hippocampus.observation_anchor_bits = 2
        config.scheduler.auto_sleep_cooldown_ticks = 0
        engine = DHEEngine(config)
        engine.hippocampus.store(
            ReplayEvent(
                tick=0,
                phase_tag=0,
                input_sdr=(1, 2, 10, 11),
                workspace_sdr=(100,),
                reservoir_norm=1.0,
                surprise_mean=0.1,
                completed_sdr=(1, 2, 10, 11),
            ),
            cluster_predictions={0: (1, 2, 10, 11)},
        )
        engine.hippocampus.store(
            ReplayEvent(
                tick=1,
                phase_tag=1,
                input_sdr=(1, 2, 200, 201),
                workspace_sdr=(300,),
                reservoir_norm=1.0,
                surprise_mean=0.1,
                completed_sdr=(1, 2, 200, 201),
            ),
            cluster_predictions={0: (1, 2, 200, 201)},
        )

        dense = [0.0] * config.encoder.input_dim
        dense[0] = 1.0
        dense[5] = 0.5
        metrics = engine.step(dense, 2)

        self.assertGreater(metrics.hippocampal_pressure, 0.0)
        self.assertTrue(metrics.sleep_requested)
        self.assertNotEqual(metrics.sleep_request_reason, "none")
        self.assertTrue(metrics.auto_sleep_triggered)
        self.assertIn("Auto sleep triggered", metrics.sleep_notification)

    def test_answering_stack_runs_human_like_language_pipeline(self) -> None:
        stack = AnsweringStack(DHEConfig())
        ingested = stack.ingest_dataset("data\\inbox")

        trace = stack.answer("What does the thalamic workspace do in DHE-v2?")

        self.assertGreaterEqual(ingested, 1)
        self.assertGreaterEqual(trace.wernicke_state.query_constraints.fact_strength, 0.0)
        self.assertGreaterEqual(trace.wernicke_state.query_constraints.explanation_strength, 0.0)
        self.assertGreaterEqual(trace.wernicke_state.query_constraints.procedural_strength, 0.0)
        self.assertGreater(len(trace.wernicke_state.concept_graph.focus_prototype_sdr), 0)
        self.assertEqual(trace.dlpfc_state.goal_state, "answer_question")
        self.assertIn(trace.dlpfc_state.compute_budget.mode, {"fast", "full"})
        self.assertEqual(trace.dlpfc_state.region_telemetry.region_name, "dlpfc")
        self.assertEqual(trace.conflict_state.region_telemetry.region_name, "acc")
        self.assertEqual(trace.ofc_policy_state.region_telemetry.region_name, "ofc_vmpfc")
        self.assertEqual(trace.gate_decision.region_telemetry.region_name, "basal_ganglia")
        self.assertGreaterEqual(trace.gate_decision.selection_confidence, 0.0)
        self.assertEqual(trace.broca_state.message_plan.communicative_goal, "answer_question")
        self.assertGreaterEqual(len(trace.retrieved_texts), 1)
        self.assertIn("workspace", trace.output_text.lower())
        self.assertIn("broadcast", trace.output_text.lower())

    def test_answering_stack_can_force_fast_path_budget(self) -> None:
        config = DHEConfig()
        config.controller.fast_path_threshold = 0.0
        stack = AnsweringStack(config)
        stack.ingest_dataset("data\\inbox")

        trace = stack.answer("What does the thalamic workspace do in DHE-v2?")

        self.assertEqual(trace.dlpfc_state.compute_budget.mode, "fast")
        self.assertTrue(trace.dlpfc_state.compute_budget.skip_deep_recall)

    def test_colab_pipeline_returns_summary(self) -> None:
        summary = run_colab_pipeline(
            root="data\\inbox",
            limit=4,
            question="What does the thalamic workspace do in DHE-v2?",
            run_sleep=True,
        )

        self.assertIn(summary["adapter_backend"], {"llama32", "hashed"})
        self.assertGreater(summary["adapter_output_dim"], 0)
        self.assertGreater(summary["adapter_probe_vector_dim"], 0)
        self.assertGreaterEqual(summary["records_ingested"], 1)
        self.assertIn("validation", summary)
        self.assertIn("replay", summary)
        self.assertIn("answer", summary)
        self.assertTrue(summary["answer"])


if __name__ == "__main__":
    unittest.main()
