from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _run_synthetic(config: dict[str, Any]) -> dict[str, int | float | str]:
    """Run a deterministic synthetic baseline used to verify the whole loop."""
    seed = int(config.get("seed", 42))
    samples = int(config.get("samples", 1000))
    features = int(config.get("features", 8))
    epochs = int(config.get("epochs", 100))
    learning_rate = float(config.get("learning_rate", 0.2))

    if samples < 100 or features < 1 or epochs < 1:
        raise ValueError("samples>=100, features>=1, and epochs>=1 are required")

    rng = random.Random(seed)
    true_weights = [rng.uniform(-1.5, 1.5) for _ in range(features)]
    rows: list[tuple[list[float], int]] = []
    for _ in range(samples):
        x = [rng.gauss(0.0, 1.0) for _ in range(features)]
        score = sum(a * b for a, b in zip(x, true_weights, strict=True))
        score += rng.gauss(0.0, 0.5)
        rows.append((x, int(score > 0.0)))

    rng.shuffle(rows)
    split = int(samples * 0.8)
    train, test = rows[:split], rows[split:]
    weights = [0.0] * features
    bias = 0.0

    for _ in range(epochs):
        gradients = [0.0] * features
        bias_gradient = 0.0
        for x, label in train:
            probability = _sigmoid(sum(a * b for a, b in zip(x, weights, strict=True)) + bias)
            error = probability - label
            for index, value in enumerate(x):
                gradients[index] += error * value
            bias_gradient += error
        scale = learning_rate / len(train)
        weights = [weight - scale * gradient for weight, gradient in zip(weights, gradients, strict=True)]
        bias -= scale * bias_gradient

    correct = 0
    loss = 0.0
    for x, label in test:
        probability = _sigmoid(sum(a * b for a, b in zip(x, weights, strict=True)) + bias)
        correct += int((probability >= 0.5) == bool(label))
        clipped = min(max(probability, 1e-12), 1.0 - 1e-12)
        loss -= label * math.log(clipped) + (1 - label) * math.log(1.0 - clipped)

    return {
        "experiment": str(config.get("name", "baseline")),
        "accuracy": correct / len(test),
        "log_loss": loss / len(test),
        "train_samples": len(train),
        "test_samples": len(test),
        "seed": seed,
    }


def run_experiment(
    config: dict[str, Any], output_dir: Path | None = None
) -> dict[str, int | float | str | bool]:
    """Dispatch a versioned experiment while keeping heavyweight imports optional."""

    kind = str(config.get("kind", "synthetic"))
    if kind in {'gr_shared_codebooks','gr_codebook_adaptation'}:
        if output_dir is None:
            raise ValueError('shared codebooks require output directory')
        from rhpr.gr.shared_codebooks import run
        return run(config, output_dir)
    if kind == 'gr_mini_tiger':
        if output_dir is None:
            raise ValueError('mini TIGER requires output directory')
        from rhpr.gr.mini_tiger import run_mini_tiger
        return run_mini_tiger(config, output_dir)
    if kind == 'gr_ml1m_stability':
        if output_dir is None:
            raise ValueError('ML1M stability experiment requires output directory')
        from rhpr.gr.ml1m_stability_suite import run_stability
        return run_stability(config, output_dir)
    if kind == 'gr_ml1m_field_learning':
        if output_dir is None:
            raise ValueError('ML1M field-learning experiment requires output directory')
        from rhpr.gr.field_learning import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_mixed64_input_ablations':
        if output_dir is None:
            raise ValueError('ML1M Mixed64 input ablations require an output directory')
        from rhpr.gr.ml1m_mixed64_input_ablations import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_last8_pairs':
        if output_dir is None:
            raise ValueError('ML1M Last-8 pairs require an output directory')
        from rhpr.gr.ml1m_last8_pairs import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_last8_tpu_probe':
        if output_dir is None:
            raise ValueError('ML1M Last-8 TPU probe requires an output directory')
        from rhpr.gr.ml1m_last8_tpu_probe import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_last8':
        if output_dir is None:
            raise ValueError('ML1M Last-8 requires an output directory')
        from rhpr.gr.ml1m_last8 import run
        return run(config, output_dir)
    if kind == 'gr_d4_window512_quality':
        if output_dir is None:
            raise ValueError('The D4 window quality suite requires an output directory')
        from rhpr.gr.d4_window512_suite import run
        return run(config, output_dir)
    if kind == 'gr_d4_window512':
        if output_dir is None:
            raise ValueError('The D4 window profiling requires an output directory')
        from rhpr.gr.d4_window512 import run
        return run(config, output_dir)
    if kind == 'gr_yambda_blocked_prefill':
        if output_dir is None:
            raise ValueError('Blocked prefill pilot requires an output directory')
        from rhpr.gr.yambda_blocked_prefill import run
        return run(config, output_dir)
    if kind == 'gr_yambda_d4_flex_pilot':
        if output_dir is None:
            raise ValueError('Yambda FlexAttention pilot requires an output directory')
        from rhpr.gr.yambda_flex_pilot import run
        return run(config, output_dir)
    if kind == 'gr_yambda_d4_natten_pilot':
        if output_dir is None:
            raise ValueError('Yambda NATTEN pilot requires an output directory')
        from rhpr.gr.yambda_natten_pilot import run
        return run(config, output_dir)
    if kind in {'gr_ml1m_window_tiger', 'gr_yambda_window_tiger'}:
        if output_dir is None:
            raise ValueError('Window TIGER requires an output directory')
        from rhpr.gr.ml1m_window_tiger import run
        return run(config, output_dir)
    if kind == 'gr_history_windows':
        if output_dir is None:
            raise ValueError('History window pilot requires an output directory')
        from rhpr.gr.history_windows import run
        return run(config, output_dir)
    if kind == 'gr_beauty_pairs':
        if output_dir is None:
            raise ValueError('Beauty pair pilot requires an output directory')
        from rhpr.gr.beauty_pairs import run
        return run(config, output_dir)
    if kind == 'gr_kindle_sampling':
        if output_dir is None:
            raise ValueError('Kindle sampling requires an output directory')
        from rhpr.gr.kindle_sampling import run
        return run(config, output_dir)
    if kind == 'gr_kindle_frequency':
        if output_dir is None:
            raise ValueError('Kindle frequency experiment requires an output directory')
        from rhpr.gr.kindle_frequency import run
        return run(config, output_dir)
    if kind == 'gr_kindle_mixed20':
        if output_dir is None:
            raise ValueError('Kindle Mixed20 requires an output directory')
        from rhpr.gr.kindle_mixed20 import run
        return run(config, output_dir)
    if kind == 'gr_kindle_random_tokenization':
        if output_dir is None:
            raise ValueError('Kindle random tokenization requires an output directory')
        from rhpr.gr.kindle_random_tokenization import run
        return run(config, output_dir)
    if kind == 'gr_kindle_mixed_views':
        if output_dir is None:
            raise ValueError('Kindle mixed views require an output directory')
        from rhpr.gr.kindle_mixed_views import run
        return run(config, output_dir)
    if kind == 'gr_kindle_alignment':
        if output_dir is None:
            raise ValueError('Kindle alignment requires an output directory')
        from rhpr.gr.kindle_alignment import run
        return run(config, output_dir)
    if kind == 'gr_kindle_prefix_mask':
        if output_dir is None:
            raise ValueError('Kindle prefix mask requires an output directory')
        from rhpr.gr.kindle_prefix_mask import run
        return run(config, output_dir)
    if kind == 'gr_kindle_pairs':
        if output_dir is None:
            raise ValueError('Kindle pairs require an output directory')
        from rhpr.gr.kindle_pairs import run
        return run(config, output_dir)
    if kind == 'gr_kindle_capacity':
        if output_dir is None:
            raise ValueError('Kindle capacity pilot requires an output directory')
        from rhpr.gr.kindle_capacity import run
        return run(config, output_dir)
    if kind == 'gr_kindle_windows':
        if output_dir is None:
            raise ValueError('Kindle windows require an output directory')
        from rhpr.gr.kindle_windows import run
        return run(config, output_dir)
    if kind == 'gr_kindle_concurrency':
        if output_dir is None:
            raise ValueError('Kindle concurrency probe requires output directory')
        from rhpr.gr.kindle_concurrency import run
        return run(config, output_dir)
    if kind == 'gr_kindle_runtime_profile':
        if output_dir is None:
            raise ValueError('Kindle runtime profile requires output directory')
        from rhpr.gr.kindle_profile import run
        return run(config, output_dir)
    if kind in ('gr_kindle_lr_pilot','gr_kindle_lr_ema_pilot'):
        if output_dir is None:
            raise ValueError('Kindle LR pilot requires output directory')
        from rhpr.gr.kindle_lr_pilot import run
        return run(config, output_dir)
    if kind in ('gr_ml100k_pair_raw','gr_catalog_pair_pilot'):
        if output_dir is None:
            raise ValueError('ML100K pair study requires output directory')
        from rhpr.gr.ml100k_pair_raw import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_sid':
        if output_dir is None:
            raise ValueError('ML1M pair SID experiment requires output directory')
        from rhpr.gr.pair_sid import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_sid_recovery':
        if output_dir is None:
            raise ValueError('ML1M pair SID recovery requires output directory')
        from rhpr.gr.pair_sid_recovery import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_sid_50':
        if output_dir is None:
            raise ValueError('ML1M pair SID 50-epoch study requires output directory')
        from rhpr.gr.pair_sid_50 import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_recent15':
        if output_dir is None:
            raise ValueError('ML1M recent15 control requires output directory')
        from rhpr.gr.pair_recent15 import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_unique4':
        if output_dir is None:
            raise ValueError('Unique pair SID experiment requires output directory')
        from rhpr.gr.pair_unique4 import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_unique4_plateau':
        if output_dir is None:
            raise ValueError('Pair SID plateau continuation requires output directory')
        from rhpr.gr.pair_unique4_plateau import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_recent15_lr_pilot':
        if output_dir is None:
            raise ValueError('Recent15 LR pilot requires output directory')
        from rhpr.gr.recent15_lr_pilot import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_recent10':
        if output_dir is None:
            raise ValueError('ML1M recent-only control requires output directory')
        from rhpr.gr.pair_recent10 import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_test':
        if output_dir is None:
            raise ValueError('ML1M pair test requires output directory')
        from rhpr.gr.pair_test import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_alignment':
        if output_dir is None:
            raise ValueError('ML1M pair-alignment study requires output directory')
        from rhpr.gr.pair_alignment import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_pair_alignment_test':
        if output_dir is None:
            raise ValueError('ML1M pair-alignment test requires output directory')
        from rhpr.gr.pair_alignment_test import run
        return run(config, output_dir)
    if kind == 'gr_ml1m_clean_mtl':
        if output_dir is None:
            raise ValueError('clean ML1M MTL requires output directory')
        from rhpr.gr.ml1m_clean_mtl import run_clean_mtl
        return run_clean_mtl(config, output_dir)
    if kind == 'gr_t5_batch_pilot':
        if output_dir is None:
            raise ValueError('batch pilot requires an output directory')
        from rhpr.gr.batch_pilot import run_batch_pilot
        return run_batch_pilot(config, output_dir)
    if kind == 'gr_sdpa_pilot':
        if output_dir is None:
            raise ValueError('SDPA pilot requires an output directory')
        from rhpr.gr.sdpa_pilot import run_pilot
        return run_pilot(config, output_dir)
    if kind == 'gr_movie_context_training':
        if output_dir is None:raise ValueError('context training requires output directory')
        from rhpr.gr.movie_context_training import run_context_training
        return run_context_training(config, output_dir)
    if kind == 'gr_movie_seen_serving':
        if output_dir is None:raise ValueError('serving evaluation requires output directory')
        from rhpr.gr.movie_seen_serving import run_serving
        return run_serving(config, output_dir)
    if kind == 'gr_movie_continuation':
        if output_dir is None:raise ValueError('movie continuation requires an output directory')
        from rhpr.gr.movie_continuation import run_continuation
        return run_continuation(config, output_dir)
    if kind in {'gr_movie_text_ladder', 'gr_movie_multimodal', 'gr_movie_multimodal_ae', 'gr_movie_multimodal_ae_ladder', 'gr_movie_controls', 'gr_movie_graph_loss', 'gr_movie_people_roles', 'gr_movie_actor_screen', 'gr_movie_actor_full', 'gr_movie_mtl'}:
        if output_dir is None:
            raise ValueError('movie suite requires an output directory')
        from rhpr.gr.movie_suite import run_movie_suite
        return run_movie_suite(config, output_dir)
    if kind == 'gr_generator_age_screen':
        if output_dir is None:
            raise ValueError('output_dir is required for gr_generator_age_screen')
        from rhpr.gr.generator_age import run_age_screen
        return run_age_screen(config, output_dir)
    if kind == "gr_frozen_validation_replay":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_frozen_validation_replay")
        from rhpr.gr.validation_replay import run_validation_replay
        return run_validation_replay(config, output_dir)
    if kind == "gr_ae_warmup_probe":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_ae_warmup_probe")
        from rhpr.gr.ae_warmup_probe import run_warmup_probe
        return run_warmup_probe(config, output_dir)
    if kind == "gr_frozen_sid_generator_suite":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_frozen_sid_generator_suite")
        from rhpr.gr.generator_suite import run_generator_suite
        return run_generator_suite(config, output_dir)
    if kind in {"gr_field_ae_suite", "gr_field_rq_suite"}:
        if output_dir is None:
            raise ValueError(f"output_dir is required for {kind}")
        from rhpr.gr.ae_suite import run_autoencoder_suite
        return run_autoencoder_suite(config, output_dir)
    if kind == "gr_rqvae_baseline":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_rqvae_baseline")
        from rhpr.gr.rqvae_experiment import run_rqvae_baseline
        return run_rqvae_baseline(config, output_dir)
    if kind == "gr_sid_index_study":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_sid_index_study")
        from rhpr.gr.sid_study import run_sid_study
        return run_sid_study(config, output_dir)
    if kind == "gr_genpas_tpu":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_genpas_tpu")
        from rhpr.gr.genpas_tpu import run_genpas_tpu
        return run_genpas_tpu(config, output_dir)
    if kind == "gr_genpas_tiger_epochs":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_genpas_tiger_epochs")
        from rhpr.gr.genpas_epochs import run_genpas_epochs
        return run_genpas_epochs(config, output_dir)
    if kind == "gr_tpu_compatibility":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_tpu_compatibility")
        from rhpr.gr.tpu_probe import run_tpu_probe
        return run_tpu_probe(config, output_dir)
    if kind == "gr_grid_paper_quality":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_grid_paper_quality")
        from rhpr.gr.paper_experiment import run_grid_paper_quality
        return run_grid_paper_quality(config, output_dir)
    if kind == "gr_grid_paper_profile":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_grid_paper_profile")
        from rhpr.gr.paper_profile import run_grid_paper_profile
        return run_grid_paper_profile(config, output_dir)
    if kind == "gr_beauty_profile":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_beauty_profile")
        from rhpr.gr.profiling import run_gr_profile
        return run_gr_profile(config, output_dir)
    if kind == "gr_beauty_baseline":
        if output_dir is None:
            raise ValueError("output_dir is required for gr_beauty_baseline")
        from rhpr.gr.experiment import run_gr_baseline
        return run_gr_baseline(config, output_dir)
    if kind == "synthetic":
        return _run_synthetic(config)
    if kind == "yambda_sasrec":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_sasrec")
        from rhpr.sasrec.experiment import run_yambda_experiment

        return run_yambda_experiment(config, output_dir)
    if kind == "yambda_sasrec_search":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_sasrec_search")
        from rhpr.sasrec.search import run_search

        return run_search(config, output_dir)
    if kind == "yambda_compression_pilot":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_compression_pilot")
        from rhpr.sasrec.pilot import run_compression_pilot

        return run_compression_pilot(config, output_dir)
    if kind == "yambda_mixed_depth":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_mixed_depth")
        from rhpr.sasrec.mixed_depth import run_mixed_depth

        return run_mixed_depth(config, output_dir)
    if kind == "yambda_tail_ablation":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_tail_ablation")
        from rhpr.sasrec.tail_ablation import run_tail_ablation

        return run_tail_ablation(config, output_dir)
    if kind == "yambda_recent128":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_recent128")
        from rhpr.sasrec.recent128 import run_recent128

        return run_recent128(config, output_dir)
    if kind == "yambda_backbone_context":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_backbone_context")
        from rhpr.sasrec.backbone_comparison import run_backbone_context

        return run_backbone_context(config, output_dir)
    if kind == "yambda_catalog_profile":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_catalog_profile")
        from rhpr.sasrec.catalog_profile import run_catalog_profile

        return run_catalog_profile(config, output_dir)
    if kind == "yambda_long_training_profile":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_long_training_profile")
        from rhpr.sasrec.long_training_profile import run_long_training_profile

        return run_long_training_profile(config, output_dir)
    if kind == "yambda_long_compression_quality":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_long_compression_quality")
        from rhpr.sasrec.long_quality import run_long_quality

        return run_long_quality(config, output_dir)
    if kind == "yambda_hstu_mixed_budget_daily":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_hstu_mixed_budget_daily")
        from rhpr.sasrec.long_mixed_quality import run_mixed_daily_quality

        return run_mixed_daily_quality(config, output_dir)
    if kind == "yambda_query_ssm_block_pilot":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_ssm_block_pilot")
        from rhpr.sasrec.query_pilot import run_query_pilot

        return run_query_pilot(config, output_dir)
    if kind == "yambda_query_lr_restart":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_lr_restart")
        from rhpr.sasrec.query_lr_restart import run_query_lr_restart

        return run_query_lr_restart(config, output_dir)
    if kind == "yambda_sasrec_prefix_query_pilot":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_sasrec_prefix_query_pilot")
        from rhpr.sasrec.query_prefix_pilot import run_query_prefix_pilot

        return run_query_prefix_pilot(config, output_dir)
    if kind == "yambda_query_history_ablation":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_history_ablation")
        from rhpr.sasrec.query_history_ablation import run_query_history_ablation

        return run_query_history_ablation(config, output_dir)
    if kind == "yambda_query_only_control":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_only_control")
        from rhpr.sasrec.query_only_control import run_query_only_control

        return run_query_only_control(config, output_dir)
    if kind == "yambda_query_prefix_proxy_hpo":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_prefix_proxy_hpo")
        from rhpr.sasrec.query_proxy_hpo import run_query_proxy_hpo

        return run_query_proxy_hpo(config, output_dir)
    if kind == "yambda_query_prefix_1k_search":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_prefix_1k_search")
        from rhpr.sasrec.query_1k_search import run_query_1k_search

        return run_query_1k_search(config, output_dir)
    if kind == "yambda_query_compressor_architecture":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_compressor_architecture")
        from rhpr.sasrec.query_architecture_search import run_query_architecture_search

        return run_query_architecture_search(config, output_dir)
    if kind == "yambda_query_baseline_screen":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_baseline_screen")
        from rhpr.sasrec.query_baseline_screen import run_query_baseline_screen

        return run_query_baseline_screen(config, output_dir)
    if kind == "yambda_query_qssm_search":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_qssm_search")
        from rhpr.sasrec.query_qssm_search import run_query_qssm_search

        return run_query_qssm_search(config, output_dir)
    if kind == "yambda_query_history_continuation":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_history_continuation")
        from rhpr.sasrec.query_history_continuation import run_history_continuation

        return run_history_continuation(config, output_dir)
    if kind == "yambda_query_mamba_ablation":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_mamba_ablation")
        from rhpr.sasrec.query_mamba_ablation import run_query_mamba_ablation

        return run_query_mamba_ablation(config, output_dir)
    if kind == "yambda_query_rotating_windows":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_rotating_windows")
        from rhpr.sasrec.query_rotating_windows import run_query_rotating_windows

        return run_query_rotating_windows(config, output_dir)
    if kind == "yambda_query_ssm2_benchmark":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_ssm2_benchmark")
        from rhpr.sasrec.query_ssm2_benchmark import run_query_ssm2_benchmark

        return run_query_ssm2_benchmark(config, output_dir)
    if kind == "yambda_query_ssm2_training":
        if output_dir is None:
            raise ValueError("output_dir is required for yambda_query_ssm2_training")
        from rhpr.sasrec.query_ssm2_training import run_query_ssm2_training

        return run_query_ssm2_training(config, output_dir)
    raise ValueError(f"unsupported experiment kind: {kind}")
