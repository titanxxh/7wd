from __future__ import annotations


def _arm(
    identifier: str,
    entropy_coefficient: float,
    reverse_kl_coefficient: float,
    *,
    conditional: bool = False,
) -> dict[str, object]:
    return {
        "id": identifier,
        "entropy_coefficient": entropy_coefficient,
        "reverse_kl_coefficient": reverse_kl_coefficient,
        "conditional": conditional,
        "learning_rate": 3.0e-4,
        "max_gradient_norm": 0.5,
        "ppo_clip": 0.2,
        "value_coefficient": 0.5,
    }


def frozen_contract() -> dict[str, object]:
    return {
        "contract_id": "regularized-pg-v1",
        "training_seeds": [20260714, 20260715, 20260716],
        "root_domains": {
            "learner-regularized-pg-v1-calibration": [57344, 57360],
            "learner-regularized-pg-v1-development": [57360, 57424],
        },
        "budget": {
            "games_per_update": 256,
            "calibration_updates": 8,
            "development_updates": 32,
            "optimizer_epochs": 4,
            "minibatch_size": 1024,
        },
        "diagnostic": {
            "master_seed": 0x5449444941470001,
            "value_probe_games": 64,
            "worker_identity_games": 16,
            "actor_workers": 8,
            "minimum_games_per_second": 4.0,
            "maximum_worker_rss_bytes": 16 * 1024**3,
            "maximum_cuda_allocation_bytes": 4 * 1024**3,
        },
        "parent": {
            "bundle_relative": (
                "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/"
                "generations/generation-000004/bundle"
            ),
            "manifest_sha256": (
                "caacb0419af378f0e0f2074fb0270670705b1912725e8772288a714c178fb376"
            ),
            "bundle_sha256": (
                "a8a214fd72e1b584c4777daf9f237db74c00109f8f5234707e2226bd95e88454"
            ),
            "raw_policy_id": 3307946664679518717,
            "model_sha256": (
                "2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea"
            ),
            "model_state_sha256": (
                "e4b30cf3b94a711faff32f46fb98f4694947ad57e2d31028e61962f231c54ba1"
            ),
            "architecture": "dense-resmlp-v1",
            "parameter_count": 13_706_657,
        },
        "arms": [
            _arm("C01", 0.01, 0.0),
            _arm("H05", 0.05, 0.0),
            _arm("H10", 0.10, 0.0),
            _arm("K025", 0.01, 0.025),
            _arm("K050", 0.01, 0.05),
            _arm("HK", 0.05, 0.05, conditional=True),
        ],
    }
