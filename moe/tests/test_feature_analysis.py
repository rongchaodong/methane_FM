import pytest
import torch

from moe.model import ContinualMethaneMoE, RAW_SIGNATURE_GROUPS


@pytest.mark.parametrize("dimension", [17, 64, 103, 128])
def test_feature_dimension_forward_backward(dimension):
    model = ContinualMethaneMoE(latent_dim=dimension, expert_hidden_dims=(16,),
                                shared_hidden_dims=(16,), initial_num_experts=4)
    inputs = torch.randn(9, dimension)
    output = model(inputs)
    (output["emission"].square().mean() + output["uptake"].square().mean()).backward()
    assert model.shared[0].weight.grad.abs().sum() > 0
    assert all(expert[0].weight.grad.abs().sum() > 0 for expert in model.experts)
    torch.testing.assert_close(output["routing"].sum(dim=-1), torch.ones(9, 2))


def test_raw_group_balanced_signature_distance():
    inputs = torch.zeros(2, 103)
    inputs[0, 37:90] = 1
    inputs[1, :30] = 1
    legacy = ContinualMethaneMoE(latent_dim=103, signature_distance_mode="legacy")
    balanced = ContinualMethaneMoE(latent_dim=103, signature_distance_mode="group_balanced")
    for model in (legacy, balanced):
        model.signatures.weight.fill_(2**25)
        model.signatures.mean.zero_()
        model.signatures.m2.zero_()
    legacy_distance = legacy.signatures.distances(inputs)[:, 0, 0]
    balanced_distance = balanced.signatures.distances(inputs)[:, 0, 0]
    assert legacy_distance[0] > legacy_distance[1]
    torch.testing.assert_close(balanced_distance[0], balanced_distance[1])
    assert tuple(balanced.signatures.groups) == tuple(RAW_SIGNATURE_GROUPS)


def test_group_balanced_split_preserves_both_task_outputs():
    model = ContinualMethaneMoE(latent_dim=103, signature_distance_mode="group_balanced").eval()
    inputs = torch.randn(12, 103)
    model.signatures.weight.fill_(100)
    model.signatures.mean.copy_(torch.randn_like(model.signatures.mean))
    model.signatures.m2.fill_(20)
    before = model(inputs)
    child = model.split_expert(1)
    after = model(inputs)
    assert child == 4
    for task in ("emission", "uptake"):
        torch.testing.assert_close(after[task], before[task], atol=1e-6, rtol=0)
    torch.testing.assert_close(after["routing"][..., 1] + after["routing"][..., child],
                               before["routing"][..., 1], atol=1e-6, rtol=0)


@pytest.mark.parametrize("shared_enabled", [True, False])
@torch.no_grad()
def test_analysis_contributions_sum_to_physical_prediction(shared_enabled):
    model = ContinualMethaneMoE(
        latent_dim=103, expert_hidden_dims=(16,), shared_hidden_dims=(16,), shared_enabled=shared_enabled,
        label_normalization={"emission": {"mean": 7, "std": 3, "count": 2},
                             "uptake": {"mean": -2, "std": 0.5, "count": 2}},
    ).eval()
    inputs = torch.randn(5, 103)
    for task in ("emission", "uptake"):
        model.signatures.set_anchors(task, inputs, None)
    analysis = model.analyze(inputs, [{"status": "accepted"}])
    assert analysis["growth_history"] == [{"status": "accepted"}]
    for index, task in enumerate(("emission", "uptake")):
        row = analysis[task]
        if not shared_enabled:
            assert not row["shared_base_output"].any()
            normalized = torch.stack([expert(inputs)[:, index] for expert in model.experts], dim=1)
            expected = model.label_normalization.denormalize(normalized, index)
            torch.testing.assert_close(row["expert_output"], expected)
            torch.testing.assert_close(row["expert_weighted_contribution"], expected * row["routing_weights"])
            torch.testing.assert_close(row["response_fingerprint_physical"][:, :5], expected.T)
            assert not row["response_fingerprint_physical"][:, 5:].any()
        torch.testing.assert_close(row["shared_base_output"] + row["expert_weighted_contribution"].sum(-1),
                                   row["prediction"])
        torch.testing.assert_close(row["prediction"], model.predict_physical(inputs)[task])
        assert all(expert_id in analysis["expert_ids"] for expert_id in row["dominant_expert_id"])
