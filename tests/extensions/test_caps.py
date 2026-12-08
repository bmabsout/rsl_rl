# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the CAPS extension."""

from __future__ import annotations

import torch
from tensordict import TensorDict

import pytest

from rsl_rl.extensions import CAPS, gaussian_perturbation
from rsl_rl.storage import RolloutStorage

NUM_ENVS = 2
NUM_STEPS = 4
OBS_DIM = 3


def _step_obs(step: int) -> TensorDict:
    """Create observations whose values encode the step and the environment index."""
    values = torch.stack([torch.full((OBS_DIM,), 10.0 * step + env) for env in range(NUM_ENVS)])
    return TensorDict({"policy": values}, batch_size=[NUM_ENVS])


def _filled_storage(done_step: int, done_env: int) -> RolloutStorage:
    """Fill a rollout storage where a single environment finishes its episode at ``done_step``."""
    storage = RolloutStorage("rl", NUM_ENVS, NUM_STEPS, _step_obs(0), [OBS_DIM])
    for step in range(NUM_STEPS):
        transition = RolloutStorage.Transition()
        transition.observations = _step_obs(step)
        transition.actions = torch.zeros(NUM_ENVS, OBS_DIM)
        transition.rewards = torch.zeros(NUM_ENVS)
        transition.dones = torch.zeros(NUM_ENVS, dtype=torch.bool)
        transition.dones[done_env] = step == done_step
        transition.values = torch.zeros(NUM_ENVS, 1)
        transition.actions_log_prob = torch.zeros(NUM_ENVS)
        transition.distribution_params = (torch.zeros(NUM_ENVS, OBS_DIM),)
        storage.add_transition(transition)
    return storage


def test_pairs_follow_rollout_order_and_mask_episode_boundaries() -> None:
    """Each observation is paired with its successor, and pairs across a reset are marked invalid."""
    caps = CAPS()
    storage = _filled_storage(done_step=1, done_env=1)
    caps.record_last_observations(_step_obs(NUM_STEPS))

    batch = next(caps.mini_batch_generator(storage, num_mini_batches=1, num_epochs=1))

    obs = batch.observations["policy"][:, 0]
    next_obs = batch.next_observations["policy"][:, 0]
    torch.testing.assert_close(next_obs, obs + 10.0)
    invalid = obs[batch.valid == 0.0]
    torch.testing.assert_close(invalid, torch.tensor([11.0]))


def test_losses_match_reference_distances() -> None:
    """The temporal loss averages Euclidean distances over valid pairs and the spatial loss vanishes without noise."""
    caps = CAPS(perturbation_func=gaussian_perturbation(0.0))
    obs = TensorDict({"policy": torch.tensor([[0.0, 0.0], [1.0, 1.0]])}, batch_size=[2])
    next_obs = TensorDict({"policy": torch.tensor([[3.0, 4.0], [100.0, 100.0]])}, batch_size=[2])
    batch = CAPS.Batch(obs, next_obs, torch.tensor([1.0, 0.0]))

    temporal_loss, spatial_loss = caps.compute_loss(lambda o: o["policy"], batch)

    assert temporal_loss.item() == pytest.approx(5.0)
    assert spatial_loss.item() == pytest.approx(0.0)


def test_losses_are_differentiable() -> None:
    """Both losses propagate gradients to the actor parameters."""
    caps = CAPS()
    linear = torch.nn.Linear(OBS_DIM, 2)
    batch = CAPS.Batch(_step_obs(0), _step_obs(1), torch.ones(NUM_ENVS))

    temporal_loss, spatial_loss = caps.compute_loss(lambda o: linear(o["policy"]), batch)
    (temporal_loss + spatial_loss).backward()

    assert linear.weight.grad is not None
    assert linear.weight.grad.abs().sum() > 0.0


def test_requires_last_observations() -> None:
    """The generator cannot build the final pair without the bootstrap observations."""
    caps = CAPS()
    storage = _filled_storage(done_step=0, done_env=0)

    with pytest.raises(RuntimeError):
        next(caps.mini_batch_generator(storage, num_mini_batches=1, num_epochs=1))


def scale_policy_observations(obs: TensorDict) -> TensorDict:
    """Scale the policy observations by two, as a custom perturbation."""
    return TensorDict({"policy": 2.0 * obs["policy"]}, batch_size=obs.batch_size)


def test_custom_perturbation_replaces_gaussian_noise() -> None:
    """A perturbation function, given as a callable or as an import string, is used for the spatial loss."""
    obs = TensorDict({"policy": torch.ones(NUM_ENVS, OBS_DIM)}, batch_size=[NUM_ENVS])
    batch = CAPS.Batch(obs, obs, torch.ones(NUM_ENVS))

    for perturbation_func in (scale_policy_observations, f"{__name__}:scale_policy_observations"):
        caps = CAPS(perturbation_func=perturbation_func)
        _, spatial_loss = caps.compute_loss(lambda o: o["policy"], batch)
        assert spatial_loss.item() == pytest.approx(OBS_DIM**0.5)


def test_default_perturbation_requires_a_single_observation_term() -> None:
    """Observations with several terms need an explicit perturbation, unless the spatial loss is disabled."""
    obs = TensorDict(
        {"policy": torch.ones(NUM_ENVS, OBS_DIM), "critic": torch.ones(NUM_ENVS, 2)}, batch_size=[NUM_ENVS]
    )
    batch = CAPS.Batch(obs, obs, torch.ones(NUM_ENVS))

    with pytest.raises(ValueError, match="perturbation_func"):
        CAPS().compute_loss(lambda o: o["policy"], batch)
    CAPS(lambda_s=0.0).compute_loss(lambda o: o["policy"], batch)

    perturbed = gaussian_perturbation(0.1, keys=["critic"])(obs)
    torch.testing.assert_close(perturbed["policy"], obs["policy"])
    assert not torch.equal(perturbed["critic"], obs["critic"])


def l1_distance(actions: torch.Tensor, other_actions: torch.Tensor) -> torch.Tensor:
    """Return the L1 distance between two batches of actions."""
    return (actions - other_actions).abs().sum(dim=-1)


def test_custom_action_distance() -> None:
    """An action distance, given as a callable or as an import string, is used by both losses."""
    obs = TensorDict({"policy": torch.zeros(1, 2)}, batch_size=[1])
    next_obs = TensorDict({"policy": torch.tensor([[3.0, 4.0]])}, batch_size=[1])
    batch = CAPS.Batch(obs, next_obs, torch.ones(1))

    for action_distance_func in (l1_distance, f"{__name__}:l1_distance"):
        caps = CAPS(perturbation_func=gaussian_perturbation(0.0), action_distance_func=action_distance_func)
        temporal_loss, _ = caps.compute_loss(lambda o: o["policy"], batch)
        assert temporal_loss.item() == pytest.approx(7.0)

    caps = CAPS(perturbation_func=gaussian_perturbation(0.0), action_distance_func=lambda a, b: a - b)
    with pytest.raises(ValueError, match="one distance per sample"):
        caps.compute_loss(lambda o: o["policy"], batch)
