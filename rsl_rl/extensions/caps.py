# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
from collections.abc import Callable, Generator, Sequence
from tensordict import TensorDict

from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable


class CAPS:
    r"""Conditioning for Action Policy Smoothness (CAPS).

    CAPS regularizes the policy towards smooth state-to-action mappings with two auxiliary losses on the deterministic
    action :math:`\pi(s)`:

    - The temporal loss :math:`L_T = D(\pi(s_t), \pi(s_{t+1}))` keeps consecutive actions close.
    - The spatial loss :math:`L_S = D(\pi(s), \pi(\bar{s}))` keeps actions for nearby states close.

    Both the perturbation function that produces :math:`\bar{s}` and the action distance :math:`D` are configurable,
    see :func:`gaussian_perturbation` and :func:`euclidean_distance`.

    The algorithm adds :math:`\lambda_T L_T + \lambda_S L_S` to its policy loss.

    References:
        - Mysore et al. "Regularizing Action Policies for Smooth Control with Reinforcement Learning." ICRA (2021).
    """

    class Batch:
        """A batch of consecutive observation pairs for the CAPS losses."""

        def __init__(self, observations: TensorDict, next_observations: TensorDict, valid: torch.Tensor) -> None:
            """Initialize a batch of observation pairs."""
            self.observations = observations
            """Observations at time t."""

            self.next_observations = next_observations
            """Observations at time t + 1."""

            self.valid = valid
            """Mask that is 1 where the pair belongs to the same episode. Shape: (batch_size,)."""

    def __init__(
        self,
        lambda_t: float = 0.01,
        lambda_s: float = 0.05,
        perturbation_func: str | Callable[[TensorDict], TensorDict] | None = None,
        action_distance_func: str | Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Initialize the CAPS extension.

        Args:
            lambda_t: Weight of the temporal smoothness loss.
            lambda_s: Weight of the spatial smoothness loss.
            perturbation_func: Callable that maps a batch of observations to perturbed observations with the same
                structure for the spatial loss, in raw (unnormalized) observation units. Resolved using
                :func:`~rsl_rl.utils.utils.resolve_callable`. Defaults to ``gaussian_perturbation(0.05)`` when the
                observations have a single floating point term. Required when they have several, for example
                ``gaussian_perturbation(0.05, keys=["policy"])``. Not needed when ``lambda_s`` is 0.
            action_distance_func: Callable that maps two batches of actions of shape (batch_size, num_actions) to one
                distance per sample, of shape (batch_size,). It is the distance used by both losses. Resolved using
                :func:`~rsl_rl.utils.utils.resolve_callable`. Defaults to :func:`euclidean_distance`, as in the paper.
        """
        if lambda_t < 0.0 or lambda_s < 0.0:
            raise ValueError("CAPS weights must be non-negative.")
        self.lambda_t = lambda_t
        self.lambda_s = lambda_s
        self.perturbation_func = (
            resolve_callable(perturbation_func) if perturbation_func is not None else gaussian_perturbation(0.05)
        )
        self._uses_default_perturbation = perturbation_func is None
        self.action_distance_func = (
            resolve_callable(action_distance_func) if action_distance_func is not None else euclidean_distance
        )
        self._last_observations: TensorDict | None = None

    def record_last_observations(self, obs: TensorDict) -> None:
        """Record the observations that follow the last stored transition of the rollout."""
        self._last_observations = obs

    def mini_batch_generator(
        self, storage: RolloutStorage, num_mini_batches: int, num_epochs: int
    ) -> Generator[CAPS.Batch, None, None]:
        """Yield shuffled mini-batches of consecutive observation pairs from a rollout storage.

        The successor of ``observations[t]`` is ``observations[t + 1]``, or the observations recorded with
        :meth:`record_last_observations` for the last step. Pairs separated by a done flag are marked invalid, since
        the environment resets between them.
        """
        if self._last_observations is None:
            raise RuntimeError("CAPS requires record_last_observations() to be called before the update.")
        last_obs = self._last_observations.to(storage.device)
        next_observations = torch.cat([storage.observations[1:], last_obs.unsqueeze(0)])  # type: ignore
        valid = 1.0 - storage.dones.squeeze(-1).float()

        batch_size = storage.num_envs * storage.num_transitions_per_env
        observations = storage.observations.flatten(0, 1)
        next_observations = next_observations.flatten(0, 1)
        valid = valid.flatten(0, 1)
        indices = torch.randperm(batch_size, device=storage.device)

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * batch_size // num_mini_batches
                stop = (i + 1) * batch_size // num_mini_batches
                batch_idx = indices[start:stop]
                yield CAPS.Batch(observations[batch_idx], next_observations[batch_idx], valid[batch_idx])  # type: ignore

    def perturb(self, obs: TensorDict) -> TensorDict:
        """Perturb observations for the spatial loss with :attr:`perturbation_func`."""
        if self._uses_default_perturbation and len(_floating_keys(obs)) != 1:
            raise ValueError(
                "CAPS needs a perturbation_func when the observations have several terms, for example "
                f"gaussian_perturbation(0.05, keys=[...]). Observation terms: {_floating_keys(obs)}."
            )
        return self.perturbation_func(obs)

    def compute_loss(
        self,
        actor: MLPModel | Callable[[TensorDict], torch.Tensor],
        batch: CAPS.Batch,
        action_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the temporal and spatial smoothness losses.

        Args:
            actor: Model or callable that returns deterministic actions for a batch of observations.
            batch: Batch of consecutive observation pairs.
            action_transform: Optional transform applied to the actions before measuring distances, e.g., to map
                actions to a normalized range.

        Returns:
            The unweighted temporal and spatial losses.
        """
        n = batch.observations.batch_size[0]
        perturbed_observations = batch.observations if self.lambda_s == 0.0 else self.perturb(batch.observations)
        obs = torch.cat([batch.observations, batch.next_observations, perturbed_observations])  # type: ignore
        actions = actor(obs)
        if action_transform is not None:
            actions = action_transform(actions)
        actions, next_actions, perturbed_actions = actions[:n], actions[n : 2 * n], actions[2 * n :]

        valid = batch.valid.to(actions.dtype)
        temporal_distance = self.action_distance_func(actions, next_actions)
        if temporal_distance.shape != (n,):
            raise ValueError("The CAPS action distance must return one distance per sample.")
        temporal_loss = (temporal_distance * valid).sum() / valid.sum().clamp(min=1.0)
        spatial_loss = self.action_distance_func(actions, perturbed_actions).mean()
        return temporal_loss, spatial_loss


def euclidean_distance(actions: torch.Tensor, other_actions: torch.Tensor) -> torch.Tensor:
    """Return the Euclidean distance between two batches of actions, the default CAPS action distance."""
    return torch.linalg.vector_norm(actions - other_actions, dim=-1)


def _floating_keys(obs: TensorDict) -> list[str]:
    """Return the keys of the floating point observation terms."""
    return [key for key, value in obs.items(include_nested=True, leaves_only=True) if value.is_floating_point()]


def gaussian_perturbation(sigma: float, keys: Sequence[str] | None = None) -> Callable[[TensorDict], TensorDict]:
    """Create a CAPS perturbation that adds Gaussian noise to observation terms.

    Args:
        sigma: Standard deviation of the noise, in raw (unnormalized) observation units.
        keys: Observation terms to perturb. The other terms are left unchanged. If None, the observations must have a
            single floating point term, which is perturbed.

    Returns:
        The perturbation function.
    """
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")

    def perturb(obs: TensorDict) -> TensorDict:
        selected = _floating_keys(obs) if keys is None else list(keys)
        if keys is None and len(selected) != 1:
            raise ValueError(f"gaussian_perturbation needs keys when the observations have several terms: {selected}.")
        missing = [key for key in selected if key not in obs.keys(include_nested=True)]
        if missing:
            raise KeyError(f"gaussian_perturbation keys not found in the observations: {missing}.")
        perturbed = obs.clone(recurse=False)
        for key in selected:
            perturbed[key] = obs[key] + sigma * torch.randn_like(obs[key])
        return perturbed

    return perturb
