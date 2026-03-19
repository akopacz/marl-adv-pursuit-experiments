from typing import Dict
import argparse
import numpy as np
import os

import ray
from ray import tune
from ray.rllib.agents.callbacks import DefaultCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import Episode, RolloutWorker
from ray.rllib.policy import Policy
from ray.rllib.policy.sample_batch import SampleBatch

from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()

class CustomMetricCallbacks(DefaultCallbacks):
    save_z_probs:bool = False

    def on_episode_start(self, *, worker: RolloutWorker, base_env: BaseEnv,
                         policies: Dict[str, Policy], episode: Episode,
                         env_index: int, **kwargs):
        # Make sure this episode has just been started (only initial obs
        # logged so far).
        assert episode.length == 0, \
            "ERROR: `on_episode_start()` callback should be called right " \
            "after env reset!"
        for policy_key in policies:
            rew_key = f"group_rewards_{policy_key}"
            if rew_key not in episode.hist_data:
                episode.hist_data[rew_key] = [None]
            act_key = f"actions_{policy_key}"
            if act_key not in episode.user_data:
                episode.user_data[act_key] = []
            act_key = f"actions_{policy_key}_median"
            if act_key not in episode.hist_data:
                episode.hist_data[act_key] = [None]

        # if self.save_z_probs:
        #     for agent_id in episode.get_agents():
        #         # act = episode.last_action_for(agent_id=agent_id)
        #         policy = policies[episode._agent_to_policy[agent_id]]
        #         # state = episode.rnn_state_for(agent_id=agent_id)
        #         state = episode.last_observation_for(agent_id=agent_id)
        #         state = torch.tensor(state, dtype=torch.float32, device=policy.device)
        #         z_prob = policy.z_policy(state)
        #         maven_z = torch.distributions.OneHotCategorical(z_prob).sample().tolist()
        #         # maven_z = maven_z.squeeze().tolist()
        #         episode.last_info_for(agent_id=agent_id).update({"maven_z":maven_z})


    def on_episode_step(self, *, worker: RolloutWorker, base_env: BaseEnv,
                        policies: Dict[str, Policy], episode: Episode,
                        env_index: int, **kwargs):
        """
        Called after each agent selected an action
        """
        # Make sure this episode is ongoing.
        assert episode.length > 0, \
            "ERROR: `on_episode_step()` callback should not be called right " \
            "after env reset!"
        # save actions selected by the agents
        for agent_id in episode.get_agents():
            act = episode.last_action_for(agent_id=agent_id)
            policy = episode._agent_to_policy[agent_id]
            episode.user_data[f"actions_{policy}"].append(act)

        # add z as an additional info to the environment

        # sample z for maven FOR THE NEXT STEP
        if self.save_z_probs:
            for agent_id in episode.get_agents():
                # act = episode.last_action_for(agent_id=agent_id)
                policy = policies[episode._agent_to_policy[agent_id]]
                # state = episode.rnn_state_for(agent_id=agent_id)
                state = episode.last_observation_for(agent_id=agent_id)
                state = torch.tensor(state, dtype=torch.float32, device=policy.device)
                z_prob = policy.z_policy(state)
                maven_z = torch.distributions.OneHotCategorical(z_prob).sample().tolist()
                # maven_z = maven_z.squeeze().tolist()
                episode.last_info_for(agent_id=agent_id).update({"maven_z":maven_z})

    def on_episode_end(self, *, worker: RolloutWorker, base_env: BaseEnv,
                       policies: Dict[str, Policy], episode: Episode,
                       env_index: int, **kwargs):
        for policy_key in policies:
            # Make sure this episode is really done.
            # assert episode.batch_builder.policy_collectors[
            #     policy_key].batches[-1]["dones"][-1], \
            #     "ERROR: `on_episode_end()` should only be called " \
            #     "after episode is done!"
            group_reward = np.sum(r for ag, r in episode.agent_rewards.items() if ag[1] == policy_key)

            episode.custom_metrics[f"group_rewards_{policy_key}"] = group_reward
            # episode.custom_metrics[f"group_rewards_{policy_key}"] = None
            episode.custom_metrics[f"actions_{policy_key}"] = episode.user_data[f"actions_{policy_key}"]

            act_key = f"actions_{policy_key}_median"
            episode.hist_data[act_key][env_index] = np.median(episode.user_data[f"actions_{policy_key}"]).astype(int)
            episode.hist_data[f"group_rewards_{policy_key}"][env_index] = group_reward

            # reset user data to empty lists

    def on_sample_end(self, *, worker: RolloutWorker, samples: SampleBatch, **kwargs):
        print("returned sample batch of size {}".format(samples.count))
