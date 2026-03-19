import supersuit
from copy import deepcopy
from ray.rllib.env import PettingZooEnv
from gym.spaces.box import Box
from gym.spaces.discrete import Discrete
from gym.spaces.tuple import Tuple
import numpy as np
import matplotlib.image as plt_img

from my_group_agent_wrapper import GroupAgentsWrapper

from ray.rllib.utils.framework import try_import_torch
torch, nn = try_import_torch()

def create_env(args):
    """
    Create environment from args parameter

    args["name"] -> name of the environment (from pettingzoo lib) to return

    pad action/observation spaces if necessary
    """
    if args["name"] == "simple_adversary_v2":
        from pettingzoo.mpe import simple_adversary_v2

        env = simple_adversary_v2.env()
        env = supersuit.pad_action_space_v0(env)
        env = supersuit.pad_observations_v0(env)
        return env
    if args["name"] == "gather_v3":
        from pettingzoo.magent import gather_v3
        # gather_v3.env(map_size=45, minimap_mode=False, tag_penalty=-0.2, max_cycles=500, extra_features=False)
        env = gather_v3.env()
        return env
    if args["name"] == "adversarial_pursuit_v3":
        from pettingzoo.magent import adversarial_pursuit_v3
        env = adversarial_pursuit_v3.env(**args.get("args", dict()))
        env = supersuit.pad_action_space_v0(env)
        env = supersuit.pad_observations_v0(env)

        env.reset()
        # arr = np.array(env.render(mode='rgb_array'))
        # plt_img.imsave("magent.png", arr.astype(np.uint8))
        return env

    if args["name"] == "simple_tag_v2":
        from pettingzoo.mpe import simple_tag_v2
        env = simple_tag_v2.env(**args.get("args", dict()))
        env = supersuit.pad_action_space_v0(env)
        env = supersuit.pad_observations_v0(env)
        env.reset()
        arr = np.array(env.render(mode='rgb_array'))  # try this with graphical interface enabled 
        plt_img.imsave("mpe_tag.png", arr.astype(np.uint8))
        return env


# Dictionary to create policies for agent groups
#   key: environment name
#   value: function that map the group id to a policy
get_policy = {
    "adversarial_pursuit_v3": (lambda group_id: ("adv"
                                                 if group_id.startswith("predator")
                                                 else "ag")),
    "simple_tag_v2": (lambda group_id: "adv"
                      if group_id.startswith("adversary")
                      else "ag")
}


# Dictionary with simulation setups
env_custom_args = {
    # sets nr of agent + nr of adversaries based on mapsize
    "adversarial_pursuit_v3": [
        dict(map_size=26, max_cycles=128),  # sets nr of agent + nr of adversaries based on mapsize
                                            #   (predators, method="random", n=map_size * map_size * 0.0125)
                                            #   (preys,     method="random", n=map_size * map_size * 0.025)
        dict(map_size=50, max_cycles=512),
                                            #   (predators, method="random", n=map_size * map_size * 0.0125)
                                            #   (preys,     method="random", n=map_size * map_size * 0.025)
    ],
    "simple_tag_v2": [
        dict(num_good=4, num_adversaries=8, num_obstacles=2, max_cycles=32, continuous_actions=False),
        dict(num_good=8, num_adversaries=16,num_obstacles=6, max_cycles=64, continuous_actions=False),
        # dict(num_good=8, num_adversaries=16,num_obstacles=6, max_cycles=64, continuous_actions=False),
    ]
}


def env_creator_wrapper_single_agent(config):
    env = PettingZooEnv(create_env(config))
    env.metadata.update({'render.modes': ['rgb_array', 'human']})
    env.reset()
    return env


def get_env_creator_multi_agent(env_name):
    # register environment
    if env_name == "adversarial_pursuit_v3":
        def env_creator(config):
            env = PettingZooEnv(create_env(config))
            predator_inds = [
                ag for ag in env.agents if ag.startswith("predator")]
            prey_inds = [ag for ag in env.agents if ag.startswith("prey")]

            env = GroupAgentsWrapper(
                env,
                groups={
                    "predator1": predator_inds,
                    "prey1": prey_inds,
                }
            )
            env.metadata.update({'render.modes': ['rgb_array', 'human']})
            env.reset()
            return env

        return env_creator

    elif env_name == "simple_tag_v2":
        def env_creator(config):
            env = PettingZooEnv(create_env(config))
            prey_inds = [ag for ag in env.agents if ag.startswith("agent")]
            predator_inds = [ag for ag in env.agents if ag.startswith("adversary")]

            env = GroupAgentsWrapper(
                env,
                groups={
                    "agent1": prey_inds,
                    "adversary1": predator_inds,
                }
            )
            return env

        return env_creator
from typing import Dict

from ray.rllib.env import BaseEnv
from ray.rllib.policy import Policy
from ray.rllib.evaluation import Episode, RolloutWorker
from ray.rllib.utils.framework import TensorType
from ray.rllib.utils.typing import AgentID, PolicyID

def maven_obs(agent_obs: Dict[AgentID, TensorType],
                 worker: RolloutWorker, base_env: BaseEnv,
                 policies: Dict[PolicyID, Policy], episode: Episode,
                 **kw) -> Dict[AgentID, TensorType]:
        """Callback run on each environment step to observe the environment.

        This method takes in the original agent observation dict returned by
        a MultiAgentEnv, and returns a possibly modified one. It can be
        thought of as a "wrapper" around the environment.

        TODO(ekl): allow end-to-end differentiation through the observation
            function and policy losses.

        TODO(ekl): enable batch processing.

        Args:
            agent_obs (dict): Dictionary of default observations from the
                environment. The default implementation of observe() simply
                returns this dict.
            worker (RolloutWorker): Reference to the current rollout worker.
            base_env (BaseEnv): BaseEnv running the episode. The underlying
                sub environment objects (BaseEnvs are vectorized) can be
                retrieved by calling `base_env.get_sub_environments()`.
            policies (dict): Mapping of policy id to policy objects. In single
                agent mode there will only be a single "default" policy.
            episode (Episode): Episode state object.
            kwargs: Forward compatibility placeholder.

        Returns:
            new_agent_obs (dict): copy of agent obs with updates. You can
                rewrite or drop data from the dict if needed (e.g., the env
                can have a dummy "global" observation, and the observer can
                merge the global state into individual observations.

        Examples:
            >>> # Observer that merges global state into individual obs. It is
            ... # rewriting the discrete obs into a tuple with global state.
            >>> example_obs_fn1({"a": 1, "b": 2, "global_state": 101}, ...)
            {"a": [1, 101], "b": [2, 101]}

            >>> # Observer for e.g., custom centralized critic model. It is
            ... # rewriting the discrete obs into a dict with more data.
            >>> example_obs_fn2({"a": 1, "b": 2}, ...)
            {"a": {"self": 1, "other": 2}, "b": {"self": 2, "other": 1}}
        """
        for agent_id, agent_state in agent_obs.items():
            policy_id = episode.policy_mapping_fn(agent_id)
            policy = policies[policy_id]
            # state = episode.rnn_state_for(agent_id=agent_id)
            # state = episode.last_observation_for(agent_id=agent_id)
            state = torch.tensor(agent_state, dtype=torch.float32, device=policy.device).flatten()
            z_prob = policy.z_policy(state)
            maven_z = torch.distributions.OneHotCategorical(z_prob).sample().cpu().detach().numpy()
            # maven_z = maven_z.squeeze().tolist()
            episode._agent_to_last_z[agent_id] = maven_z
            # if agent_id in episode._agent_to_last_info:

            # else:
            #     episode._agent_to_last_z[agent_id] = maven_z
        return agent_obs


def update_config(env_name, alg_name, config):

    if alg_name == "MAVEN":
        config.update({
            "multiagent": {
            }
        })
    if alg_name == "DQN":
        if env_name == "adversarial_pursuit_v3":
            config.update({
                "multiagent": {
                    "policies": {
                        # the first tuple value is None -> uses default policy
                        "adv": (None, Box(low=-0., high=2., shape=(10, 10, 5), dtype=np.float32),  Discrete(13), {"gamma": 0.85}),
                        "ag": (None, Box(low=-0., high=2., shape=(10, 10, 5), dtype=np.float32),  Discrete(13), {"gamma": 0.85}),
                    },
                    "policy_mapping_fn": get_policy[env_name],
                },
            })
        elif env_name == "simple_tag_v2":
            assert("env_config" in config and env_name ==
               config["env_config"]["name"])
            nr_agents = config["env_config"]["args"]["num_good"]
            nr_advs = config["env_config"]["args"]["num_adversaries"]
            nr_obstacles = config["env_config"]["args"]["num_obstacles"]
            config.update({
                "multiagent": {
                    "policies": {
                        # the first tuple value is None -> uses default policy
                        "adv": (None, Box(low=-np.inf, high=np.inf, shape=((nr_agents+nr_advs)*3+nr_obstacles,), dtype=np.float32),  Discrete(5), {"gamma": 0.85}),
                        "ag": (None, Box(low=-np.inf, high=np.inf, shape=((nr_agents+nr_advs)*3+nr_obstacles,), dtype=np.float32),  Discrete(5), {"gamma": 0.85}),
                    },
                    "policy_mapping_fn": get_policy[env_name],
                },
            })
    elif alg_name == "QMIX" or alg_name == "MAVEN":
        assert("env_config" in config and env_name ==
               config["env_config"]["name"])
        # update configuration - set grouped observation space
        if env_name == "adversarial_pursuit_v3":
            map_size = config["env_config"]["args"]["map_size"]
            preds = int(map_size * map_size * 0.0125)
            preys = int(map_size * map_size * 0.025)

            config.update({
                "multiagent": {
                    "policies": {
                        # the first tuple value is None -> uses default policy
                        "adv": ( # policy for the predator group
                            None, 
                            Tuple([
                                Box(low=-0., high=2., shape=(10, 10, 5), dtype=np.float32)
                                for _ in range(preds)
                            ]),  # grouped observation space
                            Tuple([
                                Discrete(13)
                                for _ in range(preds)
                            ]),  # grouped action space
                            {"gamma": 0.85}),
                        "ag": ( # policy for the prey group
                            None, 
                            Tuple([
                                Box(low=-0., high=2., shape=(10, 10, 5), dtype=np.float32)
                                for _ in range(preys)
                            ]),  # grouped observation space
                            Tuple([
                                Discrete(13)
                                for _ in range(preys)
                            ]),  # grouped action space
                            {"gamma": 0.85}),
                    },
                    "policy_mapping_fn": get_policy[env_name],
                    "observation_fn": maven_obs if alg_name == "MAVEN" else None,
                },
            })
        elif env_name == "simple_tag_v2":
            nr_agents = config["env_config"]["args"]["num_good"]
            nr_advs = config["env_config"]["args"]["num_adversaries"]
            nr_obstacles = config["env_config"]["args"]["num_obstacles"]

            config.update({
                "multiagent": {
                    "policies": {
                        "adv": ( # group policy for adversaries
                            None,  # the first tuple value is None -> uses default policy
                            Tuple([Box(low=-np.inf, high=np.inf,
                                shape=((nr_agents+nr_advs)*3+nr_obstacles,), dtype=np.float32)] * nr_advs),  # grouped observation space
                            Tuple([Discrete(5)] * nr_advs),  # grouped action space
                            {"gamma": 0.85}),
                        "ag": ( # group policy for good agents
                            None,  # the first tuple value is None -> uses default policy
                            Tuple([Box(low=-np.inf, high=np.inf,
                                shape=((nr_agents+nr_advs)*3+nr_obstacles,), dtype=np.float32)] * nr_agents),  # grouped observation space
                            Tuple([Discrete(5)] * nr_agents),  # grouped action space
                            {"gamma": 0.85}),
                    },
                    "policy_mapping_fn": get_policy[env_name],
                    "observation_fn": maven_obs if alg_name == "MAVEN" else None,
                                                    
                },
            })