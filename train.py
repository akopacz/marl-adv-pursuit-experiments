from copy import deepcopy
import ray
from ray.tune.registry import register_env
import os
import logging
import traceback
import json
import argparse
from custom_callback import CustomMetricCallbacks
from env_setup import env_creator_wrapper_single_agent, get_env_creator_multi_agent, update_config, env_custom_args


def main(kwargs):
    step = kwargs["step"]
    alg_name = kwargs["alg_name"]
    env_name = kwargs["env_name"]
    difficulty = kwargs["env_difficulty"]
    output_dir = f'{kwargs["output_dir"]}/{env_name}_{difficulty}/{alg_name}/'
    debug_mode = kwargs.get("dbg")
    
    # Global setup
    config = None
    # alias for Trainer class
    TrainerClass = None

    # logging
    stats_csv = f"{output_dir}training_metrics.csv"

    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(filename=stats_csv, filemode="w",
                        level=logging.INFO, format="%(message)s")


    # trainer imports
    # trainer configurations
    #   register environment to ray.tune - define agent groups if necessary
    if alg_name == "DQN":
        # import trainer + default config
        from ray.rllib.agents.dqn.dqn import DEFAULT_CONFIG, DQNTrainer
        TrainerClass = DQNTrainer

        # register environment
        register_env(env_name, env_creator_wrapper_single_agent)
        
        # set parameters for training
        config = deepcopy(DEFAULT_CONFIG)
        config.update({
            # parameters for training
            "lr_schedule": [[0, 0.007], [20000000, 0.0000000001]],
            # parameters for dqn
            "dueling": False,
            # model parameters
            "hiddens": [256, 256],
            "model": {
                # "conv_filters": [
                #     [32, [3, 3], 2],
                #     [32, [3, 3], 2],
                #     [32, [3, 3], 2]
                # ],
                "conv_filters": [
                    [8, [4, 4], 2],
                    [16, [4, 4], 2],
                    [32, [3, 3], 1]
                ],
            },
        })

    elif alg_name == "QMIX":
        from ray.rllib.agents.qmix.qmix import DEFAULT_CONFIG, QMixTrainer
        TrainerClass = QMixTrainer

        register_env(env_name, get_env_creator_multi_agent(env_name))

        # learner configuration 
        config = deepcopy(DEFAULT_CONFIG)
        config.update({
            "mixer": "qmix",
            # trying different model parameters
            "mixing_embed_dim": 64,  # default is 32
            "model": {
                "lstm_cell_size": 128,  # default is 64
            }
        })
    elif alg_name == "MAVEN":
        from maven.maven import DEFAULT_CONFIG, MAVENTrainer
        TrainerClass = MAVENTrainer

        register_env(env_name, get_env_creator_multi_agent(env_name))

        # learner configuration 
        config = deepcopy(DEFAULT_CONFIG)
        config.update({
            "mixer": "qmix",
            # trying different model parameters
            "mixing_embed_dim": 64,  # default is 32
            # "model": {
            #     "lstm_cell_size": 128,  # default is 64
            # }
        })

    # global configuration for training
    config.update({
        # parameters for training
        "num_gpus": int(os.environ.get("RLLIB_NUM_GPUS", "0")),
        # "lr_schedule": [[0, 0.007], [20000000, 0.0000000001]],
        "num_workers": 0,
        "framework": "torch",
        "log_level": "INFO",
        # rl related configurations
        "clip_rewards": True,
        "num_envs_per_worker": 1,
        "rollout_fragment_length": 64,  # rollout fragment length and horizon should be the same with complete episodes (warning for qmix)
        "exploration_config": {
            # The Exploration class to use.
            "type": "EpsilonGreedy",
                    # Config for the Exploration class' constructor:
                    "initial_epsilon": 0.5,
                    "final_epsilon": 0.0,
                    # Timesteps over which to anneal epsilon.
                    "epsilon_timesteps": 100000,
        },
        "horizon": 512, # adv persuit.-> horizon can not be greater than max_cycles (if it's greater evaluate() will not compute statistics for adversary pursuit)
        "buffer_size": 128,
        "evaluation_config": { 
            "explore": False,  # select actions greedily. do not explore
            "record_env": "videos",
            "render_env": False,
        },
        # "record_env": "videos",
        # "render_env": False,
        "callbacks": CustomMetricCallbacks,
    })
    # set environment config parameters based on difficulty
    args_dict = dict()
    if env_name in env_custom_args:
        env_args = env_custom_args.get(env_name)
        if len(env_args) > difficulty:
            args_dict = env_args[difficulty]
        elif len(env_args) > 0:
            args_dict = env_args[-1]
    config.update({
        "env_config": {"name": env_name, "args":args_dict},
    })

    update_config(env_name, alg_name, config)
    with open(f"{output_dir}/args.log", "w") as f:
        f.write(str(config))

    # intantiate trainer
    ray.init(num_gpus=1, local_mode=True)
    agent = TrainerClass(env=env_name, config=config)

    # run training
    # log header
    def train_with_saving_policy_stats(agent, step):
        logging.info("training_step,episode_reward_min,episode_reward_mean,episode_reward_max,episode_length_mean," +
                    "policy_reward_mean_prey,policy_reward_mean_predator," +
                    "policy_reward_sum_prey,policy_reward_sum_predator," +
                    "policy_reward_max_prey,policy_reward_max_predator," +
                    "policy_reward_min_prey,policy_reward_min_predator")
        for _ in range(step):
            result = agent.train()
            logging.info(
                ",".join(
                    map(
                        str,
                        [
                            result["training_iteration"],
                            result["episode_reward_min"],
                            result["episode_reward_mean"],
                            result["episode_reward_max"],
                            result["episode_len_mean"],
                            result["policy_reward_mean"].get("ag", None),
                            result["policy_reward_mean"].get("adv", None),
                            result["custom_metrics"].get("group_rewards_ag", None),
                            result["custom_metrics"].get("group_rewards_adv", None),
                            result["policy_reward_max"].get("ag", None),
                            result["policy_reward_max"].get("adv", None),
                            result["policy_reward_min"].get("ag", None),
                            result["policy_reward_min"].get("adv", None)
                        ]
                    )))

    def train_with_saving_episode_stats(agent, step):
        trial = 0
        logging.info("experiment_nr,training_step,episode_reward," +
                    "episode_reward_sum_prey," +
                    "episode_reward_sum_pred," +
                    "episode_length,"+
                    "episode_action_median_prey," +
                    "episode_action_median_pred")
        for _ in range(step):
            result = agent.train()
            # hist contains all of the data. log only the latest
            hist = result["hist_stats"]
            for i in range(-result["episodes_this_iter"], 0):
                logging.info(
                    ",".join(
                        map(
                            str,
                            [
                                trial, 
                                result["training_iteration"],
                                hist["episode_reward"][i],
                                hist["group_rewards_ag"][i],
                                hist["group_rewards_adv"][i],
                                hist["episode_lengths"][i],
                                hist["actions_ag_median"][i],
                                hist["actions_adv_median"][i],
                            ]
                        )))
                trial +=1
            # trial += result["episodes_this_iter"]
            # assert trial == len(hist["episode_reward"])

    # train_with_saving_episode_stats(agent, step)

    if debug_mode:
        train_with_saving_episode_stats(agent, step)
    else:
        try:
            # train
            train_with_saving_episode_stats(agent, step)
        except Exception as ex:
            with open(f"{output_dir}/error.log", "w") as f:
                f.write("Training failed, traceback:\n")
                traceback.print_exc(file=f)

    # save model after training
    try:
        agent.save(f"{output_dir}/")
        
        # test reloading the checkpoint saved
        _test_agent = TrainerClass(env=env_name, config=config)
        _test_agent.restore(f"{output_dir}/checkpoint_{step:06d}/checkpoint-{step}")
        
        # agent.export_model(export_formats=["h5", "checkpoint", "model"], export_dir=output_dir) # h5 not in the exportable model list
        # h5 not in the exportable model list
        for policy_id in config["multiagent"]["policies"].keys():
            agent.export_policy_model(f"{output_dir}/{policy_id}", policy_id=policy_id)
            # export_checkpoint() is not implemented for DQN 
            # agent.get_policy(policy_id).export_checkpoint(output_dir)
    except Exception as ex:
        with open(f"{output_dir}/error.log", "a") as f:
            f.write("Exporting model failed, traceback:\n")
            traceback.print_exc(file=f)        

    # run evaluation at the end of training
    try:
        result = agent.evaluate()
        with open(f"{output_dir}/eval_results.json", "w") as f:
            f.write(json.dumps(result, default=str))
    except Exception as ex:
        with open(f"{output_dir}/error.log", "a") as f:
            f.write("Evaluation failed, traceback:\n")
            traceback.print_exc(file=f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Run experiment")
    parser.add_argument(
        "-e", "--env-name", 
        choices=["simple_tag_v2", "adversarial_pursuit_v3"], 
        # default="adversarial_pursuit_v3"
        default="simple_tag_v2"
    )
    parser.add_argument("-d", "--env-difficulty", choices=[0, 1], default=1)
    parser.add_argument("-a", "--alg-name", choices=["MAVEN", "QMIX", "DQN"], default="DQN")
    parser.add_argument("-s", "--step", type=int, default=512)
    parser.add_argument("-o", "--output-dir", type=str, default=f"results/")
    parser.add_argument("--dbg", action="store_true", default=False)    
    args = parser.parse_args()
    
    main(vars(args))