# legged_gym+isaacgym_structure


## Training Pipeline Overview

The overview for the training pipeline of legged_gym + isaacgym/genesis combination is shown in the figure below:

![](./training_pipeline_overview.drawio.png)

## Environment Initialization

The environment initialization is achieved through `make_env()` function in `utils/task_registry.py`. The environment is defined by 2 files: `env.py` and `env_cfg.py`. (Here and after, `env` refers to the environment name, it can be `legged_robot`, `go2` or anything else.)

- The `env.py` file defines the environment task class, which contains the dynamics and rewards of the environment. 
- The `env_cfg.py` file defines parameters of environments and algorithms, such as `init_state`, `control`, `asset`, e.t.c.

The pipeline of environment initialization is shown in the figure below:

![](./environment_initialization_pipeline.drawio.png)

To get the environment class from class name, we need to register the environment and save the class info to `task_registry`. Environment registration is conducted in `envs/__init__.py`, where `task_registry` object is imported and used to register the environment.

## Algorithm Initialization

The algorithm initialization is achieved through `make_alg_runner()` in `utils/task_registry.py`. 

The **runner class** is `OnPolicyRunner` by default, which is defined in `rsl_rl/runners/on_policy_runner.py`. The runner class is responsible for defining the training loop and output log info.

Within the runner class, there are `algorithm`, `policy`, and `environment`. In the `learn()` function of runner class, the interaction between policy and environment, the optimization of policy, and the logging of training process are conducted.

The configuration of algorithm is defined in `EnvCfgPPO` class in `env_cfg.py`, which is further divided into subclasses: `policy`, `algorithm`, `runner`.

## Interact and Collect Data

The environment's apis for interaction with the agent are listed as below:

- `reset()`: reset the environment to initial state
- `get_observations()`: get observations after reset
- `step(actions)`: the policy's action takes effect on the environment, environment states update, and returns new `observation`、`rewards`、`termination signal`.

The below figure shows the pipeline of `reset` in legged_gym:

![](./reset_pipeline.drawio.png)

For `step` function, the pipeline is shown below:

![](./step_pipeline.drawio.png)

It should be noted that by default the observation buffer will contain noises(to simulate the real-world environment), the noise scales are defined in `LeggedRobotCfg/noise/noise_scales` class.

## Optimization

The optimization process is a regular policy gradient process, for each iteration, the runner will collect `num_envs*num_steps_per_env` data samples, and optimize the actor and critic networks.

## Logging

The log includes tensorboard log and terminal log. Tensorboard logs basically record reward values, performance info, training info. The terminal log includes the loss, reward and extra info.