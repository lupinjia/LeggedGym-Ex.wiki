# How to train policies in legged_gym

The direct file for starting training is `legged_gym/scripts/train.py`

```python
def train(args):
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == '__main__':
    args = get_args()
    train(args)
```
Here, it creates the env (environment) and alg_runner (algorithm runner) and starts the learning session. 

We have known that in a reinforcement learning context, a policy (or agent) will interact with an environment continuously to collect data and conduct optimization. In the locomotion learning context, the policy can be seen as the locomotion controller, and the environment is the robot hardware and physical world (simulation or real world).

## Select the env to be trained

An argument `--task` has been defined in `utils/helpers.py`

```python
{"name": "--task", "type": str, "default": "go2", "help": "Resume training or start testing from a checkpoint. Overrides config file if provided."},
```

To run a different task, you can specify it when executing `train.py`: `python train.py --task=your_desired_task`

## Files that define environment behaviors

We have shown in [overall_structure](https://github.com/lupinjia/genesis_lr/wiki/overall_structure) that an environment is defined by 2 files: `env.py` and `env_cfg.py`.

Here, we take `go2` env for example. `go2.py` and `go2_config.py` are the 2 files that define `go2` env. 

For `env.py`, the basic functions of it are `step()`, `get_observation()`, `get_privileged_observation()`, `reset_idx()`, `reset()`. They are defined in `base_task.py` and overriden by inherited classes. The concrete dynamics for generic legged robots are defined in `legged_robot.py`. For a specific robot, like go2, we just override some of the functions in `go2.py` to satisfy go2-specific configurations.

For `env_cfg.py`, we can directly look over `legged_robot_config.py`. It has defined some nested classes like `env`, `terrain`, `commands`, `init_state`, etc. We explain some of the components below:

- `env`: define some basic parameters for environment
  - `num_envs`: number of parallel environments
  - `num_observations`: length of actor observation
  - `num_privileged_obs`: length of privileged observation. If None, the observation of the critic will be the same as the actor.
- `terrain`: define parameters for terrains
  - `mesh_type`: plane, heightfield or trimesh. Heightfield and trimesh can both represent self-defined rough terrains.
  - `curriculum`: Whether enable the terrain curriculum, see `utils/terrain.py`
  - `friction`: Coefficient of friction for the terrain. This is share among all environments.
  - `measure_heights`: Whether to measure heights of sampling points. If True, the observation of the actor will add height_points, and the length of height_points is `len(measured_points_x)*len(measured_points_y)`.
  - `measured_points_x`: Sampling points along the x axis. 
  - `measure_points_y`: Sampling points along the y axis.
  - `terrain_length/width`: Length/Width for each subterrain.
- `commands`: parameters for commands input to the policy.
  - `curriculum`: Whether to enable command curriculum (extend the command range after tracking_lin_vel reward has reached a threshold)
- `asset`: parameter related to robot asset(urdf, mjcf etc)
  - `penalize_contacts_on`: Specify links that will be penalized to not collide with the ground via collision reward.
  - `terminated_after_contacts_on`: Sepcify links that will cause termination of the episode after colliding with the ground.
- `domain_rand`: Domain randomization terms that will take effect on environments. The detailed behavior of each domain randomization term is defined in `env.py`.
- `rewards`
  - `scales`: Scales of reward components. The bigger the absolute value of it is, the more powerful it will be to the policy.

In `EnvCfgPPO.runner` class, `load_run` specifies the directory of checkpoint models, `checkpoint` specifies which checkpoint model to execute. To test the checkpoint model, `resume` must be True.

## The basic logic of training

Basically, the logic of training using legged_gym is the same as [gymnasium](https://github.com/openai/gym). And we can say that legged_gym has adopted some standards in gym (gymnasium).

The basic steps of training in gym are shown below, and the key interfaces of gym and legged_gym are nearly the same:

```python
for i_episode in range(num_episodes): # train for a duration of num_episodes
                # each episode
                episode_return = 0
                transition_dict = {
                    "states":[],
                    "actions":[],
                    "next_states":[],
                    "rewards":[],
                    "dones":[]
                }
                # reset environment
                state, _ = env.reset()
                terminated, truncated = False, False
                while not terminated and not truncated: # interaction loop
                    # select action
                    action = agent.take_action(state)
                    # step the environment
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    # store transition
                    transition_dict["states"].append(state)
                    transition_dict["actions"].append(action)
                    transition_dict["next_states"].append(next_state)
                    transition_dict["rewards"].append(reward)
                    transition_dict["dones"].append(terminated)
                    # update state
                    state = next_state
                    episode_return += reward
                # episode finished
                return_list.append(episode_return)
                # update agent
                agent.update(transition_dict)
                # show mean return of last 10 episodes, every 10 episodes
                if (i_episode+1) % 10 == 0:
                    pbar.set_postfix({
                        "episode":
                        "%d" % (int(num_episodes/10)*i+i_episode+1),
                        "return":
                        "%.3f" % (np.mean(return_list[-10:]))
                    })
                # update pbar
                pbar.update(1)
    # return some useful info
    return return_list
```