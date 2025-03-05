# How to play policies

The direct file for starting playing is `legged_gym/scripts/play.py`. You can run `python play.py` to see the visualization results.

It can be separated into several parts:

1. override some parameters for testing
2. prepare environment
3. agent-env interaction loop

```python
def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1) # reduce num_envs to 1 env
    env_cfg.terrain.num_rows = 1
    env_cfg.terrain.num_cols = 1
    env_cfg.terrain.border_size = 10.0
    env_cfg.terrain.static_friction = 0.0
    env_cfg.terrain.dynamic_friction = 0.0
    env_cfg.terrain.restitution = 0.0
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.selected = True
    env_cfg.noise.add_noise = True

    env_cfg.env.test = True
    env_cfg.env.episode_length_s = 20
    env_cfg.viewer.debug_viz = True
    #----- prepare environment -----#
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    estimator_input, critic_obs = env.get_observations()
    
    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    estimator = ppo_runner.get_inference_estimator(device=env.device)
    
    #----- Logger config -----#
    logger = Logger(env.dt)
    robot_index = 0
    joint_index = 2  # FL_calf
    stop_state_log = 400
    
    #---------- FOLLOW_ROBOT Camera Config ----------#
    camera_lookat_follow = np.array(env_cfg.viewer.lookat)
    camera_deviation_follow = np.array([1., 0., 0.])
    camera_position_follow = camera_lookat_follow - camera_deviation_follow
    
    # export policy as a jit module (used to run it from C++)
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'estimator')
        export_estimator_as_jit(estimator, path)
        print("Exported estimator network as jit script to: ", path)
    
    #---------- Agent Env Interaction Loop ----------#
    for i in range(10*int(env.max_episode_length)):
        estimator_output = estimator(estimator_input)
        actor_obs = torch.cat((estimator_input, estimator_output), dim=-1)
        policy_actions = policy(actor_obs.detach())
        # actions = torch.zeros_like(policy_actions)
        estimator_input, estimator_true_value, critic_obs, _, rews, dones, infos = env.step(policy_actions.detach())
        
        if FOLLOW_ROBOT:
            # refresh where camera looks at(robot 0 base)
            camera_lookat_follow = env.root_states[robot_index, 0:3].cpu().numpy()
            # refresh camera's position
            camera_position_follow = camera_lookat_follow - camera_deviation_follow
            env.set_camera(camera_position_follow, camera_lookat_follow)
            
        #---------- logging ----------#
        if i < stop_state_log:
            logger.log_states({
                
                ## log to plot ##
                # joint desired pos, actual pos, default pos
                "desired_left_hip_dof_pos": env.actions[robot_index, 0].item()*env_cfg.control.action_scale+env.default_dof_pos[robot_index, 0].item(),
                "desired_left_thigh_dof_pos": env.actions[robot_index, 1].item()*env_cfg.control.action_scale+env.default_dof_pos[robot_index, 1].item(),
            })
        elif i == stop_state_log:
            # pass
            logger.plot_states()
            # logger.save_data_to_xlsx()
        

if __name__ == '__main__':
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    MOVE_CAMERA = False
    FOLLOW_ROBOT = False
    args = get_args()
    play(args)
```

Similarly, you can specify the task using `--task` arg.

To specify the checkpoint model you want to run, modify `train_cfg.runner.load_run` and `train_cfg.runner.checkpoint` before `make_alg_runner`.

## How is playing different from training

The primary goal for playing is to see and evaluate the performance of the policy. By overriding cfg parameters (`num_envs`, `curriculum`, `num_terrains`, etc), the environment configuration will be changed.

Also, we can add some operations like following robots, exporting policies as jit modules, recording frames or printing some info which may not be possible in training. Because in training we have thousands of environments running simultaneously, and it's impractical to see any pattern in a tensor with a dimension length of thousands.

