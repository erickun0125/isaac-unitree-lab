from action_provider.action_provider_dds import DDSActionProvider
from action_provider.action_provider_trajectory import TrajectoryActionProvider, create_trajectory_generator, create_trajectory_generator2
from action_provider.action_provider_IK_controller import IKControllerActionProvider
from action_provider.action_provider_policy import PolicyActionProvider
# from action_provider.action_provider_replay import FileActionProviderReplay  # lazy-imported inside branch
from action_provider.action_provider_wholebody_dds import DDSWholebodyActionProvider
from pathlib import Path


def create_action_provider(env,args):
    """create action provider based on parameters"""
    if args.action_source == "dds":
        return DDSActionProvider(
            env=env,
            robot_type=args.robot_type,
            enable_gripper=args.enable_gripper_dds, 
            enable_dex3=args.enable_dex3_dds,
            enable_inspire=args.enable_inspire_dds
        )
    elif args.action_source == "dds_wholebody":
        return DDSWholebodyActionProvider(
            env=env,
            robot_type=args.robot_type,
            enable_gripper=args.enable_gripper_dds, 
            enable_dex3=args.enable_dex3_dds,
            enable_inspire=args.enable_inspire_dds
        )
    elif args.action_source == "trajectory":
        trajectory_gen = create_trajectory_generator()
        return TrajectoryActionProvider(trajectory_gen)
    elif args.action_source == "trajectory_2":
        trajectory_gen = create_trajectory_generator2()
        return TrajectoryActionProvider(trajectory_gen)

    elif args.action_source == "ik_controller":
        return IKControllerActionProvider()
    
    elif args.action_source == "policy":
        # Try to use GR00T policy first, fallback to simple policy
        try:
            from action_provider.action_provider_gr00t import GR00TActionProvider
            if args.checkpoint_path and args.checkpoint_path != "dummy_policy":
                print(f"Using GR00T policy from: {args.checkpoint_path}")
                # Get task description from args, with fallback
                task_description = getattr(args, 'task_description', "Pick up the cylinder and place it in the target location")
                print(f"Task description: {task_description}")
                return GR00TActionProvider(
                    checkpoint_path=args.checkpoint_path,
                    device=args.policy_device,
                    task_description=task_description
                )
            else:
                print("No checkpoint path provided, using simple policy instead")
                raise ImportError("No checkpoint provided")
        except ImportError as e:
            print(f"GR00T policy not available ({e}), falling back to simple policy")
            from action_provider.action_provider_policy_simple import SimplePolicyActionProvider
            return SimplePolicyActionProvider(
                checkpoint_path=args.checkpoint_path,
                device=args.policy_device
            )
    elif args.action_source == "replay":
        # Lazy import to avoid EpisodeWriter/rich dependency unless needed
        from action_provider.action_provider_replay import FileActionProviderReplay
        return FileActionProviderReplay(             
                                        env=env,
                                        robot_type=args.robot_type,
                                        enable_gripper=args.enable_gripper_dds, 
            enable_dex3=args.enable_dex3_dds,generate_data=args.generate_data,generate_data_dir=args.generate_data_dir,rerun_log=args.rerun_log)
    elif args.action_source == "keyboard":
        from action_provider.action_provider_keyboard import KeyboardActionProvider
        return KeyboardActionProvider()
    else:
        print(f"unknown action source: {args.action_source}")
        return None