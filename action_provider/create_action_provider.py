from action_provider.action_provider_dds import DDSActionProvider
from action_provider.action_provider_trajectory import TrajectoryActionProvider,create_trajectory_generator
from action_provider.action_provider_policy import PolicyActionProvider
from action_provider.action_provider_replay import FileActionProviderReplay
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
    
    elif args.action_source == "policy":
        # Use simplified policy provider to avoid GR00T dependency conflicts
        from action_provider.action_provider_policy_simple import SimplePolicyActionProvider
        return SimplePolicyActionProvider(
            checkpoint_path=getattr(args, 'checkpoint_path', None),
            device=getattr(args, 'policy_device', 'cuda')
        )
    elif args.action_source == "replay":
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