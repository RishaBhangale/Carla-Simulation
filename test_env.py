"""
Simple test script for the CarEnv reinforcement learning environment.
This demonstrates how to use the environment with random actions.
"""

import random
from carla_env import CarEnv

# Constants for actions
STRAIGHT = 0
LEFT = 1
RIGHT = 2


def main():
    """
    Test the CarEnv by taking random actions and printing rewards.
    """
    print("Initializing Carla environment...")
    print("Make sure CarlaUE4.exe is running!")
    
    # Create the environment
    env = CarEnv()
    
    try:
        # Number of episodes to run
        num_episodes = 3
        
        for episode in range(num_episodes):
            print(f"\n=== Episode {episode + 1}/{num_episodes} ===")
            
            # Reset the environment
            observation = env.reset()
            print(f"Environment reset. Observation shape: {observation.shape}")
            
            done = False
            total_reward = 0
            step_count = 0
            
            # Run until episode is done
            while not done:
                # Take a random action
                action = random.choice([STRAIGHT, LEFT, RIGHT])
                action_name = {STRAIGHT: "STRAIGHT", LEFT: "LEFT", RIGHT: "RIGHT"}[action]
                
                # Execute the action
                observation, reward, done, info = env.step(action)
                
                total_reward += reward
                step_count += 1
                
                print(f"Step {step_count}: Action={action_name}, Reward={reward}, Done={done}, Total Reward={total_reward}")
                
                if done:
                    print(f"\nEpisode finished!")
                    print(f"Total steps: {step_count}")
                    print(f"Total reward: {total_reward}")
                    if len(env.collision_hist) > 0:
                        print("Episode ended due to collision!")
                    else:
                        print("Episode ended due to time limit.")
        
        print("\n=== Test Complete ===")
        
    finally:
        # Clean up actors
        print("\nCleaning up actors...")
        for actor in env.actor_list:
            actor.destroy()
        print("Done!")


if __name__ == "__main__":
    main()
