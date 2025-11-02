"""
Training script for DQN Agent with 64x3 CNN on Carla Self-Driving Car.
Part 6: Implements lessons learned from long-term training
- Uses simplified 64x3 CNN architecture (3M params vs 23M)
- Includes speed input to the network
- Balanced reward function (-1 collision vs -200)
"""

import glob
import os
import sys
import random
import time
import numpy as np
import cv2
import math
from collections import deque
from threading import Thread
from tqdm import tqdm

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

# Import TensorFlow with GPU memory configuration
import tensorflow as tf

# Configure GPU memory growth to prevent allocation issues
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU configuration note: {e}")

# Import agent and environment
from carla_env import CarEnv
from dqn_agent_64x3 import DQNAgent

# Import configuration
from config import (
    EPISODES, AGGREGATE_STATS_EVERY, MIN_REWARD,
    EPSILON_INITIAL, EPSILON_DECAY, MIN_EPSILON,
    MEMORY_FRACTION
)


if __name__ == '__main__':
    # Target FPS for the agent
    FPS = 60
    
    # For episode reward statistics
    ep_rewards = [-200]

    # For more reproducible results
    random.seed(1)
    np.random.seed(1)
    tf.random.set_seed(1)

    # Create models folder if it doesn't exist
    if not os.path.isdir('models'):
        os.makedirs('models')

    # GPU memory management (if using GPU)
    try:
        # TensorFlow 2.x
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
    except:
        # TensorFlow 1.x or no GPU
        pass

    print("=" * 60)
    print("CARLA RL AGENT TRAINING - 64x3 CNN ARCHITECTURE")
    print("=" * 60)
    print(f"Architecture: 64x3 CNN with speed input (~3M parameters)")
    print(f"Episodes: {EPISODES}")
    print(f"Epsilon: {EPSILON_INITIAL} -> {MIN_EPSILON} (decay: {EPSILON_DECAY})")
    print(f"Rewards: +1 (good), -1 (slow), -1 (collision)")
    print(f"Models will be saved to: models/")
    print(f"Logs will be saved to: logs/")
    print("=" * 60)

    # Create agent and environment
    print("\nInitializing agent and environment...")
    agent = DQNAgent()
    env = CarEnv()
    print("✓ Agent and environment ready")

    # Start training thread and wait for training to be initialized
    print("\nStarting training thread...")
    trainer_thread = Thread(target=agent.train_in_loop, daemon=True)
    trainer_thread.start()
    
    while not agent.training_initialized:
        time.sleep(0.01)
    print("✓ Training thread initialized")

    # Initialize predictions - first prediction takes longer due to initialization
    print("\nWarming up model...")
    agent.get_qs((np.ones((env.im_height, env.im_width, 3)), 0))
    print("✓ Model warmed up and ready")

    # Initialize epsilon
    epsilon = EPSILON_INITIAL

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print("\nThis may take several hours/days for good results.")
    print("Press Ctrl+C to stop training early.\n")

    # Iterate over episodes
    for episode in tqdm(range(1, EPISODES + 1), ascii=True, unit='episodes'):
        
        # Update tensorboard step
        env.collision_hist = []
        agent.tensorboard.step = episode

        # Reset episode variables
        episode_reward = 0
        step = 1
        current_state = env.reset()

        done = False
        episode_start = time.time()

        # Episode loop
        while True:
            
            # Epsilon-greedy action selection
            if np.random.random() > epsilon:
                # Exploit: Get action from Q network
                action = np.argmax(agent.get_qs(current_state))
            else:
                # Explore: Get random action
                action = np.random.randint(0, 3)
                # This takes no time, so we add a delay matching our target FPS
                time.sleep(1/FPS)

            # Execute action and observe new state and reward
            new_state, reward, done, _ = env.step(action)

            episode_reward += reward

            # Update replay memory
            agent.update_replay_memory((current_state, action, reward, new_state, done))

            current_state = new_state
            step += 1

            if done:
                break

        # Log episode statistics
        # End of episode - destroy actors (cleanup)
        for actor in env.actor_list:
            actor.destroy()

        # Append episode reward to list
        ep_rewards.append(episode_reward)
        
        # Calculate aggregate statistics
        if not episode % AGGREGATE_STATS_EVERY or episode == 1:
            average_reward = sum(ep_rewards[-AGGREGATE_STATS_EVERY:])/len(ep_rewards[-AGGREGATE_STATS_EVERY:])
            min_reward = min(ep_rewards[-AGGREGATE_STATS_EVERY:])
            max_reward = max(ep_rewards[-AGGREGATE_STATS_EVERY:])
            
            # Log to TensorBoard
            agent.tensorboard.update_stats(
                reward_avg=average_reward, 
                reward_min=min_reward, 
                reward_max=max_reward, 
                epsilon=epsilon
            )

            # Save model if it meets minimum reward threshold
            if min_reward >= MIN_REWARD:
                model_path = f'models/{agent.MODEL_NAME}__{max_reward:_>7.2f}max_{average_reward:_>7.2f}avg_{min_reward:_>7.2f}min__{int(time.time())}.model'
                try:
                    # Try saving with .keras format (more compatible)
                    agent.model.save(model_path.replace('.model', '.keras'))
                    print(f"\n✓ Model saved: {model_path.replace('.model', '.keras')}")
                except Exception as e:
                    # Fallback: save weights only
                    weights_path = model_path.replace('.model', '.weights.h5')
                    agent.model.save_weights(weights_path)
                    print(f"\n✓ Model weights saved: {weights_path}")
                    print(f"  (Full model save failed, saved weights only)")

        # Decay epsilon
        if epsilon > MIN_EPSILON:
            epsilon *= EPSILON_DECAY
            epsilon = max(MIN_EPSILON, epsilon)

    # Set termination flag for training thread
    agent.terminate = True
    trainer_thread.join()
    
    # Wait for training thread to finish
    agent.terminate = True

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nFinal epsilon: {epsilon:.4f}")
    print(f"Final average reward (last {AGGREGATE_STATS_EVERY} episodes): {average_reward:.2f}")
    print(f"\nModels saved in: models/")
    print(f"TensorBoard logs saved in: logs/")
    print("\nTo visualize training progress:")
    print("  tensorboard --logdir=logs/")
    print("\nTo test your model:")
    print("  python play_64x3.py")
