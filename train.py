"""
Training script for DQN Agent on Carla Self-Driving Car.
Part 5: Reinforcement Learning in Action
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
from dqn_agent import DQNAgent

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
    print("CARLA RL AGENT TRAINING")
    print("=" * 60)
    print(f"Episodes: {EPISODES}")
    print(f"Epsilon: {EPSILON_INITIAL} -> {MIN_EPSILON} (decay: {EPSILON_DECAY})")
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
    agent.get_qs(np.ones((env.im_height, env.im_width, 3)))
    print("✓ Model warmed up and ready")

    # Initialize epsilon
    epsilon = EPSILON_INITIAL

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    # Iterate over episodes
    for episode in tqdm(range(1, EPISODES + 1), ascii=True, unit='episodes'):
        
        # Reset environment
        env.collision_hist = []

        # Update tensorboard step every episode
        agent.tensorboard.step = episode

        # Restarting episode - reset episode reward and step number
        episode_reward = 0
        step = 1

        # Reset environment and get initial state
        current_state = env.reset()

        # Reset flag and start iterating until episode ends
        done = False
        episode_start = time.time()

        # Play for given number of seconds only
        while True:
            
            # Epsilon-greedy action selection
            if np.random.random() > epsilon:
                # Exploit: Get action from Q values (model prediction)
                action = np.argmax(agent.get_qs(current_state))
            else:
                # Explore: Get random action
                action = np.random.randint(0, 3)
                # Random action takes no time, so add delay matching 60 FPS
                time.sleep(1/FPS)

            # Execute action in environment
            new_state, reward, done, _ = env.step(action)

            # Accumulate episode reward
            episode_reward += reward

            # Update replay memory with this transition
            agent.update_replay_memory((current_state, action, reward, new_state, done))

            # Move to next state
            current_state = new_state
            step += 1

            # Break if episode is done
            if done:
                break

        # End of episode - destroy actors
        for actor in env.actor_list:
            actor.destroy()

        # Append episode reward to list and log stats
        ep_rewards.append(episode_reward)
        
        # Log stats every AGGREGATE_STATS_EVERY episodes
        if not episode % AGGREGATE_STATS_EVERY or episode == 1:
            average_reward = sum(ep_rewards[-AGGREGATE_STATS_EVERY:]) / len(ep_rewards[-AGGREGATE_STATS_EVERY:])
            min_reward = min(ep_rewards[-AGGREGATE_STATS_EVERY:])
            max_reward = max(ep_rewards[-AGGREGATE_STATS_EVERY:])
            
            # Update TensorBoard
            agent.tensorboard.update_stats(
                reward_avg=average_reward,
                reward_min=min_reward,
                reward_max=max_reward,
                epsilon=epsilon
            )

            # Save model if minimum reward is good enough
            if min_reward >= MIN_REWARD:
                model_name = f'models/Xception__{max_reward:_>7.2f}max_{average_reward:_>7.2f}avg_{min_reward:_>7.2f}min__{int(time.time())}.model'
                agent.model.save(model_name)
                print(f"\n✓ Model saved: {model_name}")

        # Decay epsilon
        if epsilon > MIN_EPSILON:
            epsilon *= EPSILON_DECAY
            epsilon = max(MIN_EPSILON, epsilon)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    # Set termination flag for training thread and wait for it to finish
    print("\nShutting down training thread...")
    agent.terminate = True
    trainer_thread.join()
    print("✓ Training thread terminated")

    # Save final model
    final_model_name = f'models/Xception_FINAL__{max_reward:_>7.2f}max_{average_reward:_>7.2f}avg_{min_reward:_>7.2f}min__{int(time.time())}.model'
    agent.model.save(final_model_name)
    print(f"\n✓ Final model saved: {final_model_name}")

    print("\n" + "=" * 60)
    print("TRAINING SESSION SUMMARY")
    print("=" * 60)
    print(f"Total Episodes: {EPISODES}")
    print(f"Final Epsilon: {epsilon:.6f}")
    print(f"Final Average Reward: {average_reward:.2f}")
    print(f"Final Min Reward: {min_reward:.2f}")
    print(f"Final Max Reward: {max_reward:.2f}")
    print("\nView training progress:")
    print("  tensorboard --logdir=logs/")
    print("=" * 60)
