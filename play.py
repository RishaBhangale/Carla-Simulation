"""
Play script to visualize trained DQN agent driving in Carla.
Loads a saved model and shows the agent in action.
"""

import glob
import os
import sys
import random
from collections import deque
import numpy as np
import cv2
import time

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

# Import TensorFlow
import tensorflow as tf
from tensorflow.keras.models import load_model

# Import environment
from carla_env import CarEnv
from config import MEMORY_FRACTION


# ============================================================================
# CONFIGURATION - EDIT THIS
# ============================================================================

# Path to your trained model
# Set to None to automatically use the latest model
MODEL_PATH = None  # Will auto-select latest model

# Or specify a specific model:
# MODEL_PATH = 'models/Xception_FINAL___-22.00max_-131.70avg_-205.00min__1761804065.model'

# Show preview window
SHOW_PREVIEW = True

# ============================================================================


def get_latest_model():
    """Find the most recent model file in the models directory."""
    if not os.path.exists('models'):
        return None
    
    models = [f for f in os.listdir('models') if f.endswith('.model')]
    if not models:
        return None
    
    # Sort by modification time, most recent first
    models_with_time = [(m, os.path.getmtime(os.path.join('models', m))) for m in models]
    models_with_time.sort(key=lambda x: x[1], reverse=True)
    
    return os.path.join('models', models_with_time[0][0])


if __name__ == '__main__':

    print("=" * 60)
    print("CARLA RL AGENT - PLAY MODE")
    print("=" * 60)

    # Auto-select model if not specified
    if MODEL_PATH is None:
        MODEL_PATH = get_latest_model()
        if MODEL_PATH:
            print(f"\n✓ Auto-selected latest model: {MODEL_PATH}")
        else:
            print("\n✗ ERROR: No trained models found in models/ directory")
            print("\nPlease train a model first using: python train.py")
            sys.exit(1)

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n✗ ERROR: Model not found at: {MODEL_PATH}")
        print("\nAvailable models:")
        if os.path.exists('models'):
            models = [f for f in os.listdir('models') if f.endswith('.model')]
            if models:
                for model in models:
                    print(f"  - models/{model}")
            else:
                print("  No models found in models/ directory")
        else:
            print("  models/ directory does not exist")
        print("\nPlease train a model first using: python train.py")
        print("Or update MODEL_PATH in this script to point to your model.")
        sys.exit(1)

    # GPU memory management
    try:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
    except:
        pass

    # Load the model
    print(f"\nLoading model from: {MODEL_PATH}")
    try:
        model = load_model(MODEL_PATH)
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        sys.exit(1)

    # Create environment
    print("\nInitializing Carla environment...")
    print("Make sure Carla server is running!")
    try:
        env = CarEnv()
        print("✓ Environment initialized")
    except Exception as e:
        print(f"✗ Error initializing environment: {e}")
        print("\nMake sure Carla server (CarlaUE4.exe) is running!")
        sys.exit(1)

    # For agent speed measurements - keeps last 60 frametimes
    fps_counter = deque(maxlen=60)

    # Initialize predictions - first prediction takes longer
    print("\nWarming up model...")
    model.predict(np.ones((1, env.im_height, env.im_width, 3)))
    print("✓ Model ready")

    print("\n" + "=" * 60)
    print("AGENT DRIVING - Press Ctrl+C to stop")
    print("=" * 60)

    episode_num = 0

    # Loop over episodes
    try:
        while True:
            episode_num += 1
            print(f'\n=== Episode {episode_num} ===')

            # Reset environment and get initial state
            current_state = env.reset()
            env.collision_hist = []

            done = False
            step_num = 0
            episode_reward = 0

            # Loop over steps in episode
            while True:
                step_num += 1

                # For FPS counter
                step_start = time.time()

                # Show current frame if enabled
                if SHOW_PREVIEW:
                    cv2.imshow(f'Agent View - Episode {episode_num}', current_state)
                    cv2.waitKey(1)

                # Predict action based on current state
                qs = model.predict(np.array(current_state).reshape(-1, *current_state.shape)/255)[0]
                action = np.argmax(qs)

                # Action names for display
                action_names = {0: "LEFT ", 1: "STRAIGHT", 2: "RIGHT"}

                # Step environment
                new_state, reward, done, _ = env.step(action)
                episode_reward += reward

                # Set current state for next loop iteration
                current_state = new_state

                # Calculate and display FPS
                frame_time = time.time() - step_start
                fps_counter.append(frame_time)
                fps = len(fps_counter) / sum(fps_counter) if sum(fps_counter) > 0 else 0

                # Print status
                print(f'Step {step_num:3d} | FPS: {fps:>5.1f} | '
                      f'Q-values: [{qs[0]:>6.2f}, {qs[1]:>6.2f}, {qs[2]:>6.2f}] | '
                      f'Action: {action_names[action]} | '
                      f'Reward: {reward:>4d} | '
                      f'Total: {episode_reward:>5d}')

                # If done - agent crashed or time limit reached
                if done:
                    if len(env.collision_hist) > 0:
                        print(f'\n✗ Episode ended - COLLISION after {step_num} steps')
                    else:
                        print(f'\n✓ Episode ended - TIME LIMIT reached after {step_num} steps')
                    print(f'  Total Reward: {episode_reward}')
                    break

            # Destroy actors at end of episode
            for actor in env.actor_list:
                actor.destroy()

            # Small delay before next episode
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError during playback: {e}")
    finally:
        # Cleanup
        print("\nCleaning up...")
        try:
            for actor in env.actor_list:
                actor.destroy()
        except:
            pass
        cv2.destroyAllWindows()
        print("✓ Cleanup complete")

        print("\n" + "=" * 60)
        print(f"Completed {episode_num} episode(s)")
        print("=" * 60)
