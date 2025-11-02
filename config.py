"""
Configuration file for Carla Reinforcement Learning Environment.
Adjust these settings to customize the environment behavior.
"""

# ============================================================================
# DISPLAY SETTINGS
# ============================================================================

# Show camera preview window during training/testing
SHOW_PREVIEW = False

# ============================================================================
# CAMERA SETTINGS
# ============================================================================

# Camera image dimensions
IMG_WIDTH = 640
IMG_HEIGHT = 480

# Camera field of view in degrees
CAMERA_FOV = 110

# Camera position relative to vehicle
CAMERA_X = 2.5  # Forward (meters)
CAMERA_Y = 0.0  # Right (meters)
CAMERA_Z = 0.7  # Up (meters)

# ============================================================================
# EPISODE SETTINGS
# ============================================================================

# Maximum duration of each episode in seconds
SECONDS_PER_EPISODE = 10

# ============================================================================
# ACTION SETTINGS
# ============================================================================

# Steering amount (1.0 = full turn, 0.5 = half turn, etc.)
STEER_AMT = 1.0

# Throttle amount when moving (capped for 30 km/h max speed)
THROTTLE_AMT = 0.3  # Reduced from 1.0 to limit speed to ~30 km/h

# Maximum target speed (km/h)
MAX_SPEED = 30

# ============================================================================
# REWARD SETTINGS
# ============================================================================

# Minimum speed (km/h) to get positive reward
MIN_REWARD_SPEED = 20  # Reduced from 50 to match new speed cap

# Reward for good driving (speed >= MIN_REWARD_SPEED)
# IMPROVED: Changed from original values to avoid exploding Q values
REWARD_GOOD = 1

# Penalty for slow driving (speed < MIN_REWARD_SPEED)
# IMPROVED: Changed from original values to avoid exploding Q values
REWARD_SLOW = -1

# Penalty for collision
# IMPROVED: Changed from -200 to -1 to avoid Q value explosions (Part 6)
REWARD_COLLISION = -1

# ============================================================================
# CARLA CONNECTION SETTINGS
# ============================================================================

# Carla server host
CARLA_HOST = 'localhost'

# Carla server port
CARLA_PORT = 2000

# Connection timeout in seconds
CARLA_TIMEOUT = 10.0

# ============================================================================
# VEHICLE SETTINGS
# ============================================================================

# Vehicle model to use (blueprint filter)
VEHICLE_MODEL = 'model3'  # Tesla Model 3

# Time to wait after vehicle spawn (allows vehicle to settle)
SPAWN_DELAY = 4.0

# ============================================================================
# REINFORCEMENT LEARNING SETTINGS (Part 4 - DQN Agent)
# ============================================================================

# Replay memory settings
REPLAY_MEMORY_SIZE = 5_000
MIN_REPLAY_MEMORY_SIZE = 1_000

# Batch sizes
MINIBATCH_SIZE = 16
PREDICTION_BATCH_SIZE = 1
TRAINING_BATCH_SIZE = MINIBATCH_SIZE // 4

# Target model update frequency (episodes)
UPDATE_TARGET_EVERY = 5

# Model architecture name
# Options: "Xception" (23M params) or "64x3" (3M params, recommended)
MODEL_NAME = "64x3"  # IMPROVED: Simpler model avoids overfitting (Part 6)

# Memory fraction for GPU (if using GPU)
MEMORY_FRACTION = 0.8

# Reward threshold for episode success
MIN_REWARD = -200

# Number of episodes to train
EPISODES = 100

# Discount factor for future rewards (gamma)
DISCOUNT = 0.99

# Exploration settings
EPSILON_INITIAL = 1.0
EPSILON_DECAY = 0.95  # Can use 0.9975 for slower decay
MIN_EPSILON = 0.001

# Statistics logging frequency (episodes)
AGGREGATE_STATS_EVERY = 10

# ============================================================================
# DEBUGGING
# ============================================================================

# Print debug information
DEBUG = False

# Save episode statistics
SAVE_STATS = False

# Directory to save statistics
STATS_DIR = './episode_stats'
