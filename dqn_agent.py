"""
DQN (Deep Q-Network) Agent for self-driving car in Carla.
Part 4 of the tutorial series.
"""

import random
import time
import numpy as np
from collections import deque
import tensorflow as tf
from tensorflow.keras.applications.xception import Xception
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import TensorBoard

# Import configuration
from config import (
    IMG_WIDTH, IMG_HEIGHT,
    REPLAY_MEMORY_SIZE, MIN_REPLAY_MEMORY_SIZE,
    MINIBATCH_SIZE, PREDICTION_BATCH_SIZE, TRAINING_BATCH_SIZE,
    UPDATE_TARGET_EVERY, MODEL_NAME,
    DISCOUNT, EPSILON_INITIAL, DEBUG
)


class ModifiedTensorBoard(TensorBoard):
    """
    Modified TensorBoard callback to control logging frequency.
    Overrides default behavior to log per episode rather than per batch.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.step = 1
        self.writer = None
        self._log_write_dir = None

    def set_model(self, model):
        """Set the model and initialize writer."""
        super().set_model(model)
        
        if self.writer is None:
            self.writer = tf.summary.create_file_writer(self.log_dir)
            self._log_write_dir = self.log_dir

    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        self.update_stats(**logs)

    def on_batch_end(self, batch, logs=None):
        """Override to prevent per-batch logging."""
        pass

    def on_train_end(self, _):
        """Override to prevent default logging at training end."""
        pass

    def on_train_begin(self, logs=None):
        """Override to prevent issues with _train_step attribute."""
        pass

    def update_stats(self, **stats):
        """Manually update TensorBoard stats."""
        if self.writer is None:
            self.writer = tf.summary.create_file_writer(self.log_dir)
            
        with self.writer.as_default():
            for key, value in stats.items():
                tf.summary.scalar(key, value, step=self.step)
            self.writer.flush()


class DQNAgent:
    """
    Deep Q-Network agent for reinforcement learning.
    Uses Xception as the base model with custom output layer.
    """

    def __init__(self):
        """Initialize the DQN agent with model, replay memory, and training parameters."""
        
        # Main model - gets trained every step
        self.model = self.create_model()
        
        # Target model - used for predictions, updated every N steps
        self.target_model = self.create_model()
        self.target_model.set_weights(self.model.get_weights())

        # Replay memory for experience replay
        self.replay_memory = deque(maxlen=REPLAY_MEMORY_SIZE)

        # TensorBoard for visualization
        self.tensorboard = ModifiedTensorBoard(log_dir=f"logs/{MODEL_NAME}-{int(time.time())}")
        
        # Counters and flags
        self.target_update_counter = 0  # Track when to update target model
        self.terminate = False  # Should we quit training?
        self.last_logged_episode = 0
        self.training_initialized = False  # Waiting for TF to initialize

        if DEBUG:
            print("DQN Agent initialized")
            print(f"Replay memory size: {REPLAY_MEMORY_SIZE}")
            print(f"Minibatch size: {MINIBATCH_SIZE}")

    def create_model(self):
        """
        Create the neural network model using Xception as base.
        
        Returns:
            Model: Compiled Keras model
        """
        # Use Xception as base model (pre-trained architecture without weights)
        base_model = Xception(
            weights=None, 
            include_top=False, 
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
        )

        # Add custom layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)

        # Output layer: 3 neurons for 3 possible actions (left, straight, right)
        predictions = Dense(3, activation="linear")(x)
        
        # Create final model
        model = Model(inputs=base_model.input, outputs=predictions)
        
        # Compile model with legacy optimizer for compatibility
        try:
            from tensorflow.keras.optimizers.legacy import Adam as LegacyAdam
            optimizer = LegacyAdam(learning_rate=0.001)
        except ImportError:
            # Fallback for older TensorFlow versions
            optimizer = Adam(learning_rate=0.001)
        
        model.compile(
            loss="mse",
            optimizer=optimizer,
            metrics=["accuracy"]
        )
        
        if DEBUG:
            print("Model created successfully")
            model.summary()
        
        return model

    def update_replay_memory(self, transition):
        """
        Add a transition to replay memory.
        
        Args:
            transition: Tuple of (current_state, action, reward, new_state, done)
        """
        self.replay_memory.append(transition)

    def train(self):
        """
        Train the model using random samples from replay memory.
        Implements experience replay and target network updates.
        """
        # Only train if we have enough samples in replay memory
        if len(self.replay_memory) < MIN_REPLAY_MEMORY_SIZE:
            return

        # Get a random minibatch from replay memory
        minibatch = random.sample(self.replay_memory, MINIBATCH_SIZE)

        # Get current states from minibatch and normalize
        current_states = np.array([transition[0] for transition in minibatch]) / 255

        # Get Q values for current states
        current_qs_list = self.model.predict(current_states, PREDICTION_BATCH_SIZE, verbose=0)

        # Get new states from minibatch and normalize
        new_current_states = np.array([transition[3] for transition in minibatch]) / 255
        
        # Get Q values for new states from target model
        future_qs_list = self.target_model.predict(new_current_states, PREDICTION_BATCH_SIZE, verbose=0)

        # Prepare training data
        X = []  # Images (states)
        y = []  # Q values

        # Loop through minibatch
        for index, (current_state, action, reward, new_state, done) in enumerate(minibatch):
            
            # If not done, calculate new Q value
            if not done:
                max_future_q = np.max(future_qs_list[index])
                new_q = reward + DISCOUNT * max_future_q
            else:
                # If done, Q value is just the reward
                new_q = reward

            # Update Q value for taken action
            current_qs = current_qs_list[index]
            current_qs[action] = new_q

            # Append to training data
            X.append(current_state)
            y.append(current_qs)

        # Determine if we should log this step
        log_this_step = False
        if self.tensorboard.step > self.last_logged_episode:
            log_this_step = True
            self.last_logged_episode = self.tensorboard.step

        # Fit model with training data
        self.model.fit(
            np.array(X) / 255,
            np.array(y),
            batch_size=TRAINING_BATCH_SIZE,
            verbose=0,
            shuffle=False,
            callbacks=[self.tensorboard] if log_this_step else None
        )

        # Update target network counter
        if log_this_step:
            self.target_update_counter += 1

        # Update target model if it's time
        if self.target_update_counter > UPDATE_TARGET_EVERY:
            self.target_model.set_weights(self.model.get_weights())
            self.target_update_counter = 0
            
            if DEBUG:
                print("Target model updated")

    def get_qs(self, state):
        """
        Get Q values for a given state.
        
        Args:
            state: Current state (image)
            
        Returns:
            Array of Q values for each action
        """
        return self.model.predict(
            np.array(state).reshape(-1, *state.shape) / 255,
            verbose=0
        )[0]

    def train_in_loop(self):
        """
        Training loop that runs in a separate thread.
        Initializes model with random data, then continuously trains.
        """
        if DEBUG:
            print("Starting training loop initialization...")

        # Initialize the model with random data to "prime" it
        X = np.random.uniform(size=(1, IMG_HEIGHT, IMG_WIDTH, 3)).astype(np.float32)
        y = np.random.uniform(size=(1, 3)).astype(np.float32)
        self.model.fit(X, y, verbose=False, batch_size=1)

        self.training_initialized = True
        
        if DEBUG:
            print("Training loop initialized and ready")

        # Continuous training loop
        while True:
            if self.terminate:
                if DEBUG:
                    print("Training loop terminated")
                return
            
            self.train()
            time.sleep(0.01)  # Small delay to prevent overwhelming the system
