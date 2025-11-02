import glob
import os
import sys

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
import random
import time
import numpy as np
import cv2
import math

# Import configuration
from config import (
    SHOW_PREVIEW, IMG_WIDTH, IMG_HEIGHT, CAMERA_FOV, 
    CAMERA_X, CAMERA_Y, CAMERA_Z, SECONDS_PER_EPISODE,
    STEER_AMT as CONFIG_STEER_AMT, THROTTLE_AMT,
    MIN_REWARD_SPEED, REWARD_GOOD, REWARD_SLOW, REWARD_COLLISION,
    CARLA_HOST, CARLA_PORT, CARLA_TIMEOUT,
    VEHICLE_MODEL, SPAWN_DELAY, DEBUG
)


class CarEnv:
    """
    Reinforcement Learning environment for self-driving car in Carla simulator.
    Follows OpenAI Gym-style interface with reset() and step() methods.
    """
    SHOW_CAM = SHOW_PREVIEW
    STEER_AMT = CONFIG_STEER_AMT
    
    im_width = IMG_WIDTH
    im_height = IMG_HEIGHT
    actor_list = []
    
    front_camera = None
    collision_hist = []

    def __init__(self):
        """Initialize the Carla client and connect to the server."""
        if DEBUG:
            print(f"Connecting to Carla server at {CARLA_HOST}:{CARLA_PORT}")
        
        self.client = carla.Client(CARLA_HOST, CARLA_PORT)
        self.client.set_timeout(CARLA_TIMEOUT)

        # Once we have a client we can retrieve the world that is currently running.
        self.world = self.client.get_world()

        # The world contains the list blueprints that we can use for adding new
        # actors into the simulation.
        blueprint_library = self.world.get_blueprint_library()

        # Filter for the specified vehicle model
        self.model_3 = blueprint_library.filter(VEHICLE_MODEL)[0]
        
        if DEBUG:
            print(f"Using vehicle model: {VEHICLE_MODEL}")

    def reset(self):
        """
        Reset the environment for a new episode.
        Returns the initial observation (front camera image + speed).
        """
        self.collision_hist = []
        self.actor_list = []

        # Spawn the vehicle at a random spawn point with retry logic
        spawn_attempts = 0
        max_attempts = 10
        
        while spawn_attempts < max_attempts:
            try:
                self.transform = random.choice(self.world.get_map().get_spawn_points())
                self.vehicle = self.world.spawn_actor(self.model_3, self.transform)
                self.actor_list.append(self.vehicle)
                break  # Success!
            except RuntimeError as e:
                spawn_attempts += 1
                if spawn_attempts >= max_attempts:
                    raise RuntimeError(f"Failed to spawn vehicle after {max_attempts} attempts") from e
                if DEBUG:
                    print(f"Spawn attempt {spawn_attempts} failed, retrying...")
                time.sleep(0.5)

        # Setup RGB camera
        self.rgb_cam = self.world.get_blueprint_library().find('sensor.camera.rgb')
        self.rgb_cam.set_attribute('image_size_x', f'{self.im_width}')
        self.rgb_cam.set_attribute('image_size_y', f'{self.im_height}')
        self.rgb_cam.set_attribute('fov', f'{CAMERA_FOV}')

        # Attach camera to vehicle
        transform = carla.Transform(carla.Location(x=CAMERA_X, y=CAMERA_Y, z=CAMERA_Z))
        self.sensor = self.world.spawn_actor(self.rgb_cam, transform, attach_to=self.vehicle)
        self.actor_list.append(self.sensor)
        self.sensor.listen(lambda data: self.process_img(data))

        # Initially pass some commands to help with initialization
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))

        # Sleep to get things started and to not detect a collision when the car
        # spawns/falls from sky
        time.sleep(SPAWN_DELAY)

        # Setup collision sensor
        colsensor = self.world.get_blueprint_library().find('sensor.other.collision')
        self.colsensor = self.world.spawn_actor(colsensor, transform, attach_to=self.vehicle)
        self.actor_list.append(self.colsensor)
        self.colsensor.listen(lambda event: self.collision_data(event))

        # Wait for camera to be ready
        while self.front_camera is None:
            time.sleep(0.01)

        # Record episode start time
        self.episode_start = time.time()

        self.vehicle.apply_control(carla.VehicleControl(brake=0.0, throttle=0.0))

        # Return state as (image, speed) tuple for 64x3 CNN model
        # Initial speed is 0
        return (self.front_camera, 0)

    def collision_data(self, event):
        """Callback function for collision sensor."""
        self.collision_hist.append(event)

    def process_img(self, image):
        """
        Process the image from the camera sensor.
        Converts raw data to RGB numpy array.
        """
        i = np.array(image.raw_data)
        i2 = i.reshape((self.im_height, self.im_width, 4))
        i3 = i2[:, :, :3]  # Remove alpha channel (RGBA to RGB)
        
        if self.SHOW_CAM:
            cv2.imshow("", i3)
            cv2.waitKey(1)
        
        self.front_camera = i3

    def step(self, action):
        """
        Execute one step in the environment.
        
        Args:
            action (int): Action to take
                0 = straight
                1 = left
                2 = right
        
        Returns:
            observation: Front camera image (numpy array)
            reward: Reward value (int)
            done: Whether episode is finished (bool)
            info: Additional info (None)
        """
        # Apply control based on action
        if action == 0:
            self.vehicle.apply_control(carla.VehicleControl(throttle=THROTTLE_AMT, steer=0))
        if action == 1:
            self.vehicle.apply_control(carla.VehicleControl(throttle=THROTTLE_AMT, steer=-1*self.STEER_AMT))
        if action == 2:
            self.vehicle.apply_control(carla.VehicleControl(throttle=THROTTLE_AMT, steer=1*self.STEER_AMT))

        # Calculate vehicle speed in km/h
        v = self.vehicle.get_velocity()
        kmh = int(3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2))

        # Determine reward and done status
        if len(self.collision_hist) != 0:
            done = True
            reward = REWARD_COLLISION
        elif kmh < MIN_REWARD_SPEED:
            done = False
            reward = REWARD_SLOW
        else:
            done = False
            reward = REWARD_GOOD

        # Check if episode time limit reached
        if self.episode_start + SECONDS_PER_EPISODE < time.time():
            done = True

        if DEBUG and done:
            print(f"Episode ended. Speed: {kmh} km/h, Collisions: {len(self.collision_hist)}")

        # Return state as (image, speed) tuple for 64x3 CNN model
        state = (self.front_camera, kmh)
        return state, reward, done, None
