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

IM_WIDTH = 640
IM_HEIGHT = 480


def process_img(image):
    """Process the image data from the camera sensor"""
    i = np.array(image.raw_data)
    i2 = i.reshape((IM_HEIGHT, IM_WIDTH, 4))
    i3 = i2[:, :, :3]  # remove alpha channel (RGBA to RGB)
    cv2.imshow("Camera View", i3)
    cv2.waitKey(1)
    return i3/255.0  # normalize


actor_list = []
try:
    # Connect to the Carla server
    print("Connecting to Carla server on localhost:2000...")
    print("Make sure CarlaUE4.exe is running before executing this script!")
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)  # Increased timeout for connection

    # Get the world
    world = client.get_world()
    print("Successfully connected to Carla server!")

    # Get the blueprint library
    blueprint_library = world.get_blueprint_library()

    # Get the Tesla Model 3 blueprint
    bp = blueprint_library.filter('model3')[0]
    print(bp)

    # Choose a random spawn point
    spawn_point = random.choice(world.get_map().get_spawn_points())

    # Spawn the vehicle
    vehicle = world.spawn_actor(bp, spawn_point)
    
    # Apply control to make the vehicle drive forward
    vehicle.apply_control(carla.VehicleControl(throttle=1.0, steer=0.0))
    # vehicle.set_autopilot(True)  # if you just wanted some NPCs to drive.

    actor_list.append(vehicle)

    # https://carla.readthedocs.io/en/latest/cameras_and_sensors
    # Get the blueprint for RGB camera sensor
    blueprint = blueprint_library.find('sensor.camera.rgb')
    
    # Change the dimensions of the image
    blueprint.set_attribute('image_size_x', f'{IM_WIDTH}')
    blueprint.set_attribute('image_size_y', f'{IM_HEIGHT}')
    blueprint.set_attribute('fov', '110')

    # Adjust sensor relative to vehicle (x=forward, z=up)
    spawn_point = carla.Transform(carla.Location(x=2.5, z=0.7))

    # Spawn the sensor and attach to vehicle
    sensor = world.spawn_actor(blueprint, spawn_point, attach_to=vehicle)

    # Add sensor to list of actors
    actor_list.append(sensor)

    # Do something with this sensor - process the image data
    sensor.listen(lambda data: process_img(data))

    # Let the vehicle drive for 5 seconds
    time.sleep(5)

except RuntimeError as e:
    print(f"\nError: {e}")
    print("\n⚠️  CARLA SERVER NOT RUNNING ⚠️")
    print("Please start the Carla server first:")
    print("  1. Open a new terminal")
    print("  2. Navigate to: d:\\Carla\\CARLA_0.9.16")
    print("  3. Run: .\\CarlaUE4.exe")
    print("  4. Wait for the server to fully load")
    print("  5. Then run this script again\n")

finally:
    print('destroying actors')
    for actor in actor_list:
        actor.destroy()
    print('done.')
