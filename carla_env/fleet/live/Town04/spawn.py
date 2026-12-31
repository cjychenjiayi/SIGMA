"""Use the original EARN starting point and CARLA road height."""

import carla, json, math

client = carla.Client("localhost", 2000)
client.set_timeout(70)
world = client.load_world("Town04")
world.set_weather(carla.WeatherParameters.ClearNoon)
data = json.load(open("/runtime/layout.json"))
x, y, yaw = data["start"]
z = world.get_map().get_waypoint(carla.Location(x, -y, 0)).transform.location.z
template = json.load(open("/demo/scenarios/Town06/spawn.json"))
template["objects"][0]["spawn_point"].update(x=x, y=y, z=z + 0.5, yaw=math.degrees(yaw))
if any(kind.startswith("static.") for kind, _ in data["obs"]):
    # Recreate the archived Town04-1 lighting and vehicle-relative mount.
    weather = carla.WeatherParameters.ClearNoon
    weather.cloudiness = weather.precipitation = weather.precipitation_deposits = 0.0
    weather.wetness = weather.fog_density = weather.wind_intensity = 0.0
    weather.sun_altitude_angle, weather.sun_azimuth_angle = 52.0, 226.0
    world.set_weather(weather)
    front = next(s for s in template["objects"][0]["sensors"] if s["id"] == "rgb_front")
    # ROS converts positive pitch to negative CARLA pitch.
    front["spawn_point"].update(x=1.45, z=2.10, pitch=9.0)
json.dump(template, open("/runtime/spawn.json", "w"))

# Map objects have no spawned actor ID. Save the nearby 3D boxes for camera association.
if not any(kind.startswith("static.") for kind, _ in data["obs"]):
    objects = []
    for obj in world.get_environment_objects(carla.CityObjectLabel.Any):
        box = obj.bounding_box
        if abs(box.location.x - x) > 75 or abs(-box.location.y - y) > 25:
            continue
        vertices = [[v.x, -v.y, v.z] for v in box.get_world_vertices(carla.Transform())]
        objects.append(dict(name=obj.name, kind=str(obj.type), vertices=vertices))
    with open("/runtime/map.json", "w") as f:
        json.dump(dict(objects=objects, road_z=z), f)
