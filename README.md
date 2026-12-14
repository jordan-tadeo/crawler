# Crawler

**An RC rock crawler that learned to drive itself from watching me drive it.**

A small neural network on a Raspberry Pi 4 reads a depth camera, a roof lidar and a
live map, then picks a gear, throttle and steering angle 10 times a second.

<p>
  <img src="docs/images/truck-front.jpg" width="49%" alt="The truck from the front, with the depth camera behind the grille">
  <img src="docs/images/truck-chassis.jpg" width="49%" alt="The truck with its body off, showing the Raspberry Pi and wiring">
</p>

- **Learned driving.** A PyTorch model trained by imitation on 48 recorded sessions,
  exported to ONNX and run on the Pi's CPU.
- **Live mapping.** 2D lidar SLAM written in NumPy and SciPy, on a 5 cm grid.
- **Goals and patrols.** I click a spot or set waypoints on the map, and the model
  drives there.
- **Safety layer.** Separate checks can overrule the model: obstacles too close, a stuck
  truck, bad sensor data or a lost controller. I can take over at any time.
- **Full training loop.** Record a drive, train, score on drives the model has not seen,
  deploy, and roll back with one command.

**Hardware:** Raspberry Pi 4, OAK-D depth camera, STL-19P lidar, Quicrun 880 ESC,
PCA9685 servo driver, Xbox controller.

## Try it

The tests fake the hardware, so they run on a computer without the truck:

```sh
git clone https://github.com/jordan-tadeo/crawler.git
cd crawler
uv run pytest
```

On the truck, watch it drive in Foxglove at `ws://jtpi.local:8765`.

**More:** [setup and operation](docs/OPERATIONS.md) ·
[how the training data works](docs/TRAINING_DATA.md)
