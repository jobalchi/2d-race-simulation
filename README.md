# Vehicle Simulation

`vehicle_simulation` is a modular 2D simulator for vehicle racing. Its modules can be extended and combined for policy learning experiments, individual module testing, and autonomous driving evaluation.

## Planning

To be added.

## Control

- **PID lane following** uses separate speed and steering controllers to hold a reference speed and lateral offset during warm-up.
- **Model predictive contouring control (MPCC)** balances progress along the track with tracking error and opponent avoidance. It computes acceleration and steering for both cars during a race.
- **Nonlinear MPC (NMPC)** follows a reference trajectory in track coordinates. It is also available as an opponent prediction method.

To be added.

## Dynamics

Both vehicle models use Pacejka tire forces to describe how each car responds to acceleration and steering.

- **Full dynamic bicycle model** represents both world and track coordinates and is used for the race simulation.
- **Frenet dynamic bicycle model** describes motion relative to the track centerline and is used by the nonlinear MPC controller.

## Opponent prediction

- **Dynamics rollout** applies the opponent's previous acceleration and steering plan from its current state.
- **Constant velocity** projects the opponent's current velocity along a straight line.
- **Constant angular velocity** predicts a trajectory by holding speed and yaw rate constant.
- **MPCC trajectory reuse** uses the trajectory supplied by the opponent's racing controller.
- **Nonlinear MPC prediction** estimates how the opponent would follow the track centerline.
- **Gaussian process (GP)** samples likely changes in the opponent's state to estimate its trajectory and uncertainty.
- **Multilayer perceptron (MLP)** uses a trained neural network to predict state changes and their uncertainty.

To be added.

## Dependencies

- **acados** with its Python interface for the MPC controllers.
- **PyTorch** for GP and MLP prediction, with **GPyTorch** for GP prediction.
- **CasADi, NumPy, and SciPy** for vehicle dynamics and numerical computing.
- **JAX** is optional for numerical RK4 in vehicle simulation and opponent rollout.
- **Matplotlib** for replay visualization.

## Run a race

Run one of these commands from the project root.

```bash
python run_sim.py        # Standard race
python run_sim_block.py  # Blocking race
```

Use `--predictor` to select Ego's prediction method. Dynamics rollout is the default. The replay shows both cars' trajectories and overlays opponent predictions and uncertainty ellipses when available.

### RK4 backends

The default RK4 backend is CasADi. Install a JAX extra from the project root to select a different backend.

| Backend | Install | Run |
| --- | --- | --- |
| JAX on CPU | `python -m pip install '.[jax]'` | `python run_sim.py --rk4-backend jax` |
| JAX on NVIDIA GPU (CUDA 12, Linux) | `python -m pip install '.[jax-gpu]'` | `python run_sim.py --rk4-backend jax-gpu` |

## Example snapshots

**Standard race with dynamics rollout**

![Full view of Monza with both cars, their trajectories, and the rollout prediction](docs/images/standard-race.png)

**Blocking race with Gaussian process prediction**

![Corner close-up with the predicted target trajectory and uncertainty ellipses](docs/images/blocking-gp.png)

## Acknowledgments

`vehicle_simulation` is based on the [gp-opponent-prediction-models repository](https://github.com/MPC-Berkeley/gp-opponent-prediction-models) from the Berkeley Model Predictive Control Laboratory.

## License

[MIT License](LICENSE)
