# CubeSat ADCS simulator

Run the commands from the repository root using Python 3.11 or newer. Use a virtual environment for dependency installation.

```text
python -m pip install -r requirements.txt
pytest -v
python -c "import app"
streamlit run app.py
python -m src.simulator --trials 100 --seed 2026
```

## Architecture

- `src/math_utils.py` owns quaternion algebra, frame conversion, and display angles.
- `src/dynamics.py` owns CubeSat mass properties, orbital and rotational RK4, and environmental loads.
- `src/sensors.py` samples noisy body-frame instruments. Use the runner's seeded generator for repeatable trials.
- `src/estimator.py` owns the nominal quaternion, gyro bias, and six-dimensional MEKF covariance.
- `src/controller.py` owns B-dot, LQR-tuned pointing, wheel allocation, saturation, unloading, and failure state.
- `src/simulator.py` aligns the sample clock and records truth, estimates, actuator inputs, and metrics. `app.py` consumes these results for display.
- `src/scenarios.py` owns preset mission inputs. `src/exports.py` writes full-resolution telemetry and per-trial benchmark CSV files.
- `src/comments.py` owns review storage with a local JSON fallback and a Supabase REST adapter. `sql/supabase_schema.sql` defines the hosted table and its anonymous access policies. `src/comment_ui.py` owns the public review form and display.

## Conventions

- `q = [w, x, y, z]` is a Hamilton quaternion representing the active rotation from body to Earth-centered inertial axes. Apply `C(q)` to move body vectors into the inertial frame and `C(q).T` for the reverse.
- Use radians and SI units in the physical model. The UI accepts degrees and displays degrees, RPM, and mN·m. Euler angles use roll, pitch, yaw with `Rz @ Ry @ Rx`.
- Angular rates, inertia, torques, and angular momentum used in Euler's equation are body-frame quantities. Position, velocity, reference magnetic field, and reference Sun direction are inertial.
- A nadir-relative zero target aligns body +Z Earthward and +X along track. Convert offsets through that frame at each sample. The fault event is an exact integration boundary at half the configured duration.
- A Sun-relative zero target aligns body +Z toward the modeled inertial Sun direction. Eclipse determines Sun-sensor availability.
- Body dipole torque is `m × B`. B-dot therefore commands `m = k(ω × B)` with positive gain. Wheel motor torque contributes its negative reaction to the body and rotor momentum contributes the gyroscopic term.
- Keep environmental loads and commanded unloading independently configurable. The B-dot controller computes its detumbling dipole from the sensed field and body rate.
- Use the estimated attitude, corrected gyro, and measured body magnetic field for controller commands. The plant evaluates applied torques using truth. Keep those data paths distinct when changing the runner.
- Export simulation timestamps in elapsed seconds. Preserve signed wheel measurements and motor torques, and record each trial's actual initial rates and sensor seed for replay.

When changing frame signs, filters, or actuation, run the full suite and the seeded benchmark. Update the README if metric definitions or the benchmark change.
