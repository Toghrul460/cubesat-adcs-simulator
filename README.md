# CubeSat ADCS Simulator

Run a six-degree-of-freedom CubeSat mission from a 500 km low Earth orbit. Compare magnetic detumbling, reaction-wheel pointing, and single-wheel fault recovery on 1U, 3U, and 6U spacecraft. The dashboard shows estimated and true attitude, signed wheel speeds, control and environmental torques, and seeded Monte Carlo dispersion.

## Run locally

**Windows PowerShell**

1. Open the project folder in VS Code. You should see `app.py` and `requirements.txt` in the file explorer. Select **Terminal → New Terminal**.
2. Enter `python --version`. The project needs Python 3.11 or newer. If the command opens the Microsoft Store or shows a command error, install Python, reopen the terminal, and repeat the check. [Python on Windows](https://docs.python.org/3/using/windows.html)
3. Run these commands one at a time. The first creates a project-local Python environment in `.venv`. The second installs the libraries into it. The third starts the app using that same Python installation.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open the **Local URL** shown in the terminal, usually [http://localhost:8501](http://localhost:8501). Keep the terminal open while using the dashboard. Press **Ctrl+C** in the terminal to stop it. On later visits, run the third command from the project folder to start it again.

If you see `No module named streamlit`, check that both the installation and launch commands use the `.venv` Python shown above. Each Python environment has its own set of installed packages.

**macOS and Linux**

Open a terminal in the project folder and use Python 3.11 or newer.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

## Reviewer quick start

1. Start at **System Architecture & Quick-Start** to see how measurements, estimation, and actuator commands close the attitude-control loop.
2. Select **Run Fault-Recovery Benchmark Demo**. This runs the 30-second mid-slew fault preset with 500 km environmental disturbances enabled and an idealized noisy star tracker. RW1 loses motor torque at 15 seconds. Use **Play** or the time slider to inspect the 3D slew, then compare the measured steady-state RMS pointing error with the 0.5° threshold.
3. Under **Engineering Peer Review & Community Comments**, pick the preset you tested and leave a technical-rigor rating and brief engineering review. You can use a display name. Reviews and any affiliation or handle you supply are public.

## Mission scenarios

Select a **Mission Scenario Preset** at the top of the sidebar. Review the populated controls and select **Run simulation**. Use **Play** or drag the time slider to inspect the spacecraft's attitude in Earth-centered inertial coordinates. The **Monte Carlo stress test** tab uses the most recently simulated configuration and runs 50 or 100 seeded trials.

| Preset | What to inspect |
|---|---|
| Custom Manual Setup | Set the spacecraft, control mode, initial body rates, target angles, duration, and simulator toggles. |
| ISS Deployment Detumble (15°/s Tumbling) | Start a 3U spacecraft at 15°/s about body X and follow the B-dot rate decay over 3,600 s in the simulator's 500 km, 51.6° orbit. The settling threshold is 0.5°/s. |
| Mid-Slew Reaction Wheel #1 Failure (Fault Recovery) | Command a 60° pitch slew. At 15 s, RW1 starts coasting and the remaining wheels take over torque allocation. |
| High-Precision Nadir Earth Observation (Disturbances ON) | Track the Earth-pointing reference for 120 s on a 6U spacecraft with gravity-gradient, residual dipole, and aerodynamic loads. |
| Sun-Safe Power Acquisition Mode | Slew a 3U spacecraft's +Z boresight toward the modeled Sun. The scenario represents power acquisition through attitude and eclipse visibility. |

Use **Enable LEO Environmental Disturbances (500 km)** to apply the three environmental torques and translational drag. Use **Enable Magnetorquer Momentum Unloading** to allow magnetorquer assistance during reaction-wheel pointing and fault recovery. The B-dot controller computes its own coil command for detumbling.

The simulation runner can also be imported without Streamlit. This mission injects a fault at 15 s during a 60° slew.

~~~python
from src.controller import ControlMode
from src.simulator import SimulationConfig, run_simulation

mission = SimulationConfig(
    form_factor="3U",
    mode=ControlMode.FAULT_RECOVERY,
    target_angles_deg=(0.0, 60.0, 0.0),
    duration_s=30.0,
)
result = run_simulation(mission)
print(result.failure_time_s, result.metrics.fault_recovered)
~~~

## Architecture

~~~text
             Mission configuration + seed
                         |
                   src/simulator.py
                         |
  orbit + body truth ----+----> environment references and loads
          ^              |             |                  |
          |              |             v                  |
          |              |      sensors (gyro, B, Sun)     |
          |              |             |                  |
          |              |             v                  |
          |              |        MEKF (q̂, b̂)            |
          |              |             |                  |
          |              |             v                  |
          +----- RK4 <---+------ guidance + actuators     |
                  ^                                       |
                  +---------------------------------------+
                         |
               aligned mission telemetry
                         |
          metrics / Monte Carlo / Streamlit + Plotly
~~~

## Flight model

The 13-element truth state contains inertial position and velocity, the body-to-inertial Hamilton quaternion $q=[w,x,y,z]$, and body angular rate $\omega$. The six physical degrees of freedom are three translations and three rotations. Inertia, rotor momentum, and torques use body axes, with all numerical integration in SI units.

$$
\dot r=v,\qquad
\dot v=-\frac{\mu r}{\lVert r\rVert^3}+\frac{F_\mathrm{drag}}{m_\mathrm{sat}},\qquad
\dot q=\tfrac12 q\otimes[0,\omega],\qquad
I\dot\omega=\tau_\mathrm{ctrl}+\tau_\mathrm{dist}-\omega\times(I\omega).
$$

Classical fourth-order Runge–Kutta advances the coupled state and projects each accepted quaternion onto the unit sphere. The direction cosine matrix $C(q)$ maps a vector from body to inertial axes. The local nadir frame has +Z Earthward and +X along track. The Sun reference has +Z toward the modeled Sun. Its +X is the projection of inertial +X onto the plane normal to the Sun direction, with inertial +Y as the reference when the Sun direction is near the inertial X axis. Guidance applies the requested offset to the selected reference. Roll, pitch, and yaw use $R_zR_yR_x$ for input and display. Attitude guidance uses the shortest quaternion error.

| Form | Dimensions (m) | Mass (kg) | Inertia diagonal (kg·m²) |
|---|---|---:|---|
| 1U | 0.10 × 0.10 × 0.1135 | 1.5 | 0.0028, 0.0030, 0.0025 |
| 3U | 0.10 × 0.10 × 0.3405 | 4.0 | 0.039, 0.045, 0.0068 |
| 6U | 0.10 × 0.20 × 0.3405 | 8.0 | 0.105, 0.084, 0.033 |

The 3U inertia also includes symmetric products of inertia. For a custom mass distribution, set the symmetric positive-definite body tensor with the inertia_kg_m2 field of SimulationConfig. [Preset mass properties](src/dynamics.py)

The initial orbit is circular at 500 km and inclined at 51.6°. A centered, tilted Earth dipole supplies the time-varying field along the orbit. A fixed inertial Sun direction and cylindrical Earth shadow model determine Sun-sensor availability. The model evaluates three environmental torques.

$$
\tau_\mathrm{gg}=\frac{3\mu}{\lVert r\rVert^3}\bigl(\hat r_b\times I\hat r_b\bigr),\qquad
\tau_\mathrm{mag}=m_\mathrm{res}\times B_b,\qquad
\tau_\mathrm{drag}=r_\mathrm{cp}\times F_{\mathrm{drag},b}.
$$

Gravity-gradient torque uses each spacecraft's full inertia tensor. The residual body dipole scales from the 3U reference of `(0.010, -0.006, 0.008)` A·m² by the bus volume ratio. The center-of-pressure offset scales componentwise from the 3U reference of `(6, -4, 12)` mm by the corresponding body dimension. Drag uses a co-rotating exponential atmosphere and the projected face area for the instantaneous flow direction. RK4 evaluates the environmental loads at its intermediate stages. The nominal dipole and pressure offsets are engineering assumptions for reproducible comparisons between form factors. [NASA/JPL environmental torque modeling](https://ntrs.nasa.gov/citations/20190025590)

## Estimation and control

- **Sensors and MEKF.** The gyro adds independent Gaussian rate noise, a random initial bias, and Brownian bias drift. Default one-axis values are 0.025°/s rate noise, 0.2°/s initial bias standard deviation, and 0.003°/s/√s bias-walk density. The magnetometer and Sun sensor add independent vector noise. The MEKF propagates the quaternion from bias-corrected gyro samples, estimates a local rotation and gyro bias with a $6\times6$ covariance, and updates from the available observations. It injects the correction multiplicatively, then resets the error-state covariance using the attitude correction. The fault-recovery demo adds a modeled star-tracker quaternion with small-angle Gaussian noise and idealized availability. The regular presets use the magnetometer and Sun sensor for correction when both are available. [Markley and Bauer, Attitude Error Representations for Kalman Filtering](https://ntrs.nasa.gov/citations/20020060647)
- **B-dot.** The rotational field derivative is approximately $\dot B_b=-\omega\times B_b$. The damping command is $m=-k\dot B_b=+k(\omega\times B_b)$ for $k>0$, because applied torque is $m\times B_b$. The opposite sign adds rotational energy. The default gain is calibrated from the largest principal moment of inertia and can be overridden in `ControllerConfig`. Dipole limits preserve the commanded direction. Magnetic actuation damps only the instantaneous cross-field rate, so capture time depends on inertia, initial spin, and the field evolution along the orbit. [NASA attitude control reference](https://ntrs.nasa.gov/api/citations/20110007070/downloads/20110007070.pdf#page=29)
- **Pointing.** A shortest-path quaternion PD law slews to the target. Near the target, the controller blends into a continuous-time LQR tuned for the linearized attitude-and-rate system. It accounts for the rotating nadir reference, gyroscopic terms, and wheel momentum. Four pyramid axes translate body torque into signed motor torque. Allocation uses the Moore–Penrose pseudoinverse with bounded least squares when a torque or RPM limit is active. A magnetorquer requests external momentum unloading when healthy rotor speed crosses the configured threshold. [NASA Small Spacecraft GNC](https://www.nasa.gov/smallsat-institute/sst-soa/guidance-navigation-and-control/)
- **Fault recovery.** The simulator opens RW1's motor at precisely half the configured duration, splitting an RK4 step if necessary. The remaining three axes stay full rank. The controller recomputes allocation for those axes, while RW1 retains its spin and produces zero motor torque. The RPM plot marks its transition to coasting.

## Verification and benchmark

The pytest suite checks quaternion and conservation tolerances, B-dot convergence from 15°/s, pointing convergence from a 60° slew, MEKF accuracy under MEMS noise, and recovery after a mid-slew wheel loss. It also verifies environmental load scaling and switches, Sun acquisition, CSV replay, and comment storage.

Run the tests and import check from the project folder using Python in your virtual environment. On Windows PowerShell, use `.\.venv\Scripts\python.exe` in place of `python` when following the setup above.

~~~sh
python -m pytest -v
python -c "import app"
~~~

Run the 100-trial benchmark independently of the dashboard.

~~~sh
python -m src.simulator --trials 100 --seed 2026
~~~

The benchmark uses a 3U spacecraft with a 60° nadir-relative target offset, 90 s mission duration, a 0.25 s integration step, and sensor noise enabled. Each trial draws an isotropic tumble direction, a rate magnitude uniformly distributed from 0 to 15°/s, and an independent sensor seed.

The reference run with Python 3.12 settled and passed in **100 of 100** trials. The median and 95th-percentile settling times were **20.25 s** and **23.00 s**. Steady-state RMS pointing error was **0.160°** at the median and **0.291°** at the 95th percentile. The highest wheel speed was **3,702.9 RPM**, and median actuator energy was **1.234 J**.

| Metric | Definition |
|---|---|
| Settling time | Start of the terminal interval held below 0.5° for pointing or 0.5°/s for detumbling, for at least 5 s. Fault runs search from the fault time forward. |
| Steady-state pointing error | Sample RMS over the last 10 s, limited to the available post-fault window when applicable. Pass requires a value below 0.5°. |
| Peak wheel speed | Maximum absolute RPM across all samples and all rotors. |
| Control energy | Sum of time-integrated absolute rotor mechanical power adjusted for drive efficiency and the magnetorquer coil power model. |

## Data downloads

- **Download Mission Telemetry (CSV)** below the attitude and error plots exports one row per integration sample. Time is elapsed simulation time in seconds. Pointing and MEKF estimation errors are in degrees. The signed body rates are in degrees per second, the signed wheel speeds are in RPM, and rotor motor torques are in N·m. Per-wheel fault flags identify which rotors have lost motor torque.
- **Download Monte Carlo Summary (CSV)** in the benchmark tab exports one row per trial with its sensor RNG seed, initial body rates in degrees per second, settling time in seconds, final and steady-state RMS pointing errors in degrees, wheel speed peak in RPM, actuator energy in joules, and recovery status. Unsettled trials have a blank settling time. Recovery status is `not_injected`, `recovered`, or `unsettled`. To replay a trial in Python, run the same mission configuration with the row's initial rates and seed.

## Engineering Peer Review & Community Comments

The review section displays the latest 30 entries, newest first. Submit a reviewer name, role, tested preset, rating from 1 to 5, and technical feedback. The affiliation or handle is optional and reviewers can post without an account.

When either Supabase setting is missing, the **Local Session Storage** mode saves to `data/comments.json`. **Cloud Database (Supabase)** keeps new reviews in PostgreSQL across Streamlit restarts and redeployments. Existing JSON reviews stay in the local file. The Supabase Free plan can pause an inactive project. [Streamlit storage guidance](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data) · [Supabase Free plan](https://supabase.com/pricing)

### Connect a free Supabase database

1. Create a Free project in Supabase. Open **SQL Editor**, paste the contents of [`sql/supabase_schema.sql`](sql/supabase_schema.sql), and run it to create `peer_reviews` with anonymous read and submit policies. [Supabase Data API setup](https://supabase.com/docs/guides/api/quickstart)
2. In the Supabase project's **Connect** dialog, copy the **Project URL** and **Publishable key**. A legacy `anon` key also works. Use these low-privilege keys for this public form. [Supabase API keys](https://supabase.com/docs/guides/getting-started/api-keys)
3. In Streamlit Community Cloud, open the deployed app's **Settings → Secrets**, add the two top-level entries below, then save. Reload the app and check for **Cloud Database (Supabase)** above the review form. [Streamlit app settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/app-settings)

   ~~~toml
   SUPABASE_URL = "https://your-project.supabase.co"
   SUPABASE_KEY = "sb_publishable_..."
   ~~~

For a local run with Supabase, use the same two names in `.streamlit/secrets.toml` or your environment. Keep credentials and review data out of Git.

## Deploy on Streamlit Community Cloud

For the existing deployment that tracks `main`, push this update from the repository root after running `python -m pytest`.

~~~sh
git add app.py src tests sql requirements.txt README.md AGENTS.md
git commit -m "Add Supabase peer reviews and reviewer quick start"
git push origin main
~~~

For a new deployment, follow these steps.

1. Push the project files to a GitHub repository you administer. Include `app.py`, `src/`, `requirements.txt`, and `.streamlit/config.toml` at their current paths.
2. Sign in to Streamlit Community Cloud and choose **Create app**. Select **Yup, I have an app**, then choose your GitHub repository and branch. Enter `app.py` as the main file path. [Open Streamlit Community Cloud](https://share.streamlit.io/)
3. In **Advanced settings**, select Python 3.12 if you want to match the benchmark runtime. Configure comment storage there if using a hosted backend. Community Cloud installs the dependencies from `requirements.txt`.
4. Select **Deploy**, then open the resulting `streamlit.app` URL and run a preset to confirm that it loads. In **Settings → Sharing**, select **This app is public and searchable** so reviewers can open the link without signing in. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Streamlit app sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

### Self-hosting

On a host with the repository and Python environment available, install the requirements and bind Streamlit to the host port.

~~~sh
python -m pip install -r requirements.txt
streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
~~~

