# DARPA-SN-26-76 RFI Response Outline

Working title: **The Airframe Is the Sensor: Obstruction Forecasting for Material-Embodied Aerial Robotics**

This outline is structured to fit the DARPA-SN-26-76 RFI instructions for "Materials for Physical Compute in Untethered Robotics." The current project is strongest for Requested Area 2, dynamic and adaptive closed-loop compute. To stay responsive to the RFI, the write-up should present two connected parts: an obstruction forecasting model that predicts future occupied/free space, and an untethered material model that supplies embodied sensing, actuation, and physical-state feedback. AerialWorld is the existing occupancy/pose prediction kernel underneath the obstruction forecasting part.

## Compliance Targets From The RFI

- **Due:** May 27, 2026 at 2:00 p.m. ET.
- **Submission:** unclassified response to `DARPA-SN-26-76@darpa.mil`.
- **Format:** unprotected Word, PowerPoint, or PDF.
- **Length:** cover page, plus up to 4 pages per requested area. If addressing both areas, up to 8 technical pages. References can be up to 2 pages.
- **Recommended scope for this project:** address both areas, but emphasize Area 2. Use Area 1 to define the sensing/actuation hardware interface and material-centric research gaps.

## 1. Cover Page

1. **Title**
   - The Airframe Is the Sensor: Obstruction Forecasting for Material-Embodied Aerial Robotics

2. **Organization(s)**
   - VeryLargeWeebModel project team
   - AerialWorld occupancy/pose prediction kernel
   - Add university, company, lab, or collaborator names if applicable

3. **Technical Point of Contact**
   - Name
   - Mailing address
   - Phone
   - Email

4. **Administrative Point of Contact**
   - Name
   - Mailing address
   - Phone
   - Email

5. **Distribution / Proprietary Markings**
   - Mark any proprietary sections explicitly.
   - If fully open source/unclassified, state that clearly.

## 2. Executive Summary

Purpose: give DARPA a fast answer to "why this matters for physical compute in untethered robotics."

1. **One-sentence concept**
   - This effort pairs a 3D obstruction forecasting model for UAVs with an untethered material model that contributes embodied sensing, actuation, and physical-state feedback, enabling future obstruction prediction, trajectory risk scoring, and graceful degradation in communication-limited environments.

2. **RFI relevance**
   - Obstruction forecasting: dynamic closed-loop compute through predictive occupancy, action-conditioned inference, uncertainty, and candidate trajectory evaluation.
   - Untethered material model: embodied sensing/actuation materials that provide proprioception, actuator authority, contact, degradation, and recovery signals.

3. **Core claim to support**
   - The project can serve as a measurable testbed for closing the loop between distributed onboard sensing, hardware-state proprioception, predictive world modeling, and low-latency flight control.

4. **Transformative angle**
   - Move from centralized, high-bandwidth sensor processing toward compressed, local, embodied state representations that predict task-relevant future occupancy before a UAV reaches a hazard.

5. **Current maturity**
   - Existing software and simulation pipeline: PLATEAU/Tokyo + Gazebo, UAVScenes, nuScenes 6DoF, Mid-Air, and TartanAir loaders; 3D occupancy models; 6DoF pose prediction; action-conditioned inference; validation metrics.
   - Material-centric hardware remains proposed/future work and should be framed as a co-design roadmap, not an already completed capability.
   - Recommended model strategy: keep the obstruction forecasting model and untethered material model separate in the response, then define the interface between them. Extend AerialWorld at that interface first; add a separate high-rate material reflex model only after real or proxy material signals show the need for a faster local loop.

## 3. Requested Area 1: Actuation And Sensing

Recommended length: 2 to 3 pages if the full response covers both areas.

### 3.1 Capability And Challenge Addressed

1. **Problem statement**
   - Untethered aerial robots operate in sparse but high-risk 3D environments where wires, facades, wind corridors, partial occlusions, and narrow urban passages demand fast perception-action loops.
   - Conventional UAV stacks rely on cameras/LiDAR/IMU/GPS routed to centralized processors, increasing latency, power draw, and failure exposure.

2. **Current predictive-kernel capability**
   - The current AerialWorld kernel converts LiDAR/occupancy and 6DoF pose histories into future occupancy predictions.
   - Supports aerial vertical ranges up to approximately 150 m in the current Tokyo configuration.
   - Handles sparse occupancy with focal, dice, Lovasz, mean-matching, and recall-oriented loss terms.
   - Uses simulated and real/synthetic aerial datasets to train and evaluate behavior across city-scale environments.

3. **Material-centric sensing/actuation gap**
   - The current project does not yet embed computation into materials.
   - The proposed RFI response should describe a planned hardware interface where conformal pressure, strain, vibration, thermal, optical, airflow, and inertial signals are locally transduced into compact occupancy and vehicle-state updates.
   - The response should separate the obstruction forecasting model from the untethered material model, then define the interface between them: obstruction forecasts drive safe trajectory choice; the material model supplies body-state, actuator, contact, and degradation feedback.

### 3.2 Physical Intelligence Sensing Architecture

1. **Embodied sensor layer**
   - Distributed material or skin-like sensing on airframe surfaces.
   - Candidate inputs: pressure, strain, vibration, surface flow, temperature, light/optical events, IMU microstates, rotor/actuator load, battery impedance, and structural fatigue signatures.

2. **Component/kernel-level proprioception**
   - Material-level signals estimate airframe deformation, actuator loading, rotor health, collision contact, fatigue, and graceful degradation state.
   - These signals become state variables in the occupancy/pose model rather than separate diagnostic telemetry.

3. **Multi-modal state variables**
   - Map RFI examples directly: pressure, ion concentration if applicable to energy/storage materials, temperature, light, vibration, strain, current/voltage, and inertial state.
   - Define how each state variable changes the autonomy loop: obstacle risk, local flow disturbance, actuator authority, confidence/uncertainty, and safe flight envelope.

4. **Actuation tie-in**
   - Couple predicted occupancy and proprioceptive state to fast local control: evasive maneuvers, collision avoidance, adaptive speed limits, hover/recovery behavior, and degraded-mode trajectory selection.
   - If material actuation is proposed, describe candidates such as compliant morphing surfaces, variable-stiffness elements, soft grippers, or deployable protective structures.

### 3.3 Theoretical And Simulation Discussion

1. **Simulation foundation**
   - Tokyo PLATEAU + Gazebo creates geometrically accurate urban worlds.
   - ArduPilot/Gazebo/ROS 2 integration provides UAV dynamics, LiDAR, camera, IMU, GPS, and multi-agent simulation paths.

2. **Model foundation**
   - History inputs: occupancy and 15D pose state: position, 6D rotation representation, linear velocity, angular velocity.
   - Outputs: future occupancy, future poses, uncertainty/relocalization/place embeddings when enabled.
   - Action-conditioned inference asks "what will the robot see if it follows this trajectory?"

3. **Material-aware extension**
   - Add an interface from the untethered material model into the same temporal prediction structure.
   - Evaluate whether material-model feedback can reduce external sensor requirements, reduce latency, and improve safe maneuver selection.

### 3.4 Two-Part Model Strategy

1. **Part A: Obstruction forecasting model**
   - Treat AerialWorld as the current obstruction forecasting kernel.
   - Inputs: historical occupancy, LiDAR-derived occupancy, 6DoF pose, and planned trajectory.
   - Outputs: future occupied/free volumes, collision risk, trajectory safety score, uncertainty, and future pose.
   - Keep this part focused on the model's strongest evidence: predicting future obstructions for aerial navigation.

2. **Part B: Untethered material model**
   - Treat the material model as a separate embodied sensing/actuation layer, not as a rename of the neural network.
   - Inputs: distributed pressure, strain, vibration, flow, temperature, current, battery, motor load, contact, and actuator feedback.
   - Outputs: body-state estimate, actuator authority, degradation risk, fault/recovery state, and high-rate reflex signals.
   - Use this part to answer DARPA's material-centric RFI interest.
   - Recommended model family for the RFI: a graph-based self-supervised sensorimotor model. The airframe becomes a graph whose nodes are motors, arms, joints, body panels, and embedded sensor locations; node features are strain, vibration, pressure, temperature, current, load, and local inertial signals.

3. **Interface between the two parts**

```text
Part B: Untethered material model
body state, actuator authority, contact, degradation risk
        |
        v
Interface encoder / state summarizer
        |
        v
Part A: Obstruction forecasting model
occupancy + pose + planned trajectory + material-model summary
        |
        v
future obstruction volume / collision risk / trajectory score
        |
        v
trajectory scoring + controller
```

4. **Interface schema to add**
   - `history_material_state`: `[T, N, C]`, where `N` is distributed sensor locations and `C` is signal channels.
   - `future_material_state`: `[T, N, C]`, used for supervised prediction when available.
   - `history_actions`: `[T, A]`, including commanded thrust, attitude, velocity, or trajectory setpoints.
   - `fault_labels`: `[T, K]`, including contact, actuator degradation, sensor dropout, structural overload, or battery/thermal anomalies.
   - `sensor_layout`: `[N, 3]`, encoding where each material/proprioceptive sensor sits on the airframe.
   - `material_mask`: `[T, N]`, marking missing, damaged, or disabled material-state channels.

5. **Near-term proxy signals**
   - Use Gazebo/ArduPilot to generate proxies before real material hardware exists: motor command, motor load, IMU vibration, wind disturbance, drag/load estimates, contact events, battery voltage/current, actuator degradation, and sensor dropout.
   - These proxies let the response propose a credible path from current software to hardware without claiming material-embedded compute is already implemented.

6. **Expanded outputs at the interface**
   - `future_occupancy`: predicted free/occupied 3D space.
   - `future_poses`: predicted 6DoF vehicle state.
   - `future_material_state`: predicted body/material state when labels exist.
   - `actuator_authority`: estimated remaining control authority under damage or loading.
   - `degradation_risk`: probability of fatigue, overload, sensor loss, or actuator fault.
   - `trajectory_safety_score`: action-conditioned ranking signal for candidate trajectory selection.

7. **When to add a new model**
   - Add a new companion model only for the reflex layer, not as a replacement for AerialWorld.
   - Candidate role: a small temporal convolution, state-space model, tiny transformer, or neuromorphic/spiking module that consumes high-rate material channels at 100-1000 Hz.
   - This reflex model should feed emergency local control and summarized state updates into AerialWorld, which can continue operating at a slower predictive planning rate.

8. **Self-supervised training objectives**
   - Masked material modeling: mask sensor nodes or channels and reconstruct the missing pressure, strain, vibration, temperature, current, or load signals.
   - Future material prediction: predict body-state and actuator-load signals over a short horizon from current material signals and commanded actions.
   - Action-conditioned residual prediction: predict pose residuals, vibration changes, or actuator authority changes after a planned control input.
   - Cross-modal consistency: align material shocks, vibration spikes, and actuator-load changes with contact events, acceleration residuals, or predicted obstruction proximity.
   - Anomaly/degradation detection: learn normal material dynamics so high prediction error indicates possible contact, damage, fatigue, or actuator degradation.
   - Sim-to-real alignment: pretrain on simulated material proxies, then adapt with limited real instrumented-airframe data using reconstruction and domain-alignment losses.

### 3.5 Current Data

1. **Available data sources**
   - Tokyo PLATEAU + Gazebo synthetic urban UAV/rover data.
   - UAVScenes real aerial data.
   - Mid-Air and TartanAir synthetic aerial sequences.
   - nuScenes / nuScenes 6DoF as ground and augmented baselines.

2. **Recorded/used signals**
   - Occupancy grids, LiDAR point clouds where available, 6DoF poses, velocities, multi-frame temporal windows.

3. **Missing data for RFI alignment**
   - Distributed material-state data.
   - Actuator health/load data under degradation.
   - Contact, strain, airflow, and structural-fatigue ground truth.
   - Hardware timing/power data from onboard embedded deployment.

### 3.6 Metrics For Area 1

| Metric | Current Baseline To Report | Revolutionary Target To Propose | Why It Matters |
| --- | --- | --- | --- |
| Sensor-to-state latency | Measure current ROS/Gazebo/model pipeline | Sub-10 ms local material-state update for reflex variables | Captures closed-loop reflex speed |
| Occupancy recall near obstacles | Current validation recall/F1 on occupied voxels | High recall for thin/sparse hazards such as wires/facades | Avoids "all empty" collapse in airspace |
| Proprioceptive state accuracy | Not yet measured | Real-time estimate of deformation/load/fatigue within task-relevant tolerance | Enables graceful degradation |
| Power per state update | Not yet measured | Lower joules/update versus centralized sensor fusion | Directly addresses untethered endurance |
| Degraded-mode success rate | Simulated fault scenarios to be added | Safe return/hold/avoidance under sensor or actuator damage | Measures autonomy under harsh conditions |
| Sim-to-real transfer | Existing mixed synthetic/real loaders | Minimal performance loss from Gazebo to real UAV data | Measures deployability |

### 3.7 Development Strategy For Area 1

1. **Phase 1: Instrumented simulation**
   - Extend Gazebo worlds with wind/contact/fault events and proxy material-model channels.
   - Log actuator load, vibration, contact, synthetic strain, temperature, and sensor dropout.

2. **Phase 2: Material-model interface inputs**
   - Add material/proprioceptive channels to dataset schemas and model encoders.
   - Train ablations: conventional sensors only, material-model feedback only, combined feedback.
   - Add degradation-aware outputs for actuator authority, fault risk, and trajectory safety.

3. **Phase 3: Hardware-in-the-loop**
   - Use ArduPilot HITL or onboard computer integration to measure latency and power.
   - Test degraded sensing and actuator failure recovery.

4. **Phase 4: Material co-design**
   - Partner with materials/sensors teams to replace simulated proxy channels with real embodied sensing samples.
   - Optimize placement, bandwidth, and local preprocessing for UAV tasks.
   - Decide whether a separate high-rate material reflex model is justified by measured material-signal bandwidth and control-loop timing.

### 3.8 Risks For Area 1

1. **Material availability risk**
   - Embodied material sensors may not provide sufficient bandwidth, durability, or calibration stability.

2. **Integration risk**
   - Adding material-model channels may increase model complexity without reducing latency unless tightly scoped to reflex-relevant variables.

3. **Domain gap risk**
   - Simulated proxy material-model signals may not transfer to physical material behavior.

4. **Mitigation**
   - Start with measurable proxy channels, add ablation studies, and require each material channel to improve a specific flight metric.

## 4. Requested Area 2: Dynamic And Adaptive Closed-Loop Compute

Recommended length: 4 to 5 pages if the full response covers both areas.

### 4.1 Capability And Challenge Addressed

1. **Problem statement**
   - Centralized autonomy pipelines convert high-volume sensor data into decisions after multiple processing stages, increasing latency and power draw.
   - UAVs in dense urban environments need predictive, low-latency local decision support when communication and GPS are unreliable.

2. **Project capability**
   - The current AerialWorld kernel predicts future 3D occupancy and 6DoF pose sequences from compact temporal histories.
   - The 6DoF model supports action-conditioned inference so candidate trajectories can be evaluated before execution.
   - The training path is structured around common sample tensors: `history_occupancy`, `future_occupancy`, `history_poses`, `future_poses`.
   - The proposed extension adds `history_material_state`, `history_actions`, `fault_labels`, and `sensor_layout` as first-class inputs instead of bolting diagnostics onto the side.

3. **RFI linkage**
   - This is the project's primary response area: dynamic closed-loop compute for perception, planning, and control.
   - The write-up should state that the next step is moving this compute closer to the sensor/material boundary and using physical state variables as first-class inputs.

### 4.2 Existing State Of The Art And Limitations

1. **Existing occupancy world models**
   - Most are built for ground vehicles and shorter vertical ranges.
   - They often assume structured road scenes and dense ground-vehicle datasets.

2. **Limitations in current practice**
   - High-bandwidth sensor streaming.
   - GPU/CPU-centric processing.
   - Limited responsiveness to physical damage, contact, and material-model feedback.
   - Poor fit for sparse aerial free space and 6DoF motion.

3. **Predictive-kernel differentiators**
   - Aerial vertical voxel range.
   - Sparse-occupancy loss design.
   - UAV-specific 6DoF pose modeling.
   - Simulation-to-training pipeline using city-scale 3D geometry.
   - Candidate-trajectory evaluation through action-conditioned inference.

### 4.3 Theoretical And Simulation Discussion

1. **Closed-loop formulation**
   - Past occupancy and pose histories define a belief over future occupancy and pose.
   - Candidate controls or planned trajectories condition the future occupancy prediction.
   - The planner selects trajectories that minimize predicted collision, uncertainty, energy, and degradation risk.

2. **Latency reduction hypothesis**
   - Predictive occupancy can avoid waiting for full future sensor observation.
   - Embodied material-model variables can reduce reliance on centralized, high-resolution perception for reflex decisions.

3. **Single-pass or rapid adaptation path**
   - Use uncertainty, relocalization, online calibration, and material-state residuals to adapt without full retraining.
   - Add few-shot adaptation benchmarks: new city block, sensor dropout, wind corridor, actuator degradation, partial structural damage.

4. **Multi-modal compute path**
   - Fuse occupancy, 6DoF pose, LiDAR/camera-derived perception, IMU, and proposed material-state channels.
   - Preserve signal identity where possible rather than forcing all inputs through conventional image-like representations.

### 4.4 Development Strategy Versus Requested Metrics

1. **Near-term: benchmark current model**
   - Report IoU, precision, recall, F1, pose error, per-timestep IoU, inference latency, memory use, and throughput.
   - Separate synthetic Tokyo results from real UAVScenes results.

2. **Mid-term: close the loop**
   - Integrate model output with a trajectory planner and ArduPilot/Gazebo controller.
   - Compare reactive planning, conventional occupancy mapping, and obstruction-aware planning with material-model feedback.
   - Score candidate trajectories using predicted occupancy, pose uncertainty, actuator authority, and degradation risk.

3. **Mid-term: dynamic/adaptive tests**
   - Add online adaptation scenarios: new urban geometry, wind, sensor dropout, moving obstacles, degraded actuator authority, and material-state anomalies.
   - Pretrain the untethered material model with masked material modeling, future material prediction, and action-conditioned residual prediction before fine-tuning on any labeled fault/degradation data.

4. **Long-term: material-proximal compute**
   - Compress state representations for edge or sensor-proximal deployment.
   - Evaluate whether local material-derived state updates can bypass high-volume sensor processing for reflex loops.
   - If material channels support high-rate control, add a separate reflex model that produces fast body-state summaries for AerialWorld and emergency control.

### 4.5 Metrics For Area 2

| Metric | Current Baseline To Report | Revolutionary Target To Propose | Why It Matters |
| --- | --- | --- | --- |
| Closed-loop latency | Measure sensor-to-planner-to-command time in simulation | Reflex-relevant loop under 20 ms; predictive planning under 100 ms | Directly addresses low-latency autonomy |
| Inference energy | Measure joules/inference on GPU/edge target | Order-of-magnitude reduction through compact state and edge deployment | Untethered endurance |
| Future occupancy IoU/F1 | Existing validation metrics | Maintain high obstacle recall across 6-frame horizon | Predictive collision avoidance |
| Thin obstacle recall | Add wire/pole/facade benchmark | High recall at low false-negative rate | Critical UAV hazard class |
| Pose prediction error | Existing pose metrics | Stable 6DoF forecast under aggressive maneuvers | Enables action-conditioned planning |
| Online adaptation time | New benchmark | Adapt within one/few passes to new city or damage mode | RFI asks for rapid online adaptation |
| Candidate trajectory ranking | Action-conditioned inference benchmark | Correctly rank safe vs unsafe trajectories in real time | Links perception to autonomous action |
| Bandwidth reduction | Compare raw sensor stream to compact state | Large reduction in transmitted data with preserved safety | Addresses communication-limited missions |
| Robustness under degradation | New sensor/actuator/material fault tests | Graceful performance decline and safe recovery | Physical intelligence and resilience |
| Material-model usefulness | Ablate conventional sensors vs material-model feedback vs combined feedback | Material channels improve safety/latency/degradation metrics enough to justify hardware complexity | Prevents adding sensors without mission value |

### 4.6 Current Data And Implementation Evidence

1. **Repository evidence**
   - `models/occworld_6dof.py`: 3D occupancy encoder, pose encoder, temporal model, occupancy decoder, uncertainty/relocalization/place embeddings, action conditioning.
   - `dataset/`: common temporal occupancy/pose sample format across Gazebo, UAVScenes, nuScenes, Mid-Air, and TartanAir.
   - `losses/occupancy.py`: sparse occupancy supervision and anti-collapse terms.
   - `training/validation.py`: IoU, precision, recall, F1, and pose metrics.
   - `docs/architecture_blueprint.md`: Gazebo, ArduPilot, ROS 2, MAVROS2, BEVFusion, and OccWorld data flow.
   - Proposed additions: graph-based `MaterialEmbodimentModel`, material-state dataset fields, self-supervised material pretraining losses, fault/degradation labels, actuator-authority head, and trajectory-safety scoring head.

2. **Current limitations to acknowledge**
   - No current material-embedded computation.
   - No measured onboard power/latency values unless benchmarked before submission.
   - Current strongest evidence is software/simulation; hardware validation must be proposed.

### 4.7 Estimated Time To Availability

1. **0-3 months**
   - Produce RFI-ready metrics from current model.
   - Add closed-loop Gazebo evaluation.
   - Add latency and memory benchmarks.

2. **3-6 months**
   - Add material/proprioceptive proxy channels.
   - Add dynamic fault and degradation scenarios.
   - Run action-conditioned trajectory ranking benchmark.
   - Train and ablate the extended AerialWorld model with material-state inputs.

3. **6-12 months**
   - Hardware-in-the-loop demonstration with ArduPilot.
   - Edge deployment latency/power characterization.
   - Initial embodied sensor integration with partner hardware.
   - Decide whether a high-rate companion reflex model is required based on measured material-sensor bandwidth and control-loop latency.

4. **12-24 months**
   - Full UAV testbed with untethered material-model sensing.
   - Demonstrate reduced communication dependence and degraded-mode autonomy.

### 4.8 Risks For Area 2

1. **Compute risk**
   - Dense 3D occupancy grids are memory intensive for edge platforms.
   - Mitigation: sparse occupancy, latent tokens, quantization, temporal caching, lower-rate global model plus high-rate reflex channels.

2. **Adaptation risk**
   - Online adaptation may destabilize safety-critical predictions.
   - Mitigation: uncertainty gating, fallback controllers, conservative collision buffers, offline pretraining with domain randomization.

3. **Evaluation risk**
   - Synthetic urban geometry may overstate performance.
   - Mitigation: test on UAVScenes and hardware-in-loop scenarios; report sim-to-real gaps explicitly.

4. **RFI fit risk**
   - DARPA excludes software-only AI/ML responses.
   - Mitigation: make the untethered material model and hardware co-design plan central, and present AerialWorld as one existing kernel inside the obstruction forecasting part.

## 5. Cross-Area Integration Story

Use this section to show the interaction DARPA requested across both challenge areas.

1. **Core thesis**
   - Sensing/actuation materials provide low-latency physical state variables; the obstruction forecasting stack converts those variables plus occupancy/pose history into local future-world state; the controller acts before hazards fully enter the conventional sensor pipeline.

2. **Data path**
   - Untethered material model -> compact interface encoder -> future obstruction/pose prediction -> candidate trajectory scoring -> controller command -> material/actuator feedback.
   - High-rate material reflex model, if added, remains a companion loop: material sensors -> reflex state summary/emergency action -> AerialWorld/planner.

3. **Why one area reshapes the other**
   - Better material-level proprioception reduces uncertainty in future pose and actuator authority.
   - Obstruction forecasting identifies which material-model variables matter most, guiding sensor placement and material design.

4. **Potential demonstration**
   - UAV navigating a dense urban canyon in Gazebo/HITL with simulated or real material-model channels, sensor dropout, and actuator degradation.
   - Compare conventional autonomy against material-aware obstruction forecasting on latency, safety, power, and recovery behavior.

## 6. Not-Of-Interest Avoidance Checklist

The response should explicitly avoid these pitfalls:

1. **Do not submit only a mission concept**
   - Tie every mission benefit to a hardware, sensor, material-model, or compute-interface gap.

2. **Do not frame it as software-only AI**
   - Keep the physical intelligence interface central.

3. **Do not rely on conventional CPU/GPU processing as the end state**
   - Use current GPU training as development infrastructure, then propose edge/material-proximal deployment.

4. **Do not present incremental model improvements as the main point**
   - Emphasize transformed closed-loop latency, physical-state awareness, and reduced communication dependence.

5. **Do not claim completed material compute without evidence**
   - Separate current implementation, proposed extensions, and partner-dependent hardware work.

## 7. Suggested Figures And Tables

1. **Figure 1: System concept**
   - Untethered material model + occupancy/pose history -> obstruction forecasting kernel -> trajectory selection -> controller/actuator feedback.

2. **Figure 2: Closed-loop data flow**
   - Existing Gazebo/ArduPilot/ROS 2 stack with the future untethered material-model interface highlighted.

3. **Figure 3: Action-conditioned inference**
   - Multiple candidate UAV trajectories with predicted future occupancy and collision risk.

4. **Table 1: RFI area mapping**
   - RFI requested subtopic, current capability, proposed extension, metric.

5. **Table 2: Metrics**
   - State-of-the-art/current baseline, target, measurement method, risk.

## 8. References

Use up to 2 pages. Suggested categories:

1. **Project references**
   - AerialWorld paper / repository as the current occupancy/pose kernel reference.
   - OccWorld and related occupancy world model work.

2. **Datasets and simulation**
   - Tokyo PLATEAU.
   - Gazebo.
   - ArduPilot.
   - UAVScenes.
   - Mid-Air.
   - TartanAir.
   - nuScenes.

3. **Embodied intelligence / physical compute**
   - Robot Learning with Sensorimotor Pre-training as support for masked, self-supervised sensor/action/proprioception modeling.
   - Self-supervised soft robot proprioception as support for pretraining from unannotated material/body sensor streams before limited supervised fine-tuning.
   - Robot body schema learning from full-body extero/proprioception as support for learning body structure from onboard sensors.
   - Graph neural networks for aerospace structural health monitoring as support for treating the airframe and sensor network as a graph for damage/degradation detection.
   - Sim-to-real soft-robot proprioception work such as KineSoft as support for learning deformation state from internal strain sensing and transferring from simulation to hardware.

## 9. Recommended Final Page Budget

| Section | Pages |
| --- | ---: |
| Cover page | 1 |
| Executive summary | 0.5 |
| Area 1: Actuation and sensing | 2.0 |
| Area 2: Dynamic/adaptive closed-loop compute | 3.0 |
| Cross-area integration and demonstration | 1.0 |
| Risk, timeline, and metrics consolidation | 1.5 |
| References | 2 |

Total technical response: 8 pages maximum when addressing both requested areas.
