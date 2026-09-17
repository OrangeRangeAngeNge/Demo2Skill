# Demo2Skill: Learning Human-Like Robot Manipulation Using GPT as a Coding Agent

**Distilling human demonstrations into reusable, executable robot skills.**

Demo2Skill explores how existing manipulation data can expand the capabilities of GPT-based embodied agents, with GPT Astra as the target coding agent. We aim to turn human demonstrations into simulation trajectories, distill those trajectories into skill code, and make the resulting skills available for new manipulation tasks.

Our scope includes both dexterous hands and grippers performing human-like manipulation. The first stage is **Ego2Skill**: a fast path from egocentric demonstrations to simulation and, ultimately, reusable skills. **Action2Skill**, using teleoperated trajectories, is planned next.

## Why demonstrations as a source of skills?

A rollout-driven Code-as-Policy workflow asks a coding agent to propose a policy, execute it, inspect the outcome, and revise its code. When this loop relies primarily on the agent's own attempts, collecting useful experience can be slow and limited in diversity. Dexterous manipulation makes this particularly challenging: coordinated finger motion, contact transitions, and precise object interactions are difficult to discover through repeated code generation alone.

Human demonstrations offer an additional source of experience. They contain examples of how to approach, grasp, stabilize, and manipulate objects. Demo2Skill aims to recover that experience in simulation and turn it into executable skills that a coding agent can reuse and adapt.

The goal is to collect high-quality skills more efficiently and improve manipulation success, especially for dexterous tasks. The videos below show initial reconstruction and policy demonstrations; quantitative skill-transfer and success-rate evaluations are part of the roadmap.

## From data to skill

```text
Human demonstration data
  ├── Egocentric video → Ego2Skill: fast Real2Sim → simulation trajectories
  └── Teleoperation    → Action2Skill: trajectory processing [planned]
                                     ↓
                      Simulation validation and refinement
                                     ↓
                      GPT Astra skill distillation
                                     ↓
                      Reusable, executable skill library
                                     ↓
                      Code-as-Policy task execution
                                     ↓
                      Rollout feedback and skill refinement
```

Here, **skill distillation** means converting demonstration-derived trajectories and task structure into reusable policy code. The intended output goes beyond a fixed trajectory replay: a skill should expose an interface that an agent can call, parameterize, and compose with other skills. Simulation provides a place to test execution and refine the skill before evaluating its reuse across tasks and initial conditions.

## Part I — Ego2Skill

Ego2Skill starts with existing egocentric manipulation data. The immediate focus is rapid Real2Sim: reconstructing the demonstrated interaction and obtaining a robot trajectory in simulation, providing a concrete starting point for subsequent policy development and skill distillation.

The intended workflow is:

1. **Observe the demonstration.** Identify the manipulated objects, hand motion, and interaction sequence in an ego video.
2. **Recover the interaction in simulation.** Reconstruct an approximate scene and retarget the demonstrated motion to the robot embodiment.
3. **Validate and refine the trajectory.** Use simulation feedback to assess execution and identify motion or contact issues that require correction.
4. **Distill a skill with GPT Astra.** Convert the recovered experience into executable policy code with reusable task parameters.
5. **Reuse the skill through Code-as-Policy.** Let the agent invoke and adapt the skill for subsequent manipulation tasks.

The current showcase focuses on the fast Real2Sim stage and GPT-agent policy execution in simulation. The skill-distillation pipeline and reusable interfaces will be documented with their release.

### Ego → simulation demos

Two examples of the automatic Ego Real2Sim workflow. Click a preview to open its video.

#### Center-flush interaction

[![Ego Real2Sim: center-flush comparison](assets/ego_real2sim_center_flush.jpg)](assets/ego_real2sim_center_flush.mp4)

[▶ Watch the comparison · 14 s](assets/ego_real2sim_center_flush.mp4)

#### Curved extraction

[![Ego Real2Sim: curved-extraction comparison](assets/ego_real2sim_curved_extract.jpg)](assets/ego_real2sim_curved_extract.mp4)

[▶ Watch the comparison · 12 s](assets/ego_real2sim_curved_extract.mp4)

### GPT-agent policy in simulation

A Jenga manipulation policy executed in simulation, shown from close-up and egocentric viewpoints.

#### Close-up view

[![GPT-agent Jenga policy: close-up view](assets/gpt_policy_closeup.jpg)](assets/gpt_policy_closeup.mp4)

[▶ Watch the close-up · 20 s](assets/gpt_policy_closeup.mp4)

#### Egocentric view

[![GPT-agent Jenga policy: egocentric view](assets/gpt_policy_ego.jpg)](assets/gpt_policy_ego.mp4)

[▶ Watch the egocentric rollout · 20 s](assets/gpt_policy_ego.mp4)

All four videos are collected in [`assets/`](assets/). Their original run paths are recorded in [`assets/manifest.json`](assets/manifest.json).

## Roadmap

- [x] Showcase initial Ego2Skill Real2Sim examples and GPT-agent simulation policy demos.
- [ ] Release the Ego2Skill Real2Sim pipeline, including scene reconstruction, motion retargeting, and trajectory export.
- [ ] Release GPT Astra skill distillation from demonstration-derived simulation trajectories.
- [ ] Release the Code-as-Policy workflow for skill invocation, composition, and refinement.
- [ ] Add Action2Skill for distilling skills from teleoperated trajectories.
- [ ] Evaluate skill quality, collection efficiency, and downstream manipulation success across dexterous hands and grippers.

## Release status

This initial release includes the project overview and demonstration videos. The Ego2Skill Real2Sim pipeline, GPT Astra skill-distillation workflow, and Code-as-Policy implementation will be released in subsequent updates.
