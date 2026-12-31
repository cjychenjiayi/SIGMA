# Planning in CARLA

[Watch the four-vehicle comparison](media/SIGMA.mp4) · [Try the Town06 demo](forward_sim/) · [Run the closed-loop CARLA environment](../carla_env/) · [Reproduce the fleet results](../carla_env/fleet/)

![OCP and SIGMA trajectories in CARLA](media/Drive-Light.png)

Four vehicles share two cloud service slots. In the example below, [OCP](https://arxiv.org/abs/2504.18057) and [SIGMA](https://arxiv.org/abs/2610.09520) both select Town03. OCP selects Town04-1 next, while SIGMA selects Town06, where assistance helps the vehicle avoid a detour.

![Camera views and planned paths at the four decision points](media/SIGMA-Fleet-Light.png)

## References

We use [CARLA](https://proceedings.mlr.press/v78/dosovitskiy17a.html) for simulation and [RDA](https://doi.org/10.1109/LRA.2023.3242138) for motion planning. The two Town04 scenarios are adapted from [EARN](https://doi.org/10.1109/TMECH.2024.3419436).

- Han et al., *RDA: An Accelerated Collision Free Motion Planner for Autonomous Navigation in Cluttered Environments*, IEEE Robotics and Automation Letters, 2023.
- Li et al., *Edge Accelerated Robot Navigation With Collaborative Motion Planning*, IEEE/ASME Transactions on Mechatronics, 2025.
- Chen et al., *Opportunistic Collaborative Planning With Large Vision Model Guided Control and Joint Query-Service Optimization*, IROS, 2025.

[BibTeX](../references.bib)
