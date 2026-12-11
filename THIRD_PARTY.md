# External assets and attribution

This repository contains project-specific integration code and a scene template derived from Unitree's G1 description. The root Apache-2.0 license does not replace third-party licenses.

| Component | Source / pinned revision | Terms |
| --- | --- | --- |
| G1 body description and external meshes | [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d) | [Unitree BSD-3-Clause notice](assets/licenses/UNITREE.txt); applies also to the derived G1 portions of `assets/scene/gantry.xml` |
| G1 Dex3 hand description and external meshes | [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda) | [Upstream license](assets/licenses/GR00T-WBC.txt), [third-party notices](assets/licenses/GR00T-WBC-NOTICES.txt) |
| SONIC locomotion parameters / model interface | [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic) | [Code and model license text](assets/licenses/GEAR-SONIC.txt) |
| External SONIC planner, encoder and decoder weights | [nvidia/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f) | NVIDIA Open Model License; weights are downloaded separately |
| Isaac Sim / PhysX runtime | NVIDIA Isaac Sim 6.1, separately installed | NVIDIA distribution terms; not redistributed here |

`assets/downloads.json` records exact source URLs and SHA-256 checksums for external robot assets and model weights. The downloader verifies those checksums. Generated simulation footage and measurement records are included as project results; robot appearances derive from the attributed descriptions above.

DashSplat, Tesla Reality View and GR00T VLA are discussed as background in project history. Their generative models are not dependencies of the final living-room experiment.
