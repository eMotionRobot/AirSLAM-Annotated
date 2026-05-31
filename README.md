# AirSLAM-Annotated

本仓库用于对 **AirSLAM**（*An Efficient and Illumination-Robust Point-Line Visual SLAM System*，IEEE T-RO 2025）进行技术研读与注释。

## 内容

- 📄 **[AirSLAM 技术深度分析](./AirSLAM技术深度分析.md)** —— 对 AirSLAM 的系统架构、关键 SLAM 技术与设计关注点的详细拆解，含与 ORB-SLAM3 / DROID-SLAM / GS-SLAM 的对比，以及对边缘 AI / 具身智能项目的落地借鉴。

## 关于 AirSLAM

AirSLAM 是一套**混合式（学习前端 + 几何后端）视觉 SLAM 系统**，核心特点：

- **抗光照**：同时应对短期（曝光/闪烁/弱纹理）与长期（昼夜/季节）光照挑战
- **点 + 线特征**：统一网络 PLNet 同时提取关键点与结构线，点线耦合优化
- **高效可复用**：TensorRT 加速，PC ~73Hz / 嵌入式 ~40Hz；一次建图、多次（单目）重定位
- **双模式**：V-SLAM / VI-SLAM（IMU 可选），双目输入

## 参考

- 论文：<https://arxiv.org/abs/2408.03520>
- 官方代码：<https://github.com/sair-lab/AirSLAM>
- 项目主页：<https://sairlab.org/airslam/>
