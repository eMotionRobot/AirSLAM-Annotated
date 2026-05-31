# AirSLAM-Annotated

本仓库是 **AirSLAM**（*An Efficient and Illumination-Robust Point-Line Visual SLAM System*，IEEE T-RO 2025）的**源码精读 + 中文注释版**：在上游源码基础上，对四大关键模块逐一加入中文注释，并配套技术分析文档。

## 内容

- 📘 **[注释导读（Annotated Guide）](./注释导读.md)** —— 四大模块的文件索引、系统数据流总览与推荐阅读路径（**建议从这里开始**）。
- 📄 **[AirSLAM 技术深度分析](./AirSLAM技术深度分析.md)** —— 系统架构、关键 SLAM 技术与设计关注点的详细拆解，含与 ORB-SLAM3 / DROID-SLAM / GS-SLAM 的对比及落地借鉴。
- 💻 **带中文注释的上游源码** —— 见 `src/` 与 `include/`，每个关键文件顶部有「模块精读」横幅 + 关键函数内联注释。
- 📎 **[README.upstream.md](./README.upstream.md)** —— 上游原始 README（编译/运行/数据格式说明）。

### 已注释的四大模块

| 模块 | 主要文件 |
| :--- | :--- |
| ① PLNet 推理封装 | `src/plnet.cpp`、`include/plnet.h`、`src/feature_detector.cc` |
| ② 点线前端 | `src/line_processor.cc`、`include/map_builder.h`、`src/map_builder.cc` |
| ③ G2O 优化后端 | `include/g2o_optimization/g2o_optimization.h`、`src/g2o_optimization/g2o_optimization.cc` |
| ④ 重定位 · 结构图 | `include/map_user.h`、`src/map_user.cc`、`src/bow/database.cc` |

## 关于 AirSLAM

AirSLAM 是一套**混合式（学习前端 + 几何后端）视觉 SLAM 系统**，核心特点：

- **抗光照**：同时应对短期（曝光/闪烁/弱纹理）与长期（昼夜/季节）光照挑战
- **点 + 线特征**：统一网络 PLNet 同时提取关键点与结构线，点线耦合优化
- **高效可复用**：TensorRT 加速，PC ~73Hz / 嵌入式 ~40Hz；一次建图、多次（单目）重定位
- **双模式**：V-SLAM / VI-SLAM（IMU 可选），双目输入

## 重要说明

- 本精读版为减小体积，**剔除了模型权重 `output/*.onnx`（~175MB）与词典 `voc/*.bin`（~12MB）**；实际编译运行请按 `output/README.md`、`voc/README.md` 从上游补齐。
- 上游许可证为 **GPL-3.0**，本注释衍生版同样遵循 GPL-3.0（见 `LICENSE.md`）。注释仅为学习研读用途，著作权归原作者。

## 参考

- 论文：<https://arxiv.org/abs/2408.03520>
- 官方代码：<https://github.com/sair-lab/AirSLAM>
- 项目主页：<https://sairlab.org/airslam/>
