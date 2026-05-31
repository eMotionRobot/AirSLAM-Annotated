# output/ —— 模型权重目录（本精读版已剔除）

为保持本「带注释精读版」仓库轻量，**未包含**上游的大体积 ONNX 模型权重（约 175MB）。
实际编译运行 AirSLAM 时，请从上游仓库获取以下文件并放入本目录：

| 文件 | 用途 |
| :--- | :--- |
| `plnet_s0.onnx` | PLNet 第一段：共享主干 + 关键点/线初判（见 `src/plnet.cpp` construct_network_stage1） |
| `plnet_s1.onnx` | PLNet 第二段：线 LoI 特征精修与打分（construct_network_stage2） |
| `superpoint_v1_sim_int32.onnx` | 可选 SuperPoint 点特征（use_superpoint=true 时） |
| `superpoint_lightglue.onnx` | LightGlue 点匹配器 |
| `superglue_indoor_sim_int32.onnx` / `superglue_outdoor_sim_int32.onnx` | SuperGlue 点匹配器（可选） |

> 首次运行时这些 ONNX 会被 TensorRT 编译为 `*.engine` 缓存（见 `PLNet::save_engine`），
> `.engine` 已在 `.gitignore` 中忽略。

获取方式：上游仓库 <https://github.com/sair-lab/AirSLAM> 的 `output/` 目录。
