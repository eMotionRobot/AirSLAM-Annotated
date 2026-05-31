# voc/ —— 词袋词典目录（本精读版已剔除）

为保持仓库轻量，**未包含**上游的 BoW 词典文件（约 12MB）。实际运行重定位时，
请从上游获取并放入本目录：

| 文件 | 用途 |
| :--- | :--- |
| `point_voc_L4.bin` | 基于 SuperPoint 描述子训练的词袋词典（见 `src/bow/database.cc` 的 `LoadVocabulary`） |

该词典用于重定位阶段的候选关键帧召回（`Database::Query`）。词典与地图随
boost 序列化一起加载，配合「junction 结构图」完成抗光照重定位。

获取方式：上游仓库 <https://github.com/sair-lab/AirSLAM> 的 `voc/` 目录。
