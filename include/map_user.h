// ============================================================================
//  【模块精读 · 重定位 / 结构图】 include/map_user.h
// ----------------------------------------------------------------------------
//  MapUser 负责「加载已建好的地图 + 用单目查询图做重定位」，对应 reloc_*.launch，
//  是 AirSLAM「一次建图、长期(跨光照)复用」的落地承载。关键成员：
//    · _database：基于点特征(SuperPoint 描述子)的 BoW 数据库，做候选关键帧召回；
//    · _junction_database：基于 junction 的 BoW 数据库 —— 配合「结构图」做几何校验，
//      这是对抗长期光照变化的核心（结构拓扑比像素外观稳定得多）；
//    · _map：关键帧 + 3D点/线 + 共视图，重定位最终要在它上面解算 6DoF 位姿。
//  Relocalization() 的完整流水线（实现见 src/map_user.cc，含逐段注释）：
//    检测特征 → 点 BoW 查询召回 → 共视分组打分 → junction「结构图(sentence)」
//    几何校验加权重排 → 对 Top 候选做特征匹配 → PnP 求位姿 → (可选)G2O 位姿精修。
//  RelocalizationGroupCandidate：一个「以某关键帧为代表 + 其共视帧」的候选分组及其得分。
// ============================================================================
#ifndef MAP_USER_H_
#define MAP_USER_H_

#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <Eigen/Core>

#include "feature_detector.h"
#include "super_glue.h"
#include "read_configs.h"
#include "imu.h"
#include "dataset.h"
#include "camera.h"
#include "frame.h"
#include "point_matcher.h"
#include "line_processor.h"
#include "map.h"
#include "ros_publisher.h"
#include "g2o_optimization/types.h"
#include "bow/database.h"

struct RelocalizationGroupCandidate{
  RelocalizationGroupCandidate(): group_score(0) {}

  std::set<FramePtr> group_frames;
  double group_score;
};

class MapUser{
public:
  MapUser();
  MapUser(RelocalizationConfigs& configs, ros::NodeHandle nh);

  void LoadMap(const std::string& map_root);
  void LoadVocabulary(const std::string voc_path);
  bool Relocalization(cv::Mat& image, Eigen::Matrix4d& pose);

  Eigen::Matrix4d GetBaseFramePose();
  double GetBaseFrameTimestamp();

  // Visualization
  void PubMap();
  void StopVisualization();

public:
  int new_frame_id;

private:
  // class
  RelocalizationConfigs _configs;
  FeatureDetectorPtr _feature_detector;
  PointMatcherPtr _point_matcher;
  MapPtr _map;
  CameraPtr _camera;

  // for relocalization
  DatabasePtr _database;
  DatabasePtr _junction_database;

  // for visualization
  RosPublisherPtr _ros_publisher;
  bool _stop;
  std::thread _visualization_thread;

  RelocMessagePtr _reloc_message;
};

#endif  // MAP_USER_H_