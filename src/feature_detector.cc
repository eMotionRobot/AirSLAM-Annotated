// ============================================================================
//  【模块精读 · 点线前端 / 特征检测分发】 src/feature_detector.cc
// ----------------------------------------------------------------------------
//  FeatureDetector 是前端「感知层」的统一入口，封装两类检测器：
//    · _plnet：默认路径，PLNet 同时出「点 + 线 (+junction)」；
//    · _superpoint：当 use_superpoint=true 时，仅用 SuperPoint 出点（兼容/对照）。
//
//  一组重载的 Detect() 覆盖了不同需求：
//    单目： 仅点 / 点+线 / 点+线+junction(重定位建图时用)；
//    双目： 左右图分别检测，左图可带 junction，右图只需点+线用于双目三角化。
//  设计动机：把「用哪个网络、出哪些特征」的选择收敛到一处，上层(map_builder /
//  map_user)只面向 Detect() 接口，不关心底层是 PLNet 还是 SuperPoint。
//  注意：线特征本身判别力弱，AirSLAM 不直接匹配线描述子，而是借「点-线归属 +
//  点匹配」来间接匹配线（见 line_processor.cc 的 AssignPointsToLines / MatchLines）。
// ============================================================================
#include <opencv2/opencv.hpp>

#include "plnet.h"
#include "feature_detector.h"
#include "utils.h"

FeatureDetector::FeatureDetector(const PLNetConfig& plnet_config) : _plnet_config(plnet_config){
  if(_plnet_config.use_superpoint){
    SuperPointConfig superpoint_config;
    superpoint_config.max_keypoints = plnet_config.max_keypoints;
    superpoint_config.keypoint_threshold = plnet_config.keypoint_threshold;
    superpoint_config.remove_borders = plnet_config.remove_borders;
    superpoint_config.dla_core = -1;

    superpoint_config.input_tensor_names.push_back("input");
    superpoint_config.output_tensor_names.push_back("scores");
    superpoint_config.output_tensor_names.push_back("descriptors");

    superpoint_config.onnx_file = plnet_config.superpoint_onnx;
    superpoint_config.engine_file = plnet_config.superpoint_engine;

    _superpoint = std::shared_ptr<SuperPoint>(new SuperPoint(superpoint_config));
    if (!_superpoint->build()){
      std::cout << "Error in SuperPoint building" << std::endl;
      exit(0);
    }
  }

  _plnet = std::shared_ptr<PLNet>(new PLNet(_plnet_config));
  if (!_plnet->build()){
    std::cout << "Error in FeatureDetector building" << std::endl;
    // exit(0);
  }
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features){
  bool good_infer = false;
  if(_plnet_config.use_superpoint){
    good_infer = _superpoint->infer(image, features);
  }else{
    std::vector<Eigen::Vector4d> lines;
    good_infer = Detect(image, features, lines);
  }


  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
    std::vector<Eigen::Vector4d>& lines){
  Eigen::Matrix<float, 259, Eigen::Dynamic> junctions;
  bool good_infer = _plnet->infer(image, features, lines, junctions);
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions){
  bool good_infer = _plnet->infer(image, features, lines, junctions, true);
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features){
  bool good_infer_left = Detect(image_left, left_features);
  bool good_infer_right = Detect(image_right, right_features);
  bool good_infer = good_infer_left & good_infer_right;
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, 
    std::vector<Eigen::Vector4d>& left_lines, 
    std::vector<Eigen::Vector4d>& right_lines){
  bool good_infer_left = Detect(image_left, left_features, left_lines);
  bool good_infer_right = Detect(image_right, right_features, right_lines);
  bool good_infer = good_infer_left & good_infer_right;
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, std::vector<Eigen::Vector4d>& left_lines, 
    std::vector<Eigen::Vector4d>& right_lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions){
  bool good_infer_left = Detect(image_left, left_features, left_lines, junctions);
  bool good_infer_right = Detect(image_right, right_features, right_lines);

  bool good_infer = good_infer_left & good_infer_right;
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}