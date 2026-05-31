// ============================================================================
//  【模块精读 · 优化后端（G2O）接口】 include/g2o_optimization/g2o_optimization.h
// ----------------------------------------------------------------------------
//  AirSLAM 的后端 *只用 G2O*（基于图优化/最小二乘的 BA、位姿图），未使用 Ceres。
//  本头文件声明了所有优化入口，按用途分三组：
//   (1) 在线（VO/VIO）：
//       · AddFrameVertex：把帧位姿(及速度/零偏)加入图，支持是否固定、是否加 IMU 约束；
//       · LocalmapOptimization：滑窗/局部地图 BA，联合优化位姿+3D点+3D线(+IMU)；
//       · FrameOptimization：仅优化单帧位姿(点/线固定)，用于跟踪与重定位精修；
//       · SolvePnPWithCV：OpenCV PnP+RANSAC 给位姿初值与内点。
//   (2) IMU 初始化：IMUInitialization / ComputeGyrBias / ComputeVelocity 及一系列
//       Validate* 校验函数（估计陀螺零偏、速度、重力方向 Rwg）。
//   (3) 离线地图优化（Map Refinement，对应 mr_*.launch）：
//       · PoseGraphOptimization：回环后用相对位姿约束做位姿图优化，消累积漂移；
//       · GlobalBA：全局光束法平差，联合精修所有关键帧+点+线，得到长期可复用地图。
//  约定：位姿/点/线/速度/零偏在图中以「同名 id 错位偏移」分配顶点 id，避免冲突；
//        点线均设 setMarginalized(true)（Schur 消元加速）；鲁棒核用 Huber。
// ============================================================================
#ifndef G2O_OPTIMIZATION_H_
#define G2O_OPTIMIZATION_H_

#include <vector>

#include "read_configs.h"
#include "camera.h"
#include "frame.h"
#include "mappoint.h"
#include "map.h"
#include "g2o_optimization/types.h"

void AddFrameVertex(FramePtr frame, MapOfPoses& poses, int id_camera, bool fix_this_frame);
void AddFrameVertex(FramePtr frame, MapOfPoses& poses, int id_camera, MapOfVelocity& velocities, MapOfBias& biases, 
    VectorOfIMUConstraints& imu_constraints, bool fix_this_frame, bool add_imu_constraint, bool use_updated_bias=false);

// pose, velocaity and bias of same frame have same key, i.e. id.
void LocalmapOptimization(MapOfPoses& poses, MapOfPoints3d& points, MapOfLine3d& lines, 
    MapOfVelocity& velocities, MapOfBias& biases, std::vector<CameraPtr>& camera_list, 
    VectorOfMonoPointConstraints& mono_point_constraints, VectorOfStereoPointConstraints& stereo_point_constraints, 
    VectorOfMonoLineConstraints& mono_line_constraints, VectorOfStereoLineConstraints& stereo_line_constraints,
    VectorOfIMUConstraints& imu_constraints, const Eigen::Matrix3d& Rwg, const OptimizationConfig& cfg);

int FrameOptimization(MapOfPoses& poses, MapOfPoints3d& points, MapOfLine3d& lines,
    MapOfVelocity& velocities, MapOfBias& biases, std::vector<CameraPtr>& camera_list, 
    VectorOfMonoPointConstraints& mono_point_constraints, VectorOfStereoPointConstraints& stereo_point_constraints, 
    VectorOfMonoLineConstraints& mono_line_constraints, VectorOfStereoLineConstraints& stereo_line_constraints,
    VectorOfIMUConstraints& imu_constraints, Eigen::Matrix3d& Rwg, const OptimizationConfig& cfg);

bool IMUInitialization(MapOfPoses& poses, MapOfVelocity& velocities, Bias& bias, std::vector<CameraPtr>& camera_list,
    VectorOfIMUConstraints& imu_constraints, Eigen::Matrix3d& Rwg);

int SolvePnPWithCV(FramePtr frame, std::vector<MappointPtr>& mappoints, Eigen::Matrix4d& pose, std::vector<int>& inliers);

// frames: [n, n-1, n-2....]
bool ComputeGyrBias(std::vector<FramePtr>& frames, Eigen::Vector3d& dbg);
bool ComputeVelocity(std::vector<FramePtr>& frames, Eigen::Vector3d& gw);

// frames: [n, n-1, n-2....], for debugging
void ValidateGyrBias(std::vector<FramePtr>& frames); 
void ValidateVelocity(std::vector<FramePtr>& frames, Eigen::VectorXd x);
void ValidateError(std::vector<FramePtr>& frames, const Eigen::Vector3d& gw);
bool ValidateError(MapOfPoses& poses, MapOfVelocity& velocities, Bias& bias, std::vector<CameraPtr>& camera_list,
    VectorOfIMUConstraints& imu_constraints, Eigen::Matrix3d& Rwg, const Eigen::Vector3d& prior_gyr_bias, const Eigen::Vector3d& prior_acc_bias);
void ValidateIMUInitialization(std::vector<FramePtr>& frames);


// for offline map refinement
void PoseGraphOptimization(MapOfPoses& poses, std::vector<CameraPtr>& camera_list, VectorOfRelativePoseConstraints& relative_pose_constraints);
void GlobalBA(MapPtr _map, const OptimizationConfig& cfg, bool point_outlier_rejection, 
    bool line_outlier_rejection, int first_iterations, int second_iterations);

#endif  // G2O_OPTIMIZATION_H_