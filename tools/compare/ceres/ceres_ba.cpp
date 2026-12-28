// The bundle adjustments of `calib-bench ceres`, written for Ceres Solver.
//
//   ceres_ba PROBLEM THREADS REPEATS default|tight SOLVER...
//
// Reads a problem file, solves it REPEATS times with each linear solver
// (DENSE_SCHUR, ...) and prints one JSON line per solver. `default` stops by
// Ceres' default tolerances, `tight` iterates down to working precision.
//
// Each solve is timed from the data in memory to the solution: building the
// ceres::Problem and ceres::Solve.
//
// Every residual is `observed pixel - projection`, with static automatic
// derivatives. A pose is [qx qy qz qw tx ty tz]; `a_se3_b` maps b to a.
#include <ceres/ceres.h>

#include <Eigen/Geometry>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

template <typename T>
using Vec3 = Eigen::Matrix<T, 3, 1>;

template <typename T>
Vec3<T> Transform(const T* a_se3_b, const Vec3<T>& b) {
  const Eigen::Map<const Eigen::Quaternion<T>> q(a_se3_b);
  return q * b + Eigen::Map<const Vec3<T>>(a_se3_b + 4);
}

template <typename T>
Vec3<T> InverseTransform(const T* a_se3_b, const Vec3<T>& a) {
  const Eigen::Map<const Eigen::Quaternion<T>> q(a_se3_b);
  return q.conjugate() * Vec3<T>(a - Eigen::Map<const Vec3<T>>(a_se3_b + 4));
}

// Eight free parameters: fx fy cx cy k1 k2, then p1 p2 (Brown-Conrady) or
// the sensor's two tilt angles. k3, and p1 p2 of a tilted camera, are zero.
constexpr int kCamera = 8;

struct BrownConrady {
  template <typename T>
  static void Distort(const T* k, const T& x, const T& y, T* xd, T* yd) {
    const T r2 = x * x + y * y;
    const T radial = 1.0 + r2 * (k[4] + r2 * k[5]);
    const T xy2 = 2.0 * x * y;
    *xd = x * radial + k[6] * xy2 + k[7] * (r2 + 2.0 * x * x);
    *yd = y * radial + k[6] * (r2 + 2.0 * y * y) + k[7] * xy2;
  }
};

struct Tilted {
  template <typename T>
  static void Distort(const T* k, const T& x, const T& y, T* xd, T* yd) {
    using std::cos;
    using std::sin;
    const T r2 = x * x + y * y;
    const T radial = 1.0 + r2 * (k[4] + r2 * k[5]);
    const T u = x * radial, v = y * radial;
    const T sx = sin(k[6]), cx = cos(k[6]), sy = sin(k[7]), cy = cos(k[7]);
    // The point rotated by the tilt, then projected onto the tilted sensor.
    const T c = cx * cy;
    const T w = c / (sy * u - cy * sx * v + c);
    *xd = w * (cy * u + sy * sx * v - sy * cx) + sy * cx;
    *yd = w * (cx * v + sx) - sx;
  }
};

struct Observation {
  int camera, view;
  Eigen::Vector3d point;  // in the target frame, metres
  Eigen::Vector2d pixel;
};

template <typename Camera>
struct Reprojection {
  explicit Reprojection(const Observation& o) : o(o) {}

  template <typename T>
  bool Residual(const T* camera, const Vec3<T>& p, T* residual) const {
    T x, y;
    Camera::Distort(camera, T(p.x() / p.z()), T(p.y() / p.z()), &x, &y);
    residual[0] = o.pixel.x() - (camera[0] * x + camera[2]);
    residual[1] = o.pixel.y() - (camera[1] * y + camera[3]);
    return true;
  }

  // Camera 0, whose frame is the rig's.
  template <typename T>
  bool operator()(const T* camera, const T* rig_se3_target, T* residual) const {
    return Residual(camera, Transform<T>(rig_se3_target, o.point.cast<T>()), residual);
  }

  template <typename T>
  bool operator()(const T* camera, const T* rig_se3_cam, const T* rig_se3_target,
                  T* residual) const {
    const Vec3<T> in_rig = Transform<T>(rig_se3_target, o.point.cast<T>());
    return Residual(camera, InverseTransform(rig_se3_cam, in_rig), residual);
  }

  Observation o;
};

// A rig on a robot's gripper, looking at a target fixed to the robot's base.
template <typename Camera>
struct HandeyeReprojection : Reprojection<Camera> {
  HandeyeReprojection(const Observation& o, const double* base_se3_gripper)
      : Reprojection<Camera>(o),
        gripper_r_base(
            Eigen::Map<const Eigen::Quaterniond>(base_se3_gripper).conjugate().toRotationMatrix()),
        gripper_in_base(Eigen::Map<const Eigen::Vector3d>(base_se3_gripper + 4)) {}

  template <typename T>
  Vec3<T> InRig(const T* gripper_se3_rig, const T* base_se3_target) const {
    const Vec3<T> in_base = Transform<T>(base_se3_target, this->o.point.template cast<T>());
    const Vec3<T> in_gripper = gripper_r_base * Vec3<T>(in_base - gripper_in_base);
    return InverseTransform(gripper_se3_rig, in_gripper);
  }

  template <typename T>
  bool operator()(const T* camera, const T* gripper_se3_rig, const T* base_se3_target,
                  T* residual) const {
    return this->Residual(camera, InRig(gripper_se3_rig, base_se3_target), residual);
  }

  template <typename T>
  bool operator()(const T* camera, const T* rig_se3_cam, const T* gripper_se3_rig,
                  const T* base_se3_target, T* residual) const {
    const Vec3<T> in_rig = InRig(gripper_se3_rig, base_se3_target);
    return this->Residual(camera, InverseTransform(rig_se3_cam, in_rig), residual);
  }

  Eigen::Matrix3d gripper_r_base;
  Eigen::Vector3d gripper_in_base;
};

using Blocks = std::vector<std::vector<double>>;

// Written by `calib-bench ceres` (crates/vision-calibration-bench/src/ceres).
struct Data {
  std::string model;        // brown_conrady or tilted
  Blocks cameras;           // see kCamera
  Blocks rig_se3_cam;       // one per camera; camera 0's is the identity
  Blocks rig_se3_target;    // one per view; empty for a hand-eye
  Blocks handeye;           // gripper_se3_rig, base_se3_target; or empty
  Blocks base_se3_gripper;  // the robot's pose in each view; or empty
  std::vector<Observation> observations;
};

bool Read(const char* path, Data* data) {
  std::ifstream in(path);
  const auto blocks = [&in](const char* name, int size, Blocks* out) {
    std::string tag;
    size_t count = 0;
    in >> tag >> count;
    if (tag != name) in.setstate(std::ios::failbit);
    if (!in) return;
    out->assign(count, std::vector<double>(size));
    for (auto& block : *out)
      for (double& value : block) in >> value;
  };
  std::string tag;
  in >> tag >> data->model;
  blocks("cameras", kCamera, &data->cameras);
  blocks("rig_se3_cam", 7, &data->rig_se3_cam);
  blocks("rig_se3_target", 7, &data->rig_se3_target);
  blocks("handeye", 7, &data->handeye);
  blocks("base_se3_gripper", 7, &data->base_se3_gripper);
  size_t count = 0;
  in >> tag >> count;
  if (!in) return false;
  data->observations.resize(count);
  for (auto& o : data->observations)
    in >> o.camera >> o.view >> o.point.x() >> o.point.y() >> o.point.z() >> o.pixel.x() >>
        o.pixel.y();
  return bool(in);
}

template <typename Camera>
void AddResiduals(Data* d, ceres::Problem* problem) {
  for (const Observation& o : d->observations) {
    double* camera = d->cameras[o.camera].data();
    double* rig_se3_cam = d->rig_se3_cam[o.camera].data();
    if (!d->handeye.empty()) {
      using Cost = HandeyeReprojection<Camera>;
      auto* cost = new Cost(o, d->base_se3_gripper[o.view].data());
      double* gripper_se3_rig = d->handeye[0].data();
      double* base_se3_target = d->handeye[1].data();
      if (o.camera == 0)
        problem->AddResidualBlock(new ceres::AutoDiffCostFunction<Cost, 2, kCamera, 7, 7>(cost),
                                  nullptr, camera, gripper_se3_rig, base_se3_target);
      else
        problem->AddResidualBlock(new ceres::AutoDiffCostFunction<Cost, 2, kCamera, 7, 7, 7>(cost),
                                  nullptr, camera, rig_se3_cam, gripper_se3_rig, base_se3_target);
    } else {
      using Cost = Reprojection<Camera>;
      auto* cost = new Cost(o);
      double* rig_se3_target = d->rig_se3_target[o.view].data();
      if (o.camera == 0)
        problem->AddResidualBlock(new ceres::AutoDiffCostFunction<Cost, 2, kCamera, 7>(cost),
                                  nullptr, camera, rig_se3_target);
      else
        problem->AddResidualBlock(new ceres::AutoDiffCostFunction<Cost, 2, kCamera, 7, 7>(cost),
                                  nullptr, camera, rig_se3_cam, rig_se3_target);
    }
  }
}

int main(int argc, char** argv) {
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  Data initial;
  if (argc < 6 || !Read(argv[1], &initial)) {
    std::cerr << "usage: ceres_ba PROBLEM THREADS REPEATS default|tight SOLVER...\n";
    return 1;
  }
  ceres::Solver::Options options;
  options.num_threads = std::stoi(argv[2]);
  options.max_num_iterations = 100;
  options.logging_type = ceres::SILENT;
  if (std::string(argv[4]) == "tight") {
    options.function_tolerance = 1e-16;
    options.gradient_tolerance = 1e-16;
    options.parameter_tolerance = 1e-12;
  }

  for (int arg = 5; arg < argc; ++arg) {
    if (!ceres::StringToLinearSolverType(argv[arg], &options.linear_solver_type)) return 1;
    const bool schur = ceres::IsSchurType(options.linear_solver_type);
    std::vector<double> build, solve;
    ceres::Solver::Summary summary;
    Data d;
    for (int repeat = 0; repeat < std::stoi(argv[3]); ++repeat) {
      d = initial;
      const auto start = Clock::now();
      ceres::Problem problem;
      if (d.model == "tilted")
        AddResiduals<Tilted>(&d, &problem);
      else
        AddResiduals<BrownConrady>(&d, &problem);
      const auto on_se3 = [&problem](std::vector<double>& pose) {
        if (problem.HasParameterBlock(pose.data()))
          problem.SetManifold(pose.data(),
                              new ceres::ProductManifold<ceres::EigenQuaternionManifold,
                                                         ceres::EuclideanManifold<3>>());
      };
      for (Blocks* poses : {&d.rig_se3_cam, &d.rig_se3_target, &d.handeye})
        for (auto& pose : *poses) on_se3(pose);
      if (schur) {
        // Eliminate the poses only one view, or no camera parameter, sees.
        auto* ordering = new ceres::ParameterBlockOrdering;
        std::vector<double*> all;
        problem.GetParameterBlocks(&all);
        for (double* block : all) ordering->AddElementToGroup(block, 1);
        for (auto& pose : d.rig_se3_target) ordering->AddElementToGroup(pose.data(), 0);
        if (!d.handeye.empty()) ordering->AddElementToGroup(d.handeye[1].data(), 0);
        options.linear_solver_ordering.reset(ordering);
      } else {
        options.linear_solver_ordering.reset();
      }
      const auto built = Clock::now();
      ceres::Solve(options, &problem, &summary);
      const auto done = Clock::now();
      build.push_back(ms(start, built));
      solve.push_back(ms(built, done));
    }

    const auto array = [](const char* name, const std::vector<double>& values) {
      std::printf("\"%s\":[", name);
      for (size_t i = 0; i < values.size(); ++i) std::printf(i ? ",%.17g" : "%.17g", values[i]);
      std::printf("]");
    };
    std::printf("{\"ceres\":\"%s\",\"compiler\":\"%s\",\"solver\":\"%s\",", CERES_VERSION_STRING,
                __VERSION__, argv[arg]);
    std::printf("\"initial_cost\":%.17g,\"final_cost\":%.17g,", summary.initial_cost,
                summary.final_cost);
    std::printf("\"linearizations\":%d,\"termination\":\"%s\",", summary.num_jacobian_evaluations,
                ceres::TerminationTypeToString(summary.termination_type));
    std::vector<double> cameras;
    for (const auto& c : d.cameras) cameras.insert(cameras.end(), c.begin(), c.end());
    array("cameras", cameras);
    std::printf(",");
    array("build_ms", build);
    std::printf(",");
    array("solve_ms", solve);
    std::printf("}\n");
  }
}
