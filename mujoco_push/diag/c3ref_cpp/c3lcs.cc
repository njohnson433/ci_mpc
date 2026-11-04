// Reference LCS from DAIRLab/c3 @5c08cb2 LCSFactory on dairlib's push_t planning plant
// (examples/sampling_c3/franka_sampling_c3_controller.cc, push_t branch): floating EE sphere
// (end_effector_simple_model.urdf, 3 prismatic joints), ground.urdf welded at z = -0.029,
// push_t_control.sdf (1 kg, ground spheres). Contact groups: EE-ground (0 used), EE-{horizontal,
// vertical} link (closest 1), T spheres-ground (3); anitescu, 2 friction directions, mu 0.42 / 0.46.
//
// usage: c3lcs <dairlib_root> in.bin out.bin [dt]
//   in.bin : int32 K, then K x (x[19], u[3]) float64 in dairlib's frame (table top at z = -0.029)
//   out.bin: per sample int32 nl, int32 ee_pair (0 horizontal, 1 vertical), then A B D d E F H c
//            column-major float64
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "multibody/lcs_factory.h"
#include "multibody/multibody_utils.h"

#include "drake/multibody/parsing/parser.h"
#include "drake/multibody/plant/multibody_plant.h"
#include "drake/systems/framework/diagram_builder.h"

using drake::SortedPair;
using drake::geometry::GeometryId;
using drake::multibody::MultibodyPlant;
using Eigen::MatrixXd;
using Eigen::VectorXd;

int main(int argc, char** argv) {
  if (argc < 4) { std::cerr << "usage: c3lcs dairlib_root in.bin out.bin [dt]\n"; return 2; }
  const std::string root = argv[1];
  const double dt = argc > 4 ? std::stod(argv[4]) : 0.075;

  drake::systems::DiagramBuilder<double> b;
  auto [plant, sg] = drake::multibody::AddMultibodyPlantSceneGraph(&b, 0.0);
  drake::multibody::Parser parser(&plant);
  parser.SetAutoRenaming(true);
  parser.AddModels(root + "/examples/sampling_c3/urdf/end_effector_simple_model.urdf");
  parser.AddModels(root + "/examples/sampling_c3/urdf/ground.urdf");
  parser.AddModels(root + "/examples/sampling_c3/urdf/push_t_control.sdf");
  plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("base_link"),
                   drake::math::RigidTransformd::Identity());
  plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("ground"),
                   drake::math::RigidTransformd(Eigen::Vector3d(0, 0, -0.029)));
  plant.Finalize();
  auto plant_ad = drake::systems::System<double>::ToAutoDiffXd(plant);
  auto diagram = b.Build();
  auto dctx = diagram->CreateDefaultContext();
  auto& ctx = diagram->GetMutableSubsystemContext(plant, dctx.get());
  auto ctx_ad = plant_ad->CreateDefaultContext();

  auto geom = [&](const char* body, int i) {
    return plant.GetCollisionGeometriesForBody(plant.GetBodyByName(body))[i];
  };
  const GeometryId ee = geom("end_effector_simple", 0), ground = geom("ground", 0);
  std::vector<SortedPair<GeometryId>> ee_obj{SortedPair(ee, geom("horizontal_link", 0)),
                                             SortedPair(ee, geom("vertical_link", 0))};
  std::vector<SortedPair<GeometryId>> obj_ground{SortedPair(geom("vertical_link", 1), ground),
                                                 SortedPair(geom("vertical_link", 2), ground),
                                                 SortedPair(geom("vertical_link", 3), ground)};

  c3::LCSFactoryOptions o;
  o.contact_model = "anitescu";
  o.N = 10;
  o.dt = dt;
  o.num_contacts = 4;
  o.spring_stiffness = 0.0;
  o.num_friction_directions_per_contact = std::vector<int>{2, 2, 2, 2};
  o.mu_per_contact = std::vector<double>{0.42, 0.46, 0.46, 0.46};
  o.planar_normal_direction = std::array<double, 3>{0, 0, 1};

  std::ifstream in(argv[2], std::ios::binary);
  std::ofstream out(argv[3], std::ios::binary);
  int K;
  in.read(reinterpret_cast<char*>(&K), 4);
  const int nx = plant.num_positions() + plant.num_velocities(), nu = plant.num_actuators();
  if (nx != 19 || nu != 3) { std::cerr << "unexpected nx/nu " << nx << " " << nu << "\n"; return 3; }
  for (int k = 0; k < K; ++k) {
    VectorXd x(nx), u(nu);
    in.read(reinterpret_cast<char*>(x.data()), 8 * nx);
    in.read(reinterpret_cast<char*>(u.data()), 8 * nu);
    c3::multibody::SetPositionsAndVelocitiesIfNew<double>(plant, x, &ctx);
    plant.get_actuation_input_port().FixValue(&ctx, u);
    auto sel = c3::multibody::LCSFactory::GetNClosestContactPairs(plant, ctx, ee_obj, 1);
    const int ee_pair = sel[0] == ee_obj[0] ? 0 : 1;
    std::vector<SortedPair<GeometryId>> pairs = sel;
    pairs.insert(pairs.end(), obj_ground.begin(), obj_ground.end());
    c3::LCS L = c3::multibody::LCSFactory::LinearizePlantToLCS(plant, ctx, *plant_ad, *ctx_ad, pairs,
                                                                o, x, u);
    const int nl = L.D()[0].cols();
    out.write(reinterpret_cast<const char*>(&nl), 4);
    out.write(reinterpret_cast<const char*>(&ee_pair), 4);
    auto wm = [&](const MatrixXd& M) { out.write(reinterpret_cast<const char*>(M.data()), 8 * M.size()); };
    wm(L.A()[0]); wm(L.B()[0]); wm(L.D()[0]); wm(L.d()[0]);
    wm(L.E()[0]); wm(L.F()[0]); wm(L.H()[0]); wm(L.c()[0]);
  }
  return 0;
}
