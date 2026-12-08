// Copyright (c) 2026 Anish Mathew Oommen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cmath>
#include <vector>

#include "gtest/gtest.h"
#include "nav2_amcl/pf/pf.hpp"

namespace
{

// Hands out the given poses in turn, as the initialization model of the filter
struct PoseList
{
  std::vector<pf_vector_t> poses;
  size_t next{0};
};

pf_vector_t nextPose(void * data)
{
  auto * list = static_cast<PoseList *>(data);
  return list->poses[list->next++];
}

pf_vector_t makePose(double x, double y, double yaw)
{
  pf_vector_t pose = pf_vector_zero();
  pose.v[0] = x;
  pose.v[1] = y;
  pose.v[2] = yaw;
  return pose;
}

double angleDiff(double a, double b)
{
  return std::atan2(std::sin(a - b), std::cos(a - b));
}

class PfClusteringTest : public ::testing::Test
{
protected:
  void TearDown() override
  {
    if (pf_) {
      pf_free(pf_);
    }
  }

  // Initialize the filter with equally weighted poses, which also clusters them
  void cluster(const std::vector<pf_vector_t> & poses)
  {
    const int count = static_cast<int>(poses.size());
    PoseList list{poses};
    pf_ = pf_alloc(count, count, 0.0, 0.0, nextPose);
    pf_init_model(pf_, nextPose, &list);
  }

  int clusterCount() const
  {
    return pf_->sets[pf_->current_set].cluster_count;
  }

  void getCluster(int label, double & weight, pf_vector_t & mean) const
  {
    pf_matrix_t cov;
    ASSERT_TRUE(pf_get_cluster_stats(pf_, label, &weight, &mean, &cov));
  }

  pf_t * pf_{nullptr};
};

// Headings spread over [center - 0.2, center + 0.2], applying offset to every other one
std::vector<pf_vector_t> headingSpread(double center, double offset = 0.0)
{
  std::vector<pf_vector_t> poses;
  for (int i = -20; i <= 20; i++) {
    const double yaw = center + 0.01 * i + (i % 2 ? offset : 0.0);
    poses.push_back(makePose(1.0, 2.0, yaw));
  }
  return poses;
}

TEST_F(PfClusteringTest, HypothesisAcrossPiIsOneCluster)
{
  // Headings as drawn by the uniform pose generator, in [-pi, pi)
  std::vector<pf_vector_t> poses = headingSpread(M_PI);
  for (auto & pose : poses) {
    pose.v[2] = angleDiff(pose.v[2], 0.0);
  }
  cluster(poses);

  ASSERT_EQ(clusterCount(), 1);
  double weight;
  pf_vector_t mean;
  getCluster(0, weight, mean);
  EXPECT_NEAR(weight, 1.0, 1e-9);
  EXPECT_NEAR(angleDiff(mean.v[2], M_PI), 0.0, 1e-9);
}

TEST_F(PfClusteringTest, HypothesisAcrossZeroIsOneCluster)
{
  cluster(headingSpread(0.0));

  ASSERT_EQ(clusterCount(), 1);
  double weight;
  pf_vector_t mean;
  getCluster(0, weight, mean);
  EXPECT_NEAR(weight, 1.0, 1e-9);
  EXPECT_NEAR(mean.v[2], 0.0, 1e-9);
}

TEST_F(PfClusteringTest, HeadingsOneTurnApartAreOneCluster)
{
  // The motion models do not normalize headings
  cluster(headingSpread(1.0, 2 * M_PI));

  ASSERT_EQ(clusterCount(), 1);
  double weight;
  pf_vector_t mean;
  getCluster(0, weight, mean);
  EXPECT_NEAR(weight, 1.0, 1e-9);
  EXPECT_NEAR(angleDiff(mean.v[2], 1.0), 0.0, 1e-9);
}

TEST_F(PfClusteringTest, DistinctHypothesesStaySeparate)
{
  std::vector<pf_vector_t> poses;
  for (int i = -5; i <= 5; i++) {
    poses.push_back(makePose(0.0, 0.0, M_PI + 0.01 * i));
    poses.push_back(makePose(0.0, 0.0, M_PI_2 + 0.01 * i));
    poses.push_back(makePose(5.0, 0.0, M_PI + 0.01 * i));
  }
  cluster(poses);

  ASSERT_EQ(clusterCount(), 3);
  for (int label = 0; label < 3; label++) {
    double weight;
    pf_vector_t mean;
    getCluster(label, weight, mean);
    EXPECT_NEAR(weight, 1.0 / 3.0, 1e-9);
  }
}

}  // namespace
