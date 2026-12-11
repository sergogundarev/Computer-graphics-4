#pragma once

#include <cstdint>
#include <vector>

#include "math.hpp"

namespace geometry {

struct Vertex {
    math::Vec3 position;
    math::Vec3 normal;
    math::Vec2 uv;
};

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
};

Mesh createCone(float radius, float height, uint32_t segments);
Mesh createPlane(float size, float tiles);

} // namespace geometry