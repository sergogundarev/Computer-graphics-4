#include "cone.hpp"

namespace geometry {

Mesh createCone(float radius, float height, uint32_t segments) {
    Mesh mesh;

    const float halfHeight = height * 0.5f;
    const float apexY = halfHeight;
    const float baseY = -halfHeight;

    const float step = 2.0f * math::PI / static_cast<float>(segments);
    const float slant = std::sqrt(radius * radius + height * height);

    // ---------- Боковая поверхность ----------
    for (uint32_t i = 0; i < segments; ++i) {
        float a0 = step * static_cast<float>(i);
        float a1 = step * static_cast<float>(i + 1);

        math::Vec3 p0 = {radius * std::cos(a0), baseY, radius * std::sin(a0)};
        math::Vec3 p1 = {radius * std::cos(a1), baseY, radius * std::sin(a1)};

        math::Vec3 n0 = math::normalize(
            {std::cos(a0) * height / slant, radius / slant, std::sin(a0) * height / slant});
        math::Vec3 n1 = math::normalize(
            {std::cos(a1) * height / slant, radius / slant, std::sin(a1) * height / slant});

        math::Vec3 apex = {0.0f, apexY, 0.0f};
        math::Vec3 nApex = math::normalize(n0 + n1);

        // UV: u — вдоль окружности, v — вдоль образующей.
        // У вершины v = 0, у основания v = 1. u вершины — середина сегмента.
        float u0 = static_cast<float>(i) / static_cast<float>(segments);
        float u1 = static_cast<float>(i + 1) / static_cast<float>(segments);
        float uApex = 0.5f * (u0 + u1);

        uint32_t baseIndex = static_cast<uint32_t>(mesh.vertices.size());

        mesh.vertices.push_back({apex, nApex, {uApex, 0.0f}});
        mesh.vertices.push_back({p0,   n0,    {u0,    1.0f}});
        mesh.vertices.push_back({p1,   n1,    {u1,    1.0f}});

        mesh.indices.push_back(baseIndex + 0);
        mesh.indices.push_back(baseIndex + 1);
        mesh.indices.push_back(baseIndex + 2);
    }

    // ---------- Основание ----------
    math::Vec3 baseCenter = {0.0f, baseY, 0.0f};
    math::Vec3 baseNormal = {0.0f, -1.0f, 0.0f};

    uint32_t baseCenterIndex = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({baseCenter, baseNormal, {0.5f, 0.5f}});

    uint32_t ringStartIndex = static_cast<uint32_t>(mesh.vertices.size());
    for (uint32_t i = 0; i < segments; ++i) {
        float a = step * static_cast<float>(i);
        math::Vec3 p = {radius * std::cos(a), baseY, radius * std::sin(a)};
        // Круг в UV-квадрате.
        math::Vec2 uv = {0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a)};
        mesh.vertices.push_back({p, baseNormal, uv});
    }

    for (uint32_t i = 0; i < segments; ++i) {
        uint32_t i0 = ringStartIndex + i;
        uint32_t i1 = ringStartIndex + ((i + 1) % segments);
        mesh.indices.push_back(baseCenterIndex);
        mesh.indices.push_back(i1);
        mesh.indices.push_back(i0);
    }

    return mesh;
}

Mesh createPlane(float size, float tiles) {
    Mesh mesh;
    const float h = size * 0.5f;
    const math::Vec3 up = { 0.0f, 1.0f, 0.0f };

    mesh.vertices = {
        {{-h, 0.0f, -h}, up, {0.0f,    0.0f}},
        {{ h, 0.0f, -h}, up, {tiles,   0.0f}},
        {{ h, 0.0f,  h}, up, {tiles,  tiles}},
        {{-h, 0.0f,  h}, up, {0.0f,   tiles}},
    };
    mesh.indices = { 0, 2, 1, 0, 3, 2 };
    return mesh;
}

} // namespace geometry