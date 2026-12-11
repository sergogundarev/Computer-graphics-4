#pragma once

#include <cmath>
#include <cstring>

// ---------------------------------------------------------------------------
// Минимальная математика для лабораторной.
// Матрицы хранятся по столбцам (column-major) — так же, как их ожидает GLSL.
// m[col][row], то есть m[0] — первый столбец.
// ---------------------------------------------------------------------------

namespace math {

constexpr float PI = 3.14159265358979323846f;

// Углы задаются в градусах, конвертируются в радианы.
inline float radians(float degrees) {
    return degrees * (PI / 180.0f);
}

// ---------------------------------------------------------------------------
// Vec3 — трёхмерный вектор. Используется для позиций, нормалей, цветов.
// ---------------------------------------------------------------------------
struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;

    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

// ---------------------------------------------------------------------------
// Vec2 — двумерный вектор (текстурные координаты).
// ---------------------------------------------------------------------------
struct Vec2 {
    float x = 0.0f, y = 0.0f;

    Vec2() = default;
    Vec2(float x_, float y_) : x(x_), y(y_) {}
};

struct Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    Vec4() = default;
    Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
};

inline Vec3 normalize(const Vec3& v) {
    float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len < 1e-8f) return {0.0f, 0.0f, 0.0f};
    return {v.x / len, v.y / len, v.z / len};
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

// ---------------------------------------------------------------------------
// Mat4 — матрица 4x4. Хранится по столбцам: m[col][row].
// ---------------------------------------------------------------------------
struct Mat4 {
    // Изначально — единичная матрица.
    float m[4][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f},
    };

    // Умножение матриц: this = A * B.
    // В GLSL: result = A * B, где B применяется к вектору первым.
    static Mat4 multiply(const Mat4& a, const Mat4& b) {
        Mat4 r;
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += a.m[k][row] * b.m[c][k];
                }
                r.m[c][row] = sum;
            }
        }
        return r;
    }

    // Единичная матрица.
    static Mat4 identity() { return Mat4{}; }

    // Перенос.
    static Mat4 translate(const Vec3& t) {
        Mat4 r;
        r.m[3][0] = t.x;
        r.m[3][1] = t.y;
        r.m[3][2] = t.z;
        return r;
    }

    // Масштаб (равномерный или по осям).
    static Mat4 scale(const Vec3& s) {
        Mat4 r;
        r.m[0][0] = s.x;
        r.m[1][1] = s.y;
        r.m[2][2] = s.z;
        return r;
    }

    // Поворот вокруг оси X на угол в радианах.
    static Mat4 rotateX(float angle) {
        Mat4 r;
        float c = std::cos(angle), s = std::sin(angle);
        r.m[1][1] = c;  r.m[2][1] = -s;
        r.m[1][2] = s;  r.m[2][2] = c;
        return r;
    }

    // Поворот вокруг оси Y.
    static Mat4 rotateY(float angle) {
        Mat4 r;
        float c = std::cos(angle), s = std::sin(angle);
        r.m[0][0] = c;  r.m[2][0] = s;
        r.m[0][2] = -s; r.m[2][2] = c;
        return r;
    }

    // Поворот вокруг оси Z.
    static Mat4 rotateZ(float angle) {
        Mat4 r;
        float c = std::cos(angle), s = std::sin(angle);
        r.m[0][0] = c;  r.m[1][0] = -s;
        r.m[0][1] = s;  r.m[1][1] = c;
        return r;
    }

    // Перспективная проекция.
    // fovYRadians — вертикальный угол обзора, aspect — w/h,
    // near/far — плоскости отсечения.
    // Результат соответствует OpenGL-конвенции: NDC z ∈ [-1, 1],
    // но Vulkan ожидает z ∈ [0, 1]. Поэтому в proj мы сразу учитываем
    // это через параметр flipYVulkan (см. ниже) — но правильнее
    // просто исправить глубину в самой матрице.
    static Mat4 perspective(float fovYRadians, float aspect, float near, float far) {
        Mat4 r;
        float tanHalfFov = std::tan(fovYRadians * 0.5f);
        float range = far - near;

        // Обнуляем всё — заполним точечно.
        std::memset(r.m, 0, sizeof(r.m));

        r.m[0][0] = 1.0f / (aspect * tanHalfFov);
        r.m[1][1] = -1.0f / tanHalfFov; // минус из-за того, что Vulkan переворачивает Y
        r.m[2][2] = -far / range;        // Vulkan: z ∈ [0, 1]
        r.m[2][3] = -1.0f;
        r.m[3][2] = -(far * near) / range;

        return r;
    }

    // Ортографическая проекция.
    static Mat4 ortho(float left, float right, float bottom, float top,
                      float near, float far) {
        Mat4 r;
        std::memset(r.m, 0, sizeof(r.m));

        r.m[0][0] = 2.0f / (right - left);
        r.m[1][1] = -2.0f / (top - bottom); // flip Y для Vulkan
        r.m[2][2] = -1.0f / (far - near);   // Vulkan: z ∈ [0, 1]
        r.m[3][0] = -(right + left) / (right - left);
        r.m[3][1] = -(top + bottom) / (top - bottom);
        r.m[3][2] = -near / (far - near);
        r.m[3][3] = 1.0f;
        return r;
    }

    // lookAt: строит view-матрицу из позиции камеры, точки, куда смотрим,
    // и вектора «вверх» (обычно (0, 1, 0)).
    static Mat4 lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
        Vec3 f = normalize(center - eye);       // forward
        Vec3 s = normalize(cross(f, up));       // right
        Vec3 u = cross(s, f);                   // up (пересчитанный)

        Mat4 r;
        r.m[0][0] = s.x; r.m[1][0] = s.y; r.m[2][0] = s.z;
        r.m[0][1] = u.x; r.m[1][1] = u.y; r.m[2][1] = u.z;
        r.m[0][2] = -f.x; r.m[1][2] = -f.y; r.m[2][2] = -f.z;
        r.m[3][0] = -(s.x * eye.x + s.y * eye.y + s.z * eye.z);
        r.m[3][1] = -(u.x * eye.x + u.y * eye.y + u.z * eye.z);
        r.m[3][2] = f.x * eye.x + f.y * eye.y + f.z * eye.z;
        r.m[3][3] = 1.0f;

        return r;
    }
};

} // namespace math